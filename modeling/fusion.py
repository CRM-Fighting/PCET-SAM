import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.fft
from torch.utils.checkpoint import checkpoint

class SparseRelativePositionBias(nn.Module):
    def __init__(self, cfg_attn):
        super().__init__()
        self.num_heads = cfg_attn['num_heads']
        self.max_dist = cfg_attn['max_dist']
        self.num_relative_distance = (2 * self.max_dist + 1) ** 2
        self.relative_position_bias_table = nn.Parameter(torch.zeros(self.num_relative_distance, self.num_heads))
        nn.init.trunc_normal_(self.relative_position_bias_table, std=0.02)

    def forward(self, coords_q, coords_k):
        relative_coords = coords_q[:, :, None, :] - coords_k[:, None, :, :]
        relative_coords += self.max_dist
        relative_coords[:, :, :, 0] = relative_coords[:, :, :, 0].clamp(0, 2 * self.max_dist)
        relative_coords[:, :, :, 1] = relative_coords[:, :, :, 1].clamp(0, 2 * self.max_dist)
        relative_position_index = relative_coords[:, :, :, 0] * (2 * self.max_dist + 1) + relative_coords[:, :, :, 1]
        relative_position_index = relative_position_index.long()
        bias = self.relative_position_bias_table[relative_position_index.view(-1)].view(
            relative_position_index.shape[0], relative_position_index.shape[1],
            relative_position_index.shape[2], self.num_heads
        )
        return bias.permute(0, 3, 1, 2).contiguous()

class EntropyInjector(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(1, dim // 4), nn.SiLU(), nn.Linear(dim // 4, dim * 2))
        self.norm = nn.LayerNorm(dim)

    def forward(self, x, entropy):
        style = self.net(entropy)
        scale, shift = style.chunk(2, dim=-1)
        x = self.norm(x)
        x = x * (1 + scale) + shift
        return x

class FrequencyRectificationModule(nn.Module):
    def __init__(self, dim, inject_ratio):
        super().__init__()
        self.alpha = nn.Parameter(torch.zeros(1, dim, 1, 1))
        self.inject_ratio = inject_ratio

    def forward(self, x_main, x_aux):
        B, C, H, W = x_main.shape
        fft_main = torch.fft.rfft2(x_main, norm='backward')
        fft_aux = torch.fft.rfft2(x_aux, norm='backward')
        amp_main, pha_main = torch.abs(fft_main), torch.angle(fft_main)
        amp_aux = torch.abs(fft_aux)
        gate = torch.sigmoid(self.alpha)
        amp_fused = amp_main + gate * amp_aux
        fft_new = torch.polar(amp_fused, pha_main)
        x_rect = torch.fft.irfft2(fft_new, s=(H, W), norm='backward')
        return x_main + self.inject_ratio * x_rect

class AdaptiveHighFreqEnhancement(nn.Module):
    def __init__(self, dim):
        super().__init__()
        kernel = torch.tensor([[-1, -1, -1], [-1, 8, -1], [-1, -1, -1]], dtype=torch.float32).view(1, 1, 3, 3)
        self.register_buffer('kernel', kernel)
        self.gate = nn.Sequential(nn.Conv2d(dim, dim, 1), nn.Sigmoid())

    def forward(self, x):
        B, C, H, W = x.shape
        k = self.kernel.expand(C, 1, 3, 3)
        high_freq = F.conv2d(x, k, padding=1, groups=C)
        return x + high_freq * self.gate(x)

class LearnableMorphologicalLayer(nn.Module):
    def __init__(self, dim, kernel_size=3):
        super().__init__()
        self.kernel_size = kernel_size
        self.padding = kernel_size // 2
        self.morph_gate = nn.Sequential(nn.Conv2d(dim, dim, 1), nn.Tanh())

    def forward(self, x):
        dilated = F.max_pool2d(x, self.kernel_size, stride=1, padding=self.padding)
        eroded = -F.max_pool2d(-x, self.kernel_size, stride=1, padding=self.padding)
        skeleton = dilated - eroded
        return x + skeleton * self.morph_gate(x)

class FeatureRectificationModule(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.conv = nn.Sequential(nn.Conv2d(2 * dim, dim, kernel_size=3, padding=1, bias=False), nn.GroupNorm(16, dim), nn.Sigmoid())

    def forward(self, feat_main, feat_aux):
        cat = torch.cat([feat_main, feat_aux], dim=1)
        gate = self.conv(cat)
        return feat_main + feat_main * gate

class MultiScaleRefinementBlock(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.local_branch = nn.Sequential(nn.Conv2d(dim, dim, 3, padding=1, groups=dim), nn.GELU(), nn.Conv2d(dim, dim, 1))
        self.context_branch = nn.Sequential(nn.Conv2d(dim, dim, 7, padding=3, groups=dim), nn.GELU(), nn.Conv2d(dim, dim, 1))
        self.global_branch = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Conv2d(dim, dim // 4, 1), nn.ReLU(), nn.Conv2d(dim // 4, dim, 1), nn.Sigmoid())
        self.gate_conv = nn.Sequential(nn.Conv2d(dim * 3, dim // 2, 1), nn.ReLU(), nn.Conv2d(dim // 2, 2, 1), nn.Sigmoid())
        self.proj = nn.Conv2d(dim, dim, 1)
        self.norm = nn.LayerNorm(dim)

    def forward(self, x):
        identity = x
        # 严格复原：global_branch 只计算一次
        global_gate = self.global_branch(x)
        feat_local = self.local_branch(x) * global_gate
        feat_context = self.context_branch(x) * global_gate
        
        stack = torch.cat([identity, feat_local, feat_context], dim=1)
        gates = self.gate_conv(stack)
        
        out = identity + gates[:, 0:1, :, :] * feat_local + gates[:, 1:2, :, :] * feat_context
        out = self.norm(out.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
        return self.proj(out)

class DifferentialCrossAttention(nn.Module):
    def __init__(self, dim, cfg_attn):
        super().__init__()
        self.num_heads = cfg_attn['num_heads']
        self.dim = dim
        self.head_dim = dim // self.num_heads
        self.scale = self.head_dim ** -0.5

        self.q_proj = nn.Linear(dim, dim, bias=True)
        self.k_proj = nn.Linear(dim, dim, bias=True)
        self.v_proj = nn.Linear(dim, dim, bias=True)

        self.lambda_q1 = nn.Parameter(torch.zeros(self.num_heads // 2, self.head_dim).normal_(mean=0, std=0.1))
        self.lambda_k1 = nn.Parameter(torch.zeros(self.num_heads // 2, self.head_dim).normal_(mean=0, std=0.1))
        self.lambda_q2 = nn.Parameter(torch.zeros(self.num_heads // 2, self.head_dim).normal_(mean=0, std=0.1))
        self.lambda_k2 = nn.Parameter(torch.zeros(self.num_heads // 2, self.head_dim).normal_(mean=0, std=0.1))
        self.lambda_init = cfg_attn['lambda_init']

        self.rpe = SparseRelativePositionBias(cfg_attn)
        self.attn_drop = nn.Dropout(cfg_attn['dropout'])
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(cfg_attn['dropout'])

    def forward(self, x_q, x_kv, coords_q, coords_k, alpha_map=None):
        B, N_q, C = x_q.shape
        _, N_kv, _ = x_kv.shape

        q = self.q_proj(x_q).reshape(B, N_q, self.num_heads, self.head_dim).permute(0, 2, 1, 3)
        k = self.k_proj(x_kv).reshape(B, N_kv, self.num_heads, self.head_dim).permute(0, 2, 1, 3)
        v = self.v_proj(x_kv).reshape(B, N_kv, self.num_heads, self.head_dim).permute(0, 2, 1, 3)

        attn_probs_std = torch.softmax((q @ k.transpose(-2, -1)) * self.scale + self.rpe(coords_q, coords_k), dim=-1)
        x_std = (attn_probs_std @ v)

        n_half = self.num_heads // 2
        lambda_full = (torch.exp(torch.sum(self.lambda_q1 * self.lambda_k1, dim=-1)) - torch.exp(torch.sum(self.lambda_q2 * self.lambda_k2, dim=-1)) + self.lambda_init).view(-1, 1, 1)
        
        x_diff_part = ((attn_probs_std[:, :n_half] - lambda_full * attn_probs_std[:, n_half:]) @ v[:, :n_half])
        x_final_1 = x_std[:, :n_half] + (alpha_map.unsqueeze(1) if alpha_map is not None else 0.5) * x_diff_part
        x_final_2 = x_std[:, n_half:]

        x = torch.cat([x_final_1, x_final_2], dim=1).transpose(1, 2).reshape(B, N_q, C)
        return self.proj_drop(self.proj(self.attn_drop(x)))

class DiffCrossMixerBlock(nn.Module):
    def __init__(self, dim, cfg_attn):
        super().__init__()
        self.norm_q = nn.LayerNorm(dim)
        self.norm_kv = nn.LayerNorm(dim)
        self.norm_ffn = nn.LayerNorm(dim)
        self.injector = EntropyInjector(dim)
        self.diff_attn = DifferentialCrossAttention(dim, cfg_attn)
        self.ffn = nn.Sequential(nn.Linear(dim, dim * 4), nn.GELU(), nn.Dropout(cfg_attn['dropout']), nn.Linear(dim * 4, dim))

    def forward(self, x_q, x_kv, coords_q, coords_k, alpha_map=None, entropy_tokens=None):
        if entropy_tokens is not None: x_q = self.injector(x_q, entropy_tokens)
        x = x_q + self.diff_attn(x_q=self.norm_q(x_q), x_kv=self.norm_kv(x_kv), coords_q=coords_q, coords_k=coords_k, alpha_map=alpha_map)
        return x + self.ffn(self.norm_ffn(x))

class EntropyEstimator(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.net = nn.Sequential(nn.Conv2d(dim * 2, dim // 2, kernel_size=3, padding=1, bias=False), nn.GroupNorm(8, dim // 2), nn.ReLU(inplace=True), nn.Conv2d(dim // 2, 1, kernel_size=1), nn.Softplus())
    def forward(self, ir, vis):
        return self.net(torch.cat([ir, vis], dim=1))

class DynamicFusionModule(nn.Module):
    def __init__(self, dim, cfg_model, cfg_loss):
        super().__init__()
        self.dim = dim
        self.cfg_fusion = cfg_model['fusion']
        self.cfg_loss = cfg_loss
        
        self.freq_rect_ir = FrequencyRectificationModule(dim, self.cfg_fusion['freq_inject_ratio'])
        self.freq_rect_vis = FrequencyRectificationModule(dim, self.cfg_fusion['freq_inject_ratio'])
        self.rect_ir = FeatureRectificationModule(dim)
        self.rect_vis = FeatureRectificationModule(dim)
        self.high_freq_enhance = AdaptiveHighFreqEnhancement(dim)
        self.morph_layer = LearnableMorphologicalLayer(dim)
        self.init_fusion = nn.Sequential(nn.Conv2d(dim * 2, dim, 1), nn.LayerNorm(dim))
        self.alpha_net = nn.Sequential(nn.Linear(1, 16), nn.SiLU(), nn.Linear(16, 1), nn.Sigmoid())
        self.entropy_estimator = EntropyEstimator(dim)
        self.mixer_ir = DiffCrossMixerBlock(dim, cfg_model['attention'])
        self.mixer_vis = DiffCrossMixerBlock(dim, cfg_model['attention'])
        self.context_refine = MultiScaleRefinementBlock(dim)
        self.aux_head = nn.Conv2d(dim, cfg_model['num_classes'], kernel_size=1)

    def forward(self, f_ir, f_vis, gt_entropy=None, gt_entropy_vis=None, gt_entropy_ir=None):
        if self.training:
            prob = torch.rand(1).item()
            if prob < self.cfg_fusion['train_drop_ir_prob']: f_ir = torch.zeros_like(f_ir)
            elif prob < (self.cfg_fusion['train_drop_ir_prob'] + self.cfg_fusion['train_drop_vis_prob']): f_vis = torch.zeros_like(f_vis)

        # 🎯 严格复原串行覆盖逻辑！绝对不能揉成一行！
        f_ir = self.freq_rect_ir(f_ir, f_vis)
        f_vis = self.freq_rect_vis(f_vis, f_ir)

        f_ir = self.rect_ir(f_ir, f_vis)
        f_vis = self.rect_vis(f_vis, f_ir)
        # ==================================

        B, C, H, W = f_ir.shape
        device = f_ir.device

        base_feat_sum = self.init_fusion[1](self.init_fusion[0](torch.cat([f_ir, f_vis], dim=1)).permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
        pred_entropy = self.entropy_estimator(f_ir, f_vis)

        distill_loss = torch.tensor(0.0, device=device)
        if self.training and gt_entropy is not None:
            if gt_entropy.shape[-2:] != pred_entropy.shape[-2:]: gt_entropy = F.interpolate(gt_entropy, size=pred_entropy.shape[-2:], mode='bilinear')
            distill_loss = (F.smooth_l1_loss(pred_entropy, gt_entropy, reduction='none') * (1.0 + 4.0 * gt_entropy / (gt_entropy.max() + 1e-6))).mean()

        selection_mask = (pred_entropy > (pred_entropy.mean(dim=(2, 3), keepdim=True) * self.cfg_fusion['entropy_tol'])).float()
        flat_entropy, flat_ir, flat_vis, mask_flat = [t.flatten(2).transpose(1, 2) for t in (pred_entropy, f_ir, f_vis, selection_mask)]
        final_canvas = base_feat_sum.flatten(2).transpose(1, 2).clone()
        aux_loss = distill_loss * self.cfg_loss['distill_multiplier'] 

        for b in range(B):
            indices = torch.nonzero(mask_flat[b, :, 0] > 0.5).squeeze(1)
            if indices.numel() > 0:
                coords = torch.stack([torch.div(indices, W, rounding_mode='floor'), indices % W], dim=1).unsqueeze(0).float().to(device)
                sel_ir, sel_vis, sel_entropy = [t[b, indices].unsqueeze(0) for t in (flat_ir, flat_vis, flat_entropy)]
                alpha_vals = self.alpha_net(sel_entropy)

                enhanced_ir = checkpoint(self.mixer_ir, sel_ir, sel_vis, coords, coords, alpha_vals, sel_entropy, use_reentrant=False)
                enhanced_vis = checkpoint(self.mixer_vis, sel_vis, sel_ir, coords, coords, alpha_vals, sel_entropy, use_reentrant=False)

                # 🎯 严格复原权重叠加逻辑
                residual = (enhanced_ir - sel_ir) + (enhanced_vis - sel_vis)
                fusion_weight = self.cfg_fusion['residual_base'] + self.cfg_fusion['residual_dyn'] * torch.tanh(sel_entropy)
                weighted_residual = residual * fusion_weight
                final_canvas[b, indices] += weighted_residual.squeeze(0)

        f_final = self.morph_layer(self.high_freq_enhance(self.context_refine(final_canvas.transpose(1, 2).view(B, C, H, W))))
        return f_final, aux_loss, self.aux_head(f_final)