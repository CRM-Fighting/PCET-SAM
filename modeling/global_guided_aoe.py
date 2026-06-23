import torch
import torch.nn as nn
import torch.nn.functional as F
import math

class GlobalGuidedAoERouter(nn.Module):
    def __init__(self, d_model, cfg_moe):
        super().__init__()
        self.num_experts = cfg_moe['num_experts']
        self.d_low = d_model // 4
        self.topk = cfg_moe['active_experts']
        self.d_model = d_model
        dropout = cfg_moe['dropout']

        self.w_down = nn.Linear(d_model, self.num_experts * self.d_low, bias=False)
        self.expert_pos_embed = nn.Parameter(torch.randn(1, self.num_experts, self.d_low))
        self.global_proj = nn.Linear(d_model * 2, self.d_low) 
        self.interaction_attn = nn.MultiheadAttention(embed_dim=self.d_low, num_heads=4, dropout=dropout, batch_first=True)
        self.norm = nn.LayerNorm(self.d_low)

        optimal_groups = math.gcd(16, self.d_low)
        self.window_context = nn.Sequential(
            nn.Conv2d(self.d_low, self.d_low, kernel_size=3, padding=1, groups=self.d_low, bias=False),
            nn.GroupNorm(optimal_groups, self.d_low) 
        )

        self.router_query_proj = nn.Sequential(nn.Linear(self.d_low, self.d_low), nn.LayerNorm(self.d_low), nn.GELU(), nn.Linear(self.d_low, self.d_low))
        self.router_key_proj = nn.Linear(self.d_low, self.d_low)
        self.act = nn.GELU()
        self.w_up = nn.Parameter(torch.randn(self.num_experts, self.d_low, d_model))

        self._init_weights()

    def _init_weights(self):
        nn.init.normal_(self.w_down.weight, std=0.02)
        nn.init.normal_(self.expert_pos_embed, std=0.02)
        nn.init.normal_(self.w_up, std=0.02)
        nn.init.xavier_uniform_(self.router_key_proj.weight)
        for m in self.router_query_proj:
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)

    def _sparse_w_up(self, feats, indices):
        N, topk, d_low = feats.shape
        d_model = self.w_up.shape[2]
        output = torch.zeros(N, topk, d_model, device=feats.device, dtype=feats.dtype)
        for i in range(self.num_experts):
            expert_mask = (indices == i) 
            if not expert_mask.any(): continue
            expert_feats = feats[expert_mask] 
            expert_out = torch.matmul(expert_feats, self.w_up[i]) 
            output[expert_mask] = expert_out
        return output

    def forward(self, x):
        B, C, H, W = x.shape
        x_flat = x.flatten(2).transpose(1, 2) 

        all_pixel_expert_feats = self.w_down(x_flat).view(-1, self.num_experts, self.d_low) 
        ctx_avg = x.mean(dim=(2, 3)) 
        ctx_max = x.amax(dim=(2, 3)) 
        global_ctx_raw = torch.cat([ctx_avg, ctx_max], dim=-1) 
        global_ctx = self.global_proj(global_ctx_raw).unsqueeze(1).expand(B, H * W, -1).reshape(-1, 1, self.d_low)

        expert_feats_with_pos = all_pixel_expert_feats + self.expert_pos_embed
        interaction_seq = torch.cat([global_ctx, expert_feats_with_pos], dim=1)
        interacted_seq, _ = self.interaction_attn(interaction_seq, interaction_seq, interaction_seq)
        interacted_seq = self.norm(interacted_seq + interaction_seq)
        refined_experts = interacted_seq[:, 1:, :] 

        local_base = refined_experts.mean(dim=1).view(B, H, W, self.d_low).permute(0, 3, 1, 2)
        local_window_feat = self.window_context(local_base).flatten(2).transpose(1, 2).reshape(-1, 1, self.d_low)

        router_query = self.router_query_proj(global_ctx)
        router_key = self.router_key_proj(refined_experts + local_window_feat) 
        routing_logits = torch.matmul(router_query, router_key.transpose(1, 2)).squeeze(1) / math.sqrt(self.d_low)
        pixel_router_probs = F.softmax(routing_logits, dim=-1) 

        topk_weights, topk_indices = torch.topk(pixel_router_probs, self.topk, dim=-1)
        self.last_routing_indices = topk_indices.detach().cpu()
        self.last_routing_shape = (B, H, W)
        topk_weights = topk_weights / topk_weights.sum(dim=-1, keepdim=True)
        gather_indices = topk_indices.unsqueeze(-1).expand(-1, -1, self.d_low)
        selected_feats = torch.gather(all_pixel_expert_feats, 1, gather_indices)
        activated_feats = self.act(selected_feats)
        expert_outputs = self._sparse_w_up(activated_feats, topk_indices) 
        weighted_outputs = (expert_outputs * topk_weights.unsqueeze(-1)).sum(dim=1)
        final_output = weighted_outputs.view(B, H, W, C).permute(0, 3, 1, 2)

        mean_prob = pixel_router_probs.mean(dim=0)
        one_hot = torch.zeros_like(pixel_router_probs).scatter_(1, topk_indices, 1.0)
        mean_load = one_hot.mean(dim=0)
        aux_loss = self.num_experts * torch.sum(mean_prob * mean_load)

        return final_output, aux_loss

class GlobalGuidedAoEBlock(nn.Module):
    def __init__(self, dim, cfg_moe):
        super().__init__()
        self.moe = GlobalGuidedAoERouter(d_model=dim, cfg_moe=cfg_moe)
    def forward(self, x):
        moe_out, aux_loss = self.moe(x)
        return x + moe_out, aux_loss