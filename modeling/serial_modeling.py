import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from sam2.modeling.fusion import DynamicFusionModule
from sam2.modeling.segformer_head import SegFormerHead

def _get_hiera_dim(trunk):
    if hasattr(trunk, 'patch_embed') and hasattr(trunk.patch_embed, 'proj'):
        proj = trunk.patch_embed.proj
        if hasattr(proj, 'out_channels'): return proj.out_channels
        if hasattr(proj, 'out_features'): return proj.out_features
    if hasattr(trunk, 'pos_embed') and trunk.pos_embed is not None: return trunk.pos_embed.shape[-1]
    if hasattr(trunk, 'blocks') and len(trunk.blocks) > 0:
        b0 = trunk.blocks[0]
        if hasattr(b0, 'norm1') and hasattr(b0.norm1, 'normalized_shape'): return b0.norm1.normalized_shape[0]
    for attr in ['embed_dim', 'dim', 'd_model', 'num_features']:
        if hasattr(trunk, attr): return getattr(trunk, attr)
    raise AttributeError("无法自动检测 Hiera 的维度！")

class SerialSAM2Backbone(nn.Module):
    def __init__(self, base_sam, moe_class, cfg_moe, feature_channels=None):
        super().__init__()
        self.base_sam = base_sam
        if feature_channels is None:
            embed_dim = _get_hiera_dim(base_sam.image_encoder.trunk)
            feature_channels = [embed_dim * (2 ** i) for i in range(4)]

        for param in self.base_sam.parameters(): param.requires_grad = False
        self.shared_moe_layers = nn.ModuleList([moe_class(dim=ch, cfg_moe=cfg_moe) for ch in feature_channels])

    def run_serial_stream(self, image, moe_layers):
        trunk = self.base_sam.image_encoder.trunk
        x = trunk.patch_embed(image)
        if trunk.pos_embed is not None:
            pos_embed = trunk.pos_embed
            B, H, W, C = x.shape
            if pos_embed.shape[-1] != C and pos_embed.shape[1] == C: pos_embed = pos_embed.permute(0, 2, 3, 1)
            if pos_embed.shape[1] != H or pos_embed.shape[2] != W:
                pos_embed = pos_embed.permute(0, 3, 1, 2)
                pos_embed = F.interpolate(pos_embed, size=(H, W), mode='bilinear', align_corners=False)
                pos_embed = pos_embed.permute(0, 2, 3, 1)
            x = x + pos_embed

        features = []
        total_aux_loss = 0.0
        stage_idx = 0
        for i, blk in enumerate(trunk.blocks):
            x = checkpoint(blk, x, use_reentrant=False) if self.training and x.requires_grad else blk(x)
            if i in trunk.stage_ends:
                
                # ====================================================================
                # 🌟 拦截点 3：根据外界传入的指令，决定是否激活 C-MOE
                # getattr(self, 'use_cmoe', True) 保证了即使不传参数，默认也是满血运行
                # ====================================================================
                use_cmoe = getattr(self, 'use_cmoe', True)
                if use_cmoe:
                    x_out, aux_loss = moe_layers[stage_idx](x.permute(0, 3, 1, 2))
                    total_aux_loss += aux_loss
                    x = x + x_out.permute(0, 2, 3, 1)
                
                # 无论是否经过 MOE，都将该层的特征送入列表往下传
                features.append(x.permute(0, 3, 1, 2))
                stage_idx += 1
                
        return features, total_aux_loss

    def forward(self, img_rgb, img_ir):
        feats_rgb, loss_rgb = self.run_serial_stream(img_rgb, self.shared_moe_layers)
        feats_ir, loss_ir = self.run_serial_stream(img_ir, self.shared_moe_layers)
        return feats_rgb, feats_ir, (loss_rgb + loss_ir)

class SerialSegModel(nn.Module):
    def __init__(self, base_sam, moe_class, cfg_model, cfg_loss):
        super().__init__()
        self.backbone = SerialSAM2Backbone(base_sam, moe_class, cfg_model['moe'])
        embed_dim = _get_hiera_dim(base_sam.image_encoder.trunk)
        channels = [embed_dim * (2 ** i) for i in range(4)]
        self.fusion_layers = nn.ModuleList([DynamicFusionModule(ch, cfg_model, cfg_loss) for ch in channels])
        self.segformer_head = SegFormerHead(in_channels=channels, cfg_model=cfg_model)

    def forward(self, vis, ir, gt_entropy_maps=None):
        pass # 由 MultiTaskSerialModel 实现具体前向传播