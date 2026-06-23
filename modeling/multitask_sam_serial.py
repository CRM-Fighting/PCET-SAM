import torch
import torch.nn as nn
import torch.nn.functional as F
from sam2.modeling.serial_modeling import SerialSegModel
from sam2.modeling.fusion import DynamicFusionModule

class MultiTaskSerialModel(SerialSegModel):
    def __init__(self, base_sam, moe_class, cfg_model, cfg_loss):
        super().__init__(base_sam, moe_class, cfg_model, cfg_loss)
        self.channels = [144, 288, 576, 1152]
        self.fusion_layers = nn.ModuleList([DynamicFusionModule(dim=ch, cfg_model=cfg_model, cfg_loss=cfg_loss) for ch in self.channels[1:]])

        # ====================================================================
        # 🌟 消融实验核心开关读取
        # ====================================================================
        self.use_cmoe = cfg_model.get('use_cmoe', True)             # 是否使用混合专家路由
        self.use_fusion = cfg_model.get('use_fusion', True)         # 是否使用先验熵图融合
        self.use_edge_head = cfg_model.get('use_edge_head', True)   # 是否使用边缘增强分割头
        
        # 将 C-MOE 的开关状态下发给 Backbone，让骨干网络知道是否要激活专家
        self.backbone.use_cmoe = self.use_cmoe
        # ====================================================================

        for param in self.backbone.base_sam.sam_prompt_encoder.parameters(): param.requires_grad = False
        for param in self.backbone.base_sam.sam_mask_decoder.parameters(): param.requires_grad = False
        self.backbone.base_sam.sam_mask_decoder.use_high_res_features = False
        self.sam_proj_s4 = nn.Conv2d(1152, 256, kernel_size=1)

        c1_dim = self.channels[0] * 2
        self.stage1_fusion = nn.Sequential(
            nn.Conv2d(c1_dim, c1_dim, kernel_size=3, padding=1, groups=c1_dim), 
            nn.Conv2d(c1_dim, c1_dim, kernel_size=1),                           
            nn.GroupNorm(16, c1_dim),
            nn.GELU()
        )

    def get_prompt(self, gt):
        B, H, W = gt.shape
        coords, labels = [], []
        for i in range(B):
            y, x = torch.where(gt[i] > 0)
            if len(y) > 0:
                idx = torch.randint(len(y), (1,)).item()
                coords.append([x[idx].item(), y[idx].item()])
                labels.append(1)
            else:
                coords.append([W // 2, H // 2])
                labels.append(0)
        return torch.tensor(coords, device=gt.device).unsqueeze(1).float(), torch.tensor(labels, device=gt.device).unsqueeze(1)

    def run_sam_head(self, feat, gt, proj):
        sam_feat = proj(feat)
        target_size = sam_feat.shape[-2:]
        pt_c, pt_l = self.get_prompt(gt)

        with torch.no_grad():
            sparse, dense = self.backbone.base_sam.sam_prompt_encoder(points=(pt_c, pt_l), boxes=None, masks=None)

        if dense.shape[-2:] != target_size: dense = F.interpolate(dense, size=target_size, mode='bilinear', align_corners=False)
        pe = self.backbone.base_sam.sam_prompt_encoder.get_dense_pe()
        if pe.shape[-2:] != target_size: pe = F.interpolate(pe, size=target_size, mode='bilinear', align_corners=False)

        low_res, _, _, _ = self.backbone.base_sam.sam_mask_decoder(
            image_embeddings=sam_feat, image_pe=pe, sparse_prompt_embeddings=sparse,
            dense_prompt_embeddings=dense, multimask_output=False, repeat_image=False, high_res_features=None
        )
        return low_res

    def forward(self, vis, ir, gt_semantic=None, gt_entropy_maps=None, gt_entropy_vis=None, gt_entropy_ir=None):
        # 1. 骨干网络特征提取 (是否经过 MOE 由 self.backbone 内部判断)
        feats_rgb, feats_ir, moe_loss = self.backbone(vis, ir)
        fused = [self.stage1_fusion(torch.cat([feats_rgb[0], feats_ir[0]], dim=1))]
        total_fusion_loss, final_aux_logits = 0, None

        # 2. 多阶段特征融合
        for i in range(3):
            # 🌟 拦截点 1：根据开关决定融合策略
            if self.use_fusion:
                # 【满血版】走动态熵图融合路线
                ent_sum = gt_entropy_maps[i + 1] if gt_entropy_maps is not None else None
                ent_vis = gt_entropy_vis[i + 1] if gt_entropy_vis is not None else None
                ent_ir = gt_entropy_ir[i + 1] if gt_entropy_ir is not None else None

                f_out, f_loss, aux_logit = self.fusion_layers[i](
                    f_ir=feats_ir[i + 1], f_vis=feats_rgb[i + 1], 
                    gt_entropy=ent_sum, gt_entropy_vis=ent_vis, gt_entropy_ir=ent_ir
                )
                total_fusion_loss += f_loss
                if i == 2: final_aux_logits = aux_logit
            else:
                # 【Baseline】朴素融合：直接将 RGB 和 IR 特征按元素相加
                f_out = feats_rgb[i + 1] + feats_ir[i + 1]

            fused.append(f_out)

        # 3. 分割预测头
        # 🌟 拦截点 2：根据开关决定是否传入高频细节特征。如果不传(None)，SegFormerHead自动退化为Baseline
        detail_feature = fused[0] if self.use_edge_head else None
        ret = self.segformer_head(fused, detail_feat=detail_feature)
        
        seg_logits, edge_prompt = ret if (self.training and isinstance(ret, tuple)) else (ret, None)
        seg_logits = F.interpolate(seg_logits, size=vis.shape[2:], mode='bilinear')

        sam_preds = {}
        if gt_semantic is not None:
            H, W = vis.shape[2:]
            sam_preds['rgb_s4'] = F.interpolate(self.run_sam_head(feats_rgb[-1], gt_semantic, self.sam_proj_s4), size=(H, W), mode='bilinear')
            sam_preds['ir_s4'] = F.interpolate(self.run_sam_head(feats_ir[-1], gt_semantic, self.sam_proj_s4), size=(H, W), mode='bilinear')

        return seg_logits, sam_preds, moe_loss, total_fusion_loss, final_aux_logits, edge_prompt