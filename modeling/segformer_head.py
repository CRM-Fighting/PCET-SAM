import torch
import torch.nn as nn
import torch.nn.functional as F

class MLP(nn.Module):
    def __init__(self, input_dim, embed_dim):
        super().__init__()
        self.proj = nn.Linear(input_dim, embed_dim)
    def forward(self, x):
        return self.proj(x.flatten(2).transpose(1, 2))

class SegFormerHead(nn.Module):
    def __init__(self, in_channels, cfg_model):
        super().__init__()
        self.num_classes = cfg_model['num_classes']
        cfg_seg = cfg_model['segformer']
        embedding_dim = cfg_seg['embedding_dim']
        c1_in_dim = in_channels[0] * 2

        self.linear_c4 = MLP(in_channels[3], embedding_dim)
        self.linear_c3 = MLP(in_channels[2], embedding_dim)
        self.linear_c2 = MLP(in_channels[1], embedding_dim)
        self.linear_c1 = MLP(c1_in_dim, embedding_dim)

        self.detail_proj = nn.Sequential(
            nn.Conv2d(c1_in_dim, embedding_dim, 1, bias=False), 
            nn.GroupNorm(16, embedding_dim), 
            nn.ReLU(inplace=True)
        )
        
        # 🌟 修复1: 必须将 bias=False 改为 bias=True，我们需要用负偏置来压制 Sigmoid
        self.edge_extractor = nn.Sequential(
            nn.Conv2d(c1_in_dim, embedding_dim, 1), 
            nn.InstanceNorm2d(embedding_dim), 
            nn.ReLU(), 
            nn.Conv2d(embedding_dim, 1, kernel_size=3, padding=1, bias=True), # 修改了这里！
            nn.Sigmoid()
        )
        
        self.linear_fuse = nn.Sequential(
            nn.Conv2d(embedding_dim * 4, embedding_dim, kernel_size=1, bias=False), 
            nn.GroupNorm(32, embedding_dim), 
            nn.ReLU(inplace=True)
        )
        self.dropout = nn.Dropout(cfg_seg['dropout'])
        self.linear_pred = nn.Conv2d(embedding_dim, self.num_classes, kernel_size=1)

    def init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.trunc_normal_(m.weight, std=.02)
                if m.bias is not None: nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
                if m.bias is not None: nn.init.constant_(m.bias, 0)
            elif isinstance(m, (nn.BatchNorm2d, nn.GroupNorm, nn.InstanceNorm2d)):
                nn.init.constant_(m.weight, 1)
                if m.bias is not None: nn.init.constant_(m.bias, 0)

        # ====================================================================
        # 🌟 修复2: 终极零初始化解药 (Dormant Initialization)
        # ====================================================================
        # 1. 休眠 Detail Proj：防止未经训练的 d_feat 给主干注入随机噪声
        nn.init.constant_(self.detail_proj[0].weight, 0)

        # 2. 休眠 Edge Extractor：权重设为0，偏置设为 -5.0
        # 为什么是 -5.0？因为 Sigmoid(-5.0) ≈ 0.006。
        # 这样初始的 edge_prompt 几乎全为0，_c * (1.0 + 0) ≈ _c，完美保护主特征！
        nn.init.constant_(self.edge_extractor[3].weight, 0)
        nn.init.constant_(self.edge_extractor[3].bias, -5.0)
        # ====================================================================

    def forward(self, inputs, detail_feat=None):
        c1, c2, c3, c4 = inputs
        n = c4.shape[0]

        _c4 = F.interpolate(self.linear_c4(c4).permute(0,2,1).reshape(n,-1,c4.shape[2],c4.shape[3]), size=c1.shape[2:], mode='bilinear', align_corners=False)
        _c3 = F.interpolate(self.linear_c3(c3).permute(0,2,1).reshape(n,-1,c3.shape[2],c3.shape[3]), size=c1.shape[2:], mode='bilinear', align_corners=False)
        _c2 = F.interpolate(self.linear_c2(c2).permute(0,2,1).reshape(n,-1,c2.shape[2],c2.shape[3]), size=c1.shape[2:], mode='bilinear', align_corners=False)
        _c1 = self.linear_c1(c1).permute(0,2,1).reshape(n,-1,c1.shape[2],c1.shape[3])

        _c = self.linear_fuse(torch.cat([_c4, _c3, _c2, _c1], dim=1))

        edge_prompt = None
        if detail_feat is not None:
            d_feat = self.detail_proj(detail_feat)
            if d_feat.shape[-2:] != _c.shape[-2:]: d_feat = F.interpolate(d_feat, size=_c.shape[-2:], mode='bilinear', align_corners=False)
            
            edge_prompt = self.edge_extractor(detail_feat)
            if edge_prompt.shape[-2:] != _c.shape[-2:]: edge_prompt = F.interpolate(edge_prompt, size=_c.shape[-2:], mode='bilinear', align_corners=False)
            
            # 经过刚才的休眠初始化，这里在 Epoch 1 时相当于 _c = _c * 1.0 + 0
            _c = _c * (1.0 + edge_prompt) + d_feat

        x = self.linear_pred(self.dropout(_c))
        return (x, edge_prompt) if self.training and detail_feat is not None else x