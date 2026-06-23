import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.ops import sigmoid_focal_loss

class BinarySUMLoss(nn.Module):
    def __init__(self, cfg_loss):
        super().__init__()
        self.theta = cfg_loss['binary_sum_theta']
        self.focal_weight = cfg_loss['focal_weight']
        self.dice_weight = cfg_loss['dice_weight']
        self.alpha = cfg_loss['focal_alpha']
        self.gamma = cfg_loss['focal_gamma']

    def forward(self, pred_logits, gt_semantic, uncertain_map):
        gt_binary = (gt_semantic > 0).float().unsqueeze(1)
        if uncertain_map.shape[-2:] != pred_logits.shape[-2:]:
            uncertainty = F.interpolate(uncertain_map, size=pred_logits.shape[-2:], mode='bilinear')
        else:
            uncertainty = uncertain_map
        certainty = 1.0 - uncertainty

        loss_focal_raw = sigmoid_focal_loss(pred_logits, gt_binary, alpha=self.alpha, gamma=self.gamma, reduction='none')
        loss_focal_weighted = loss_focal_raw * certainty
        term_focal = loss_focal_weighted.mean() * self.focal_weight

        valid_mask = (certainty > self.theta).float()
        pred_probs = torch.sigmoid(pred_logits)
        intersection = (pred_probs * gt_binary * valid_mask).sum(dim=(2, 3))
        union = (pred_probs * valid_mask).sum(dim=(2, 3)) + (gt_binary * valid_mask).sum(dim=(2, 3))
        dice_score = (2. * intersection + 1.0) / (union + 1.0)
        term_dice = (1.0 - dice_score.mean()) * self.dice_weight

        return term_focal + term_dice

class StandardSegLoss(nn.Module):
    def __init__(self, cfg_model, cfg_loss, phase_cfg, ignore_index=255):
        super().__init__()
        self.num_classes = cfg_model['num_classes']
        self.ignore_index = ignore_index
        self.edge_loss_weight = cfg_loss['edge_loss_base']
        self.edge_threshold = cfg_loss['edge_threshold']
        self.class_weights = torch.tensor(phase_cfg['class_weights']).float()

    def _generate_gt_edge(self, labels):
        target_one_hot = F.one_hot(labels, num_classes=self.num_classes).permute(0, 3, 1, 2).float()
        laplacian_kernel = torch.tensor([[-1, -1, -1], [-1, 8, -1], [-1, -1, -1]], dtype=torch.float32, device=labels.device)
        laplacian_kernel = laplacian_kernel.view(1, 1, 3, 3).repeat(self.num_classes, 1, 1, 1)
        edge_per_class = F.conv2d(target_one_hot, laplacian_kernel, padding=1, groups=self.num_classes)
        edge_map = torch.abs(edge_per_class).sum(dim=1, keepdim=True)
        return (edge_map > self.edge_threshold).float()

    def forward(self, preds, labels, pred_edge=None):
        device = preds.device
        if self.class_weights.device != device:
            self.class_weights = self.class_weights.to(device)

        loss_ce = F.cross_entropy(preds, labels, weight=self.class_weights, ignore_index=self.ignore_index)
        probs = F.softmax(preds, dim=1)
        valid_mask = (labels != self.ignore_index).float().unsqueeze(1)
        target_safe = labels.clone()
        target_safe[labels == self.ignore_index] = 0
        target_one_hot = F.one_hot(target_safe, num_classes=self.num_classes).permute(0, 3, 1, 2).float()

        intersection = (probs * target_one_hot * valid_mask).sum(dim=(2, 3))
        cardinality = (probs * valid_mask).sum(dim=(2, 3)) + (target_one_hot * valid_mask).sum(dim=(2, 3))
        dice_score = (2. * intersection + 1e-6) / (cardinality + 1e-6)
        weighted_dice_loss = ((1.0 - dice_score) * self.class_weights).mean()
        total_loss = loss_ce + 1.0 * weighted_dice_loss

        loss_edge_val = torch.tensor(0.0, device=device)
        if pred_edge is not None:
            with torch.no_grad():
                gt_edge = self._generate_gt_edge(labels)
            if pred_edge.shape[-2:] != gt_edge.shape[-2:]:
                pred_edge = F.interpolate(pred_edge, size=gt_edge.shape[-2:], mode='bilinear')
            
            with torch.amp.autocast('cuda', enabled=False):
                pred_edge_safe = torch.clamp(pred_edge.float(), min=1e-6, max=1.0 - 1e-6)
                gt_edge_safe = gt_edge.float()
                num_pos = torch.sum(gt_edge_safe == 1.0).clamp(min=1.0)
                num_neg = torch.sum(gt_edge_safe == 0.0)
                pos_weight = num_neg / num_pos
                
                bce_edge = F.binary_cross_entropy(pred_edge_safe, gt_edge_safe, reduction='none')
                weight_matrix = torch.where(gt_edge_safe == 1.0, pos_weight, torch.tensor(1.0, device=device))
                bce_edge = (bce_edge * weight_matrix).mean()

                inter = (pred_edge_safe * gt_edge_safe).sum(dim=(2, 3))
                union = pred_edge_safe.sum(dim=(2, 3)) + gt_edge_safe.sum(dim=(2, 3))
                dice_edge = 1.0 - (2.0 * inter + 1e-5) / (union + 1e-5)
                loss_edge_val = bce_edge + dice_edge.mean()

            total_loss += self.edge_loss_weight * loss_edge_val 

        return total_loss, {"CE": loss_ce.item(), "Dice": weighted_dice_loss.item(), "Edge": loss_edge_val.item()}