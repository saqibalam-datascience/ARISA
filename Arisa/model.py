"""
model.py — ARISA: Adaptive Residual Image Sampling Architecture for UAV LiDAR Point Cloud Semantic Segmentation Using Multimodality.

Components:
  - InvertedResidualFPN (2D image stream: 291,168 params)
  - Continuous bilinear image-feature sampling
  - Point stream MLP backbone (RawCentroidEncoding + PFFN: 75,072 params)
  - Concat fusion neck (33,024 params)
  - Deformable continuous sampling (DC-Sample: 8,450 params)
  - Refinement trunk (49,664 params)
  - Pre-LayerNorm residual highway with learned scalar alpha (257 params)
  - Primary classification head (19,091 params for 19 classes)
  - Single-exit inference via forward_inference()

Total Parameters (19 classes): 476,726 parameters (~0.48M).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


ARISA_SPECIFICATIONS = {
    'model': 'ARISA',
    'point_backbone': 'Raw 3D Point MLP + Feed-Forward Trunk',
    'dc_sample': 'Retained (+/- 3.0px)',
    'dc_mode': 'Configurable: learned (default) | rigid | shuffled',
    'primary_loss': 'CE(z2) + 0.5 * Lovasz(z2) + 0.01 * L2_offsets',
    'inference_mode': 'single-exit Stage 2 forward_inference',
    'target_parameters': 476726,
}


# ===================================================================== #
# Utility & Layer Normalization Modules
# ===================================================================== #

class PointLayerNorm(nn.Module):
    """LayerNorm over channel dimension of (B, C, N) point tensors.

    Permutes (B, C, N) -> (B, N, C) -> LayerNorm(C) -> (B, C, N).
    Deterministic at any batch size.
    """
    def __init__(self, channels: int, eps: float = 1e-5):
        super().__init__()
        self.ln = nn.LayerNorm(channels, eps=eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.ln(x.permute(0, 2, 1)).permute(0, 2, 1)


# ===================================================================== #
# 1. 2D Image Stream: Efficient Inverted-Residual FPN (Eff-FPN)
# ===================================================================== #

class SqueezeExcitation2d(nn.Module):
    """Channel-wise Squeeze-and-Excitation block."""
    def __init__(self, channels: int, reduction: int = 4):
        super().__init__()
        reduced = max(channels // reduction, 8)
        self.fc = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, reduced, 1, bias=False),
            nn.SiLU(inplace=True),
            nn.Conv2d(reduced, channels, 1, bias=False),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.fc(x)


class InvertedResidualBlock2d(nn.Module):
    """Inverted Bottleneck block with 7x7 Depthwise Conv & SE Gating."""
    def __init__(self, in_ch: int, out_ch: int, stride: int = 1, expand_ratio: int = 2):
        super().__init__()
        self.stride = stride
        self.use_residual = (stride == 1 and in_ch == out_ch)
        hidden_ch = in_ch * expand_ratio

        layers = []
        if expand_ratio != 1:
            layers.extend([
                nn.Conv2d(in_ch, hidden_ch, 1, bias=False),
                nn.GroupNorm(8, hidden_ch),
                nn.SiLU(inplace=True),
            ])

        layers.extend([
            nn.Conv2d(hidden_ch, hidden_ch, kernel_size=7, stride=stride, padding=3, groups=hidden_ch, bias=False),
            nn.GroupNorm(8, hidden_ch),
            nn.SiLU(inplace=True),
            SqueezeExcitation2d(hidden_ch, reduction=4),
            nn.Conv2d(hidden_ch, out_ch, 1, bias=False),
            nn.GroupNorm(8, out_ch),
        ])

        self.conv = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.use_residual:
            return x + self.conv(x)
        return self.conv(x)


class InvertedResidualFPN(nn.Module):
    """Streamlined 2D Inverted-Residual Feature Pyramid Network (Eff-FPN).

    Produces high-resolution semantic map:
      - P2: (B, 128, H/2, W/2) with large effective receptive field.
    Total parameters: 291,168.
    """
    def __init__(self, out_channels: int = 128):
        super().__init__()
        # Stem (H, W) -> (H/2, W/2)
        self.stem = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, stride=1, padding=1, bias=False),
            nn.GroupNorm(8, 32),
            nn.SiLU(inplace=True),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1, bias=False),
            nn.GroupNorm(8, 64),
            nn.SiLU(inplace=True),
        )

        # Stage 1: (H/2, W/2), 64 channels
        self.stage1 = nn.Sequential(
            InvertedResidualBlock2d(64, 64, stride=1, expand_ratio=2),
            InvertedResidualBlock2d(64, 64, stride=1, expand_ratio=2),
        )

        # Stage 2: (H/4, W/4), 96 channels
        self.down2 = nn.Sequential(
            nn.Conv2d(64, 96, kernel_size=3, stride=2, padding=1, bias=False),
            nn.GroupNorm(8, 96),
            nn.SiLU(inplace=True),
        )
        self.stage2 = nn.Sequential(
            InvertedResidualBlock2d(96, 96, stride=1, expand_ratio=2),
            InvertedResidualBlock2d(96, 96, stride=1, expand_ratio=2),
        )

        # Lateral projections to out_channels (128)
        self.lat2 = nn.Conv2d(96, out_channels, 1, bias=False)
        self.lat1 = nn.Conv2d(64, out_channels, 1, bias=False)

        # Smooth convolution for P2
        self.smooth_p2 = nn.Sequential(
            nn.Conv2d(out_channels, out_channels, 3, padding=1, groups=out_channels, bias=False),
            nn.GroupNorm(8, out_channels),
            nn.SiLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        c1 = self.stage1(self.stem(x))          # (B, 64, H/2, W/2)
        c2 = self.stage2(self.down2(c1))        # (B, 96, H/4, W/4)

        p2_lat = self.lat2(c2)                  # (B, 128, H/4, W/4)
        p2_up = F.interpolate(p2_lat, size=c1.shape[2:], mode='bilinear', align_corners=False)
        p1_lat = self.lat1(c1) + p2_up          # (B, 128, H/2, W/2)

        p2 = self.smooth_p2(p1_lat)             # (B, 128, H/2, W/2)
        return p2


# ===================================================================== #
# 2. 3D Point Stream: Raw 3D Point MLP Backbone
# ===================================================================== #

class RawCentroidEncoding(nn.Module):
    """Raw 3D Centroid Coordinate MLP Encoding."""
    def __init__(self, in_features: int = 3, out_channels: int = 128):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Conv1d(in_features, 64, 1, bias=False),
            PointLayerNorm(64),
            nn.GELU(),
            nn.Conv1d(64, out_channels, 1, bias=False),
            PointLayerNorm(out_channels),
            nn.GELU(),
        )

    def forward(self, xyz: torch.Tensor) -> torch.Tensor:
        return self.mlp(xyz)


class PointBackbone(nn.Module):
    """Point Stream Backbone for ARISA.

    Directly applies RawCentroidEncoding and Point Feed-Forward Network (PFFN).
    Total parameters: 75,072.
    """
    def __init__(self, in_features: int = 3, out_channels: int = 128):
        super().__init__()
        self.geo_enc = RawCentroidEncoding(in_features=in_features, out_channels=128)
        self.pffn = nn.Sequential(
            nn.Conv1d(128, 256, 1, bias=False),
            PointLayerNorm(256),
            nn.GELU(),
            nn.Conv1d(256, out_channels, 1, bias=False),
            PointLayerNorm(out_channels),
        )

    def forward(self, pc: torch.Tensor) -> torch.Tensor:
        xyz = pc[:, :3, :]
        h = self.geo_enc(xyz)
        f_P1 = h + self.pffn(h)
        return f_P1


# ===================================================================== #
# 3. Phase 1 Fusion Neck: Streamlined Concat Fusion
# ===================================================================== #

class ConcatCrossModalFusion(nn.Module):
    """Streamlined Multimodal Concatenation Neck."""
    def __init__(self, in_channels: int = 128, out_channels: int = 128):
        super().__init__()
        self.fuse = nn.Sequential(
            nn.Conv1d(in_channels * 2, out_channels, 1, bias=False),
            PointLayerNorm(out_channels),
            nn.GELU(),
        )

    def forward(self, f_pt: torch.Tensor, f_img: torch.Tensor) -> torch.Tensor:
        return self.fuse(torch.cat([f_pt, f_img], dim=1))


# ===================================================================== #
# 4. Phase 2 Refinement: Deformable Continuous Sampling & Residual Highway
# ===================================================================== #

class DeformableContinuousSampling(nn.Module):
    """Deformable Continuous Sub-Pixel Sampling (DC-Sample) with dc_mode switch.

    Modes:
      - 'learned' (default): Predicts offsets via tanh * max_offset_px and applies them.
      - 'rigid': Applied offsets are exactly zero (delta_u = delta_v = 0).
      - 'shuffled': Applied offsets are randomly permuted across points within the sample.
    """
    def __init__(
        self,
        feat_channels: int = 128,
        max_offset_px: float = 3.0,
        dc_mode: str = "learned",
    ):
        super().__init__()
        self.max_offset_px = float(max_offset_px)
        if dc_mode not in ("learned", "rigid", "shuffled"):
            raise ValueError(f"Invalid dc_mode: {dc_mode}. Expected 'learned', 'rigid', or 'shuffled'.")
        self.dc_mode = dc_mode

        self.offset_gen = nn.Sequential(
            nn.Conv1d(feat_channels, 64, 1, bias=False),
            PointLayerNorm(64),
            nn.GELU(),
            nn.Conv1d(64, 2, 1),
        )

    def sample_feature_map(self, feat_img: torch.Tensor, grid_norm: torch.Tensor) -> torch.Tensor:
        sampled = F.grid_sample(
            feat_img,
            grid_norm,
            mode='bilinear',
            padding_mode='border',
            align_corners=True,
        )
        return sampled.squeeze(-1)

    def forward(
        self,
        p2: torch.Tensor,
        proj_indices: torch.Tensor,
        orig_size: tuple,
        f1: torch.Tensor,
    ):
        orig_H, orig_W = orig_size
        B, N, _ = proj_indices.shape

        offsets = self.offset_gen(f1)
        pred_delta_u = torch.tanh(offsets[:, 0, :]) * self.max_offset_px
        pred_delta_v = torch.tanh(offsets[:, 1, :]) * self.max_offset_px

        if self.dc_mode == "learned":
            applied_delta_u = pred_delta_u
            applied_delta_v = pred_delta_v
        elif self.dc_mode == "rigid":
            applied_delta_u = torch.zeros_like(pred_delta_u)
            applied_delta_v = torch.zeros_like(pred_delta_v)
        elif self.dc_mode == "shuffled":
            applied_delta_u = torch.empty_like(pred_delta_u)
            applied_delta_v = torch.empty_like(pred_delta_v)
            for b in range(B):
                perm = torch.randperm(N, device=offsets.device)
                applied_delta_u[b] = pred_delta_u[b, perm]
                applied_delta_v[b] = pred_delta_v[b, perm]
        else:
            raise ValueError(f"Unknown dc_mode: {self.dc_mode}")

        row = proj_indices[:, :, 0] + applied_delta_v
        col = proj_indices[:, :, 1] + applied_delta_u

        x_norm = torch.clamp((col / max(orig_W - 1, 1)) * 2.0 - 1.0, -1.5, 1.5)
        y_norm = torch.clamp((row / max(orig_H - 1, 1)) * 2.0 - 1.0, -1.5, 1.5)
        grid = torch.stack([x_norm, y_norm], dim=-1).unsqueeze(2)

        f_img_sampled = self.sample_feature_map(p2, grid)
        return f_img_sampled, (pred_delta_u, pred_delta_v), (applied_delta_u, applied_delta_v)


# ===================================================================== #
# 5. Full Architecture: ARISA
# ===================================================================== #

class ARISA(nn.Module):
    """ARISA: Adaptive Residual Image Sampling Architecture for UAV LiDAR Point Cloud Semantic Segmentation Using Multimodality.

    Key properties:
      - Point stream uses raw 3D Cartesian coordinates with Feed-Forward trunk.
      - Deformable Continuous Sampling (DC-Sample, +/- 3.0px) with configurable dc_mode.
      - Single-exit Stage 2 inference.

    Total Parameters: 476,726.
    """
    def __init__(
        self,
        num_classes: int = 19,
        feature_num: int = 3,
        dropout_rate: float = 0.1,
        img_size: int = 256,
        dc_mode: str = "learned",
        max_offset_px: float = 3.0,
        **kwargs,
    ):
        super().__init__()
        self.num_classes = num_classes
        self.feature_num = feature_num
        self.dropout_rate = dropout_rate
        self.img_size = img_size

        # 1. 2D Visual Backbone (Inverted-Residual Eff-FPN: P2 128-D)
        self.img_fpn = InvertedResidualFPN(out_channels=128)

        # 2. Phase 1: Point Backbone & Concat Fusion
        self.pt_backbone = PointBackbone(in_features=feature_num, out_channels=128)
        self.concat_fuse1 = ConcatCrossModalFusion(in_channels=128, out_channels=128)

        # 3. Phase 2: Deformable Continuous Sampling & Residual Refinement
        self.deform_sample = DeformableContinuousSampling(
            feat_channels=128,
            max_offset_px=max_offset_px,
            dc_mode=dc_mode,
        )
        self.refine2 = nn.Sequential(
            nn.Conv1d(256, 128, 1, bias=False),
            PointLayerNorm(128),
            nn.GELU(),
            nn.Conv1d(128, 128, 1, bias=False),
            PointLayerNorm(128),
        )
        self.res_alpha = nn.Parameter(torch.tensor(0.5, dtype=torch.float32))
        self.ln_f2 = PointLayerNorm(128)
        self.head2 = nn.Sequential(
            nn.Conv1d(128, 128, 1, bias=False),
            PointLayerNorm(128),
            nn.GELU(),
            nn.Dropout(p=dropout_rate),
            nn.Conv1d(128, num_classes, 1),
        )

    @property
    def dc_mode(self) -> str:
        return self.deform_sample.dc_mode

    @dc_mode.setter
    def dc_mode(self, mode: str):
        if mode not in ("learned", "rigid", "shuffled"):
            raise ValueError(f"Invalid dc_mode '{mode}'. Expected 'learned', 'rigid', or 'shuffled'.")
        self.deform_sample.dc_mode = mode

    @staticmethod
    def continuous_bilinear_sample(
        feat_img: torch.Tensor,
        proj_indices: torch.Tensor,
        orig_size: tuple,
    ) -> torch.Tensor:
        orig_H, orig_W = orig_size
        row = proj_indices[:, :, 0]
        col = proj_indices[:, :, 1]
        x_norm = torch.clamp((col / max(orig_W - 1, 1)) * 2.0 - 1.0, -1.5, 1.5)
        y_norm = torch.clamp((row / max(orig_H - 1, 1)) * 2.0 - 1.0, -1.5, 1.5)
        grid = torch.stack([x_norm, y_norm], dim=-1).unsqueeze(2)
        sampled = F.grid_sample(feat_img, grid, mode='bilinear', padding_mode='border', align_corners=True)
        return sampled.squeeze(-1)

    def forward(self, point_cloud: torch.Tensor, img: torch.Tensor, proj_indices: torch.Tensor):
        if point_cloud.dim() == 3 and point_cloud.shape[-1] == self.feature_num:
            pc = point_cloud.permute(0, 2, 1)  # (B, 3, N)
        else:
            pc = point_cloud
        orig_size = (img.size(2), img.size(3))

        # Phase 1 Execution
        p2 = self.img_fpn(img)
        f_I1 = self.continuous_bilinear_sample(p2, proj_indices, orig_size)
        f_P1 = self.pt_backbone(pc)
        F1 = self.concat_fuse1(f_P1, f_I1)

        # Phase 2 Execution
        f_img_deform, pred_offsets, applied_offsets = self.deform_sample(p2, proj_indices, orig_size, F1)
        concat2 = torch.cat([F1, f_img_deform], dim=1)
        delta_F2 = self.refine2(concat2)

        alpha = self.res_alpha.to(F1.dtype)
        F2 = self.ln_f2(F1 + alpha * delta_F2)
        z2 = self.head2(F2)
        delta_norm2 = delta_F2.norm(dim=1).mean(dim=-1)

        return {
            'pred': z2,
            'pred2': z2,
            'delta_norm2': delta_norm2,
            'offsets': pred_offsets,
            'applied_offsets': applied_offsets,
            'F1': F1,
            'F2': F2,
        }

    @torch.no_grad()
    def forward_inference(self, point_cloud: torch.Tensor, img: torch.Tensor, proj_indices: torch.Tensor):
        if point_cloud.dim() == 3 and point_cloud.shape[-1] == self.feature_num:
            pc = point_cloud.permute(0, 2, 1)
        else:
            pc = point_cloud
        orig_size = (img.size(2), img.size(3))

        p2 = self.img_fpn(img)
        f_I1 = self.continuous_bilinear_sample(p2, proj_indices, orig_size)
        f_P1 = self.pt_backbone(pc)
        F1 = self.concat_fuse1(f_P1, f_I1)

        f_img_deform, _, _ = self.deform_sample(p2, proj_indices, orig_size, F1)
        concat2 = torch.cat([F1, f_img_deform], dim=1)
        delta_F2 = self.refine2(concat2)
        alpha = self.res_alpha.to(F1.dtype)
        F2 = self.ln_f2(F1 + alpha * delta_F2)
        return self.head2(F2)


def build_arisa(
    num_classes: int = 19,
    feature_num: int = 3,
    dropout_rate: float = 0.1,
    img_size: int = 256,
    dc_mode: str = "learned",
    max_offset_px: float = 3.0,
    **kwargs,
) -> "ARISA":
    return ARISA(
        num_classes=num_classes,
        feature_num=feature_num,
        dropout_rate=dropout_rate,
        img_size=img_size,
        dc_mode=dc_mode,
        max_offset_px=max_offset_px,
        **kwargs,
    )


# ===================================================================== #
# 6. Loss Function: Joint Objective (CE + Lovasz + Offset L2 Regularizer)
# ===================================================================== #

def lovasz_grad(gt_sorted):
    """Computes gradient of the Lovasz extension w.r.t sorted errors."""
    p = len(gt_sorted)
    gts = gt_sorted.sum()
    intersection = gts - gt_sorted.float().cumsum(0)
    union = gts + (1.0 - gt_sorted).float().cumsum(0)
    jaccard = 1.0 - intersection / union
    if p > 1:
        jaccard[1:p] = jaccard[1:p] - jaccard[0:-1]
    return jaccard


def lovasz_softmax_flat(probas, labels, classes='present'):
    """Multi-class Lovasz-Softmax loss over flattened probabilities and labels."""
    if probas.numel() == 0 or labels.numel() == 0:
        return probas.sum() * 0.0
    C = probas.size(1)
    losses = []
    class_to_sum = list(range(C)) if classes in ['all', 'present'] else classes
    for c in class_to_sum:
        fg = (labels == c).float()
        if fg.sum() == 0:
            continue
        class_pred = probas[:, c]
        errors = (fg - class_pred).abs()
        errors_sorted, perm = torch.sort(errors, 0, descending=True)
        fg_sorted = fg[perm]
        grad = lovasz_grad(fg_sorted)
        losses.append(torch.dot(errors_sorted, grad))
    if len(losses) == 0:
        return probas.sum() * 0.0
    return sum(losses) / len(losses)


class ARISALoss(nn.Module):
    """Loss for ARISA: Stage 2 Primary Supervision & Offset Regularization.

    Total_Loss = CE(z2) + lovasz_weight * Lovasz(z2) + offset_reg

    Components:
      1. Primary Stage 2 Cross-Entropy.
      2. Lovasz-Softmax surrogate Jaccard loss on foreground classes (classes 1..C-1, weight = 0.5).
      3. L2 Sub-Pixel Offset Regularization penalty (offset_reg_weight = 0.01) on (delta_u^2 + delta_v^2).
    """
    def __init__(
        self,
        weight=None,
        ignore_index: int = -1,
        lovasz_weight: float = 0.5,
        offset_reg_weight: float = 0.01,
        **kwargs,
    ):
        super().__init__()
        self.ignore_index = ignore_index
        self.lovasz_weight = lovasz_weight
        self.offset_reg_weight = offset_reg_weight
        self.weight = weight

    def update_class_weights(self, weight: torch.Tensor):
        self.weight = weight

    def forward(self, preds_dict, targets):
        if isinstance(preds_dict, torch.Tensor):
            valid_mask = targets != self.ignore_index
            if not valid_mask.any():
                return 0.0 * preds_dict.sum(), {'total': 0.0, 'ce': 0.0, 'lov': 0.0, 'offset_reg': 0.0}
            preds_clamped = torch.clamp(preds_dict.float(), min=-15.0, max=15.0)
            loss = F.cross_entropy(preds_clamped, targets, weight=self.weight, ignore_index=self.ignore_index)
            return loss, {'total': loss.item(), 'ce': loss.item(), 'lov': 0.0, 'offset_reg': 0.0}

        valid_mask = targets != self.ignore_index
        z2_raw = preds_dict.get('pred2', preds_dict.get('pred'))

        if not valid_mask.any():
            dummy = 0.0 * z2_raw.sum()
            return dummy, {'total': 0.0, 'ce': 0.0, 'lov': 0.0, 'offset_reg': 0.0}

        # Clamp logits in float32 to prevent FP16 overflow and exp() explosion
        z2 = torch.clamp(z2_raw.float(), min=-15.0, max=15.0)

        # 1. Class-Weighted Cross-Entropy (computed in FP32)
        l2 = F.cross_entropy(z2, targets, weight=self.weight, ignore_index=self.ignore_index)

        # 2. Lovasz-Softmax Loss on Primary Head Foreground Classes (classes 1..C-1)
        lov_val = 0.0
        l_lov = torch.tensor(0.0, device=z2.device, dtype=torch.float32)
        if self.lovasz_weight > 0.0:
            z2_flat = z2.permute(0, 2, 1).reshape(-1, z2.size(1))
            targets_flat = targets.view(-1)
            v_mask_flat = valid_mask.view(-1)

            z2_valid = z2_flat[v_mask_flat]
            tgt_valid = targets_flat[v_mask_flat]

            if (tgt_valid > 0).any() and z2_valid.size(0) > 0:
                prob2 = F.softmax(z2_valid, dim=-1)
                fg_classes = [c for c in range(1, z2.size(1))]
                l_lov = lovasz_softmax_flat(prob2, tgt_valid, classes=fg_classes)
                l_lov = torch.nan_to_num(l_lov, nan=0.0, posinf=0.0, neginf=0.0)
                lov_val = l_lov.item()

        # 3. L2 Offset Regularization Penalty
        l_offset = torch.tensor(0.0, device=z2.device, dtype=torch.float32)
        offset_val = 0.0
        if 'offsets' in preds_dict and self.offset_reg_weight > 0.0:
            du, dv = preds_dict['offsets']
            l_offset = self.offset_reg_weight * (du.pow(2) + dv.pow(2)).mean()
            offset_val = l_offset.item()

        loss_total = (
            l2
            + self.lovasz_weight * l_lov
            + l_offset
        )
        loss_total = torch.nan_to_num(loss_total, nan=0.0, posinf=0.0, neginf=0.0)

        delta_norm_val = 0.0
        if 'delta_norm2' in preds_dict:
            dnorm = preds_dict['delta_norm2']
            if torch.is_tensor(dnorm):
                delta_norm_val = torch.nan_to_num(dnorm.mean(), nan=0.0).item()

        return loss_total, {
            'total': loss_total.item(),
            'ce': l2.item(),
            'lov': lov_val,
            'offset_reg': offset_val,
            'delta_norm2': delta_norm_val,
        }


# Loss function alias
ARISA_Loss = ARISALoss
