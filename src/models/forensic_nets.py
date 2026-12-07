"""PyTorch visual forensic model zoo covering all three thesis benchmark tiers.

1. Baseline1_ELANoiseNet: ELA (3ch) + Noise Variance (1ch) with ResNet-18 or MobileNetV3.
2. Baseline2_RGBUNet: RGB-only U-Net segmentation baseline.
3. Proposed_DualStreamUNet: Dual-Stream encoder fusing RGB (3ch) and SRM/DCT/ELA (5ch)
   via multi-scale Cross-Stream Gated Attention Fusion.
"""

from __future__ import annotations

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torchvision import models as tv_models

    TORCH_AVAILABLE = True
except ImportError:  # pragma: no cover - guarded for lightweight local runs
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]
    F = None  # type: ignore[assignment]
    tv_models = None  # type: ignore[assignment]
    TORCH_AVAILABLE = False


def _require_torch() -> None:
    if not TORCH_AVAILABLE:
        raise ImportError(
            "PyTorch is not installed in this environment. Install requirements.txt "
            "(Python 3.11-3.13 or Google Colab) to train or run neural forensic models."
        )


if TORCH_AVAILABLE:

    class ConvBlock(nn.Module):
        def __init__(self, in_ch: int, out_ch: int) -> None:
            super().__init__()
            self.net = nn.Sequential(
                nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
                nn.BatchNorm2d(out_ch),
                nn.ReLU(inplace=True),
                nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
                nn.BatchNorm2d(out_ch),
                nn.ReLU(inplace=True),
            )

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.net(x)

    class CrossStreamGatedFusion(nn.Module):
        """Fuses RGB and SRM/DCT/ELA features using learned spatial + channel gating."""

        def __init__(self, channels: int) -> None:
            super().__init__()
            self.gate = nn.Sequential(
                nn.Conv2d(channels * 2, channels, kernel_size=1, bias=False),
                nn.BatchNorm2d(channels),
                nn.Sigmoid(),
            )
            self.proj = nn.Sequential(
                nn.Conv2d(channels * 2, channels, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm2d(channels),
                nn.ReLU(inplace=True),
            )

        def forward(self, f_rgb: torch.Tensor, f_for: torch.Tensor) -> torch.Tensor:
            cat = torch.cat([f_rgb, f_for], dim=1)
            alpha = self.gate(cat)
            weighted = alpha * f_for + (1.0 - alpha) * f_rgb
            return self.proj(torch.cat([weighted, f_for], dim=1))

    class Baseline1_ELANoiseNet(nn.Module):
        """Baseline 1: 4-channel (ELA + Noise Variance) ResNet-18 or MobileNetV3 + FPN decoder."""

        def __init__(self, backbone: str = "resnet18", pretrained: bool = False) -> None:
            super().__init__()
            self.backbone_name = backbone
            if backbone == "resnet18":
                weights = tv_models.ResNet18_Weights.DEFAULT if pretrained else None
                net = tv_models.resnet18(weights=weights)
                old_conv = net.conv1
                net.conv1 = nn.Conv2d(4, old_conv.out_channels, kernel_size=7, stride=2, padding=3, bias=False)
                self.stem = nn.Sequential(net.conv1, net.bn1, net.relu, net.maxpool)
                self.s1, self.s2, self.s3, self.s4 = net.layer1, net.layer2, net.layer3, net.layer4
                feat_ch = 512
                skip_ch = 128
            elif backbone == "mobilenet_v3_small":
                weights = tv_models.MobileNet_V3_Small_Weights.DEFAULT if pretrained else None
                net = tv_models.mobilenet_v3_small(weights=weights)
                first_conv = net.features[0][0]
                net.features[0][0] = nn.Conv2d(4, first_conv.out_channels, kernel_size=3, stride=2, padding=1, bias=False)
                self.features = net.features
                feat_ch = 576
                skip_ch = 40
            else:
                raise ValueError(f"Unsupported backbone '{backbone}'. Use 'resnet18' or 'mobilenet_v3_small'.")

            self.up1 = ConvBlock(feat_ch + skip_ch, 128)
            self.up2 = ConvBlock(128, 64)
            self.mask_head = nn.Conv2d(64, 1, kernel_size=1)
            self.cls_head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(feat_ch, 1))

        def forward(self, ela_noise: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            h, w = ela_noise.shape[-2:]
            if self.backbone_name == "resnet18":
                x = self.stem(ela_noise)
                f1 = self.s1(x)
                f2 = self.s2(f1)
                f3 = self.s3(f2)
                f4 = self.s4(f3)
                deep, skip = f4, f2
            else:
                x = ela_noise
                skip = None
                for idx, layer in enumerate(self.features):
                    x = layer(x)
                    if idx == 4:
                        skip = x
                deep = x

            x_up = F.interpolate(deep, size=skip.shape[-2:], mode="bilinear", align_corners=False)
            dec = self.up1(torch.cat([x_up, skip], dim=1))
            dec = F.interpolate(dec, scale_factor=2.0, mode="bilinear", align_corners=False)
            dec = self.up2(dec)
            pixel_logits = F.interpolate(self.mask_head(dec), size=(h, w), mode="bilinear", align_corners=False)
            image_logit = self.cls_head(deep)
            return pixel_logits, image_logit

    class Baseline2_RGBUNet(nn.Module):
        """Baseline 2: Standard RGB-only 4-stage U-Net."""

        def __init__(self, in_ch: int = 3, base_ch: int = 32) -> None:
            super().__init__()
            self.enc1 = ConvBlock(in_ch, base_ch)
            self.enc2 = ConvBlock(base_ch, base_ch * 2)
            self.enc3 = ConvBlock(base_ch * 2, base_ch * 4)
            self.enc4 = ConvBlock(base_ch * 4, base_ch * 8)
            self.pool = nn.MaxPool2d(2)

            self.dec3 = ConvBlock(base_ch * 8 + base_ch * 4, base_ch * 4)
            self.dec2 = ConvBlock(base_ch * 4 + base_ch * 2, base_ch * 2)
            self.dec1 = ConvBlock(base_ch * 2 + base_ch, base_ch)
            self.mask_head = nn.Conv2d(base_ch, 1, kernel_size=1)
            self.cls_head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(base_ch * 8, 1))

        def forward(self, rgb: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            e1 = self.enc1(rgb)
            e2 = self.enc2(self.pool(e1))
            e3 = self.enc3(self.pool(e2))
            b = self.enc4(self.pool(e3))

            d3 = self.dec3(torch.cat([F.interpolate(b, size=e3.shape[-2:], mode="bilinear", align_corners=False), e3], dim=1))
            d2 = self.dec2(torch.cat([F.interpolate(d3, size=e2.shape[-2:], mode="bilinear", align_corners=False), e2], dim=1))
            d1 = self.dec1(torch.cat([F.interpolate(d2, size=e1.shape[-2:], mode="bilinear", align_corners=False), e1], dim=1))
            return self.mask_head(d1), self.cls_head(b)

    class Proposed_DualStreamUNet(nn.Module):
        """Proposed Model: Dual-Stream U-Net fusing RGB (3ch) + Forensic SRM/DCT/ELA (5ch)."""

        def __init__(self, rgb_ch: int = 3, forensic_ch: int = 5, base_ch: int = 32) -> None:
            super().__init__()
            self.pool = nn.MaxPool2d(2)

            # Stream A: RGB semantic encoder
            self.rgb1 = ConvBlock(rgb_ch, base_ch)
            self.rgb2 = ConvBlock(base_ch, base_ch * 2)
            self.rgb3 = ConvBlock(base_ch * 2, base_ch * 4)
            self.rgb4 = ConvBlock(base_ch * 4, base_ch * 8)

            # Stream B: Forensic noise/frequency encoder (SRM + DCT + ELA)
            self.for1 = ConvBlock(forensic_ch, base_ch)
            self.for2 = ConvBlock(base_ch, base_ch * 2)
            self.for3 = ConvBlock(base_ch * 2, base_ch * 4)
            self.for4 = ConvBlock(base_ch * 4, base_ch * 8)

            # Multi-scale cross-stream gated attention fusion
            self.fuse1 = CrossStreamGatedFusion(base_ch)
            self.fuse2 = CrossStreamGatedFusion(base_ch * 2)
            self.fuse3 = CrossStreamGatedFusion(base_ch * 4)
            self.fuse4 = CrossStreamGatedFusion(base_ch * 8)

            # Shared forensic segmentation decoder
            self.dec3 = ConvBlock(base_ch * 8 + base_ch * 4, base_ch * 4)
            self.dec2 = ConvBlock(base_ch * 4 + base_ch * 2, base_ch * 2)
            self.dec1 = ConvBlock(base_ch * 2 + base_ch, base_ch)
            self.mask_head = nn.Conv2d(base_ch, 1, kernel_size=1)
            self.cls_head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(base_ch * 8, 1))

        def forward(self, rgb: torch.Tensor, forensic: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            r1, f1 = self.rgb1(rgb), self.for1(forensic)
            s1 = self.fuse1(r1, f1)

            r2, f2 = self.rgb2(self.pool(r1)), self.for2(self.pool(f1))
            s2 = self.fuse2(r2, f2)

            r3, f3 = self.rgb3(self.pool(r2)), self.for3(self.pool(f2))
            s3 = self.fuse3(r3, f3)

            r4, f4 = self.rgb4(self.pool(r3)), self.for4(self.pool(f3))
            b = self.fuse4(r4, f4)

            d3 = self.dec3(torch.cat([F.interpolate(b, size=s3.shape[-2:], mode="bilinear", align_corners=False), s3], dim=1))
            d2 = self.dec2(torch.cat([F.interpolate(d3, size=s2.shape[-2:], mode="bilinear", align_corners=False), s2], dim=1))
            d1 = self.dec1(torch.cat([F.interpolate(d2, size=s1.shape[-2:], mode="bilinear", align_corners=False), s1], dim=1))
            return self.mask_head(d1), self.cls_head(b)


def build_model(arch: str = "proposed_dual_stream", **kwargs):
    """Instantiate one of the thesis visual forensic models."""
    _require_torch()
    key = arch.strip().lower()
    if key == "baseline1_resnet18":
        return Baseline1_ELANoiseNet(backbone="resnet18", **kwargs)
    if key == "baseline1_mobilenet":
        return Baseline1_ELANoiseNet(backbone="mobilenet_v3_small", **kwargs)
    if key == "baseline2_unet":
        return Baseline2_RGBUNet(**kwargs)
    if key == "proposed_dual_stream":
        return Proposed_DualStreamUNet(**kwargs)
    raise ValueError(
        f"Unknown architecture '{arch}'. Choose from: "
        "baseline1_resnet18, baseline1_mobilenet, baseline2_unet, proposed_dual_stream"
    )
