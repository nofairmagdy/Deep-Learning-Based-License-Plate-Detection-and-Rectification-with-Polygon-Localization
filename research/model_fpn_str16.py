# model_fpn.py
# WPOD-Net (stride 16 output) with C8 -> C16 fusion for better recall on small plates.
#
# Output tensors:
#   logits : (B, 2, H/16, W/16)
#   affines: (B, 6, H/16, W/16)
#
# Fusion idea (FPN-style, but output stays at /16):
#   - Build lateral features from C8 (/8) and C16 (/16)
#   - Downsample C8 lateral by 2 to match /16
#   - Fuse (sum) and smooth
#   - Predict on fused P16

import torch
import torch.nn as nn
import torch.nn.functional as F


class BasicConvBlock(nn.Module):
    """Conv(3x3)->BN->ReLU"""
    def __init__(self, in_channels: int, out_channels: int, k: int = 3, p: int = 1):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=k, padding=p, bias=False)
        self.bn = nn.BatchNorm2d(out_channels, momentum=0.99, eps=0.001)
        self.act = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.bn(self.conv(x)))


class ResBlock(nn.Module):
    """Small residual block: (Conv->BN->ReLU)->(Conv->BN) + skip -> ReLU"""
    def __init__(self, channels: int):
        super().__init__()
        self.conv1 = BasicConvBlock(channels, channels)
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(channels, momentum=0.99, eps=0.001)
        self.act = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.conv1(x)
        h = self.bn2(self.conv2(h))
        return self.act(x + h)


class WPODNet(nn.Module):
    """
    WPOD-Net backbone producing:
      - C8  at stride 8  (H/8,  W/8)
      - C16 at stride 16 (H/16, W/16)

    Then a lightweight FPN-style fusion:
      P16 = lat(C16) + downsample(lat(C8))
    Predictions are made at stride 16 on P16.
    """
    def __init__(self, fpn_channels: int = 128):
        super().__init__()

        # ---------------- Backbone ----------------
        # Stage S1: /2
        self.s1 = nn.Sequential(
            BasicConvBlock(3, 16),
            BasicConvBlock(16, 16),
        )
        self.pool1 = nn.MaxPool2d(2)  # /2

        # Stage S2: /4
        self.s2 = nn.Sequential(
            BasicConvBlock(16, 32),
            ResBlock(32),
        )
        self.pool2 = nn.MaxPool2d(2)  # /4

        # Stage S3: /8  -> C8 (64ch)
        self.s3 = nn.Sequential(
            BasicConvBlock(32, 64),
            ResBlock(64),
            ResBlock(64),
        )
        self.pool3 = nn.MaxPool2d(2)  # /8

        # Stage S4: /16 -> C16 (64ch)
        self.s4 = nn.Sequential(
            BasicConvBlock(64, 64),
            ResBlock(64),
            ResBlock(64),
        )
        self.pool4 = nn.MaxPool2d(2)  # /16

        # Stage S5: deeper processing at /16 -> 128ch
        self.s5 = nn.Sequential(
            BasicConvBlock(64, 128),
            ResBlock(128),
            ResBlock(128),
            ResBlock(128),
            ResBlock(128),
        )

        # ---------------- FPN-style fusion to P16 ----------------
        # C8:  64ch @ /8
        # C16: 128ch @ /16
        self.lat_c8 = nn.Conv2d(64, fpn_channels, kernel_size=1, bias=False)
        self.lat_c16 = nn.Conv2d(128, fpn_channels, kernel_size=1, bias=False)

        # Smooth after fusion
        self.p16_smooth = nn.Sequential(
            nn.Conv2d(fpn_channels, fpn_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(fpn_channels, momentum=0.99, eps=0.001),
            nn.ReLU(inplace=True),
        )

        # ---------------- Heads on P16 (stride 16) ----------------
        self.prob_layer = nn.Conv2d(fpn_channels, 2, kernel_size=3, padding=1)
        self.bbox_layer = nn.Conv2d(fpn_channels, 6, kernel_size=3, padding=1)

        # Dummy buffer for device property (matches your existing style)
        self.register_buffer("dummy", torch.Tensor(), persistent=False)

    @property
    def device(self) -> torch.device:
        return self.dummy.device

    def forward(self, image: torch.Tensor):
        # /1 -> /2
        x = self.s1(image)
        x = self.pool1(x)

        # /2 -> /4
        x = self.s2(x)
        x = self.pool2(x)

        # /4 -> /8
        x = self.s3(x)
        c8 = self.pool3(x)   # (B,64,H/8,W/8)

        # /8 -> /16
        x = self.s4(c8)
        c16 = self.pool4(x)  # (B,64,H/16,W/16)

        # deepen at /16
        c16 = self.s5(c16)   # (B,128,H/16,W/16)

        # --------- Fuse C8 -> C16 (downsample) ----------
        p16 = self.lat_c16(c16)          # (B,fpn,H/16,W/16)
        p8  = self.lat_c8(c8)            # (B,fpn,H/8, W/8)
        p8_down = F.max_pool2d(p8, kernel_size=2, stride=2)  # /8 -> /16

        p16 = self.p16_smooth(p16 + p8_down)

        logits = self.prob_layer(p16)    # (B,2,H/16,W/16)
        affines = self.bbox_layer(p16)   # (B,6,H/16,W/16)
        return logits, affines