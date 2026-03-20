import torch
import torch.nn as nn
import torch.nn.functional as F


class BasicConvBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, k: int = 3, p: int = 1):
        super().__init__()
        self.conv_layer = nn.Conv2d(in_channels, out_channels, kernel_size=k, padding=p, bias=False)
        self.bn_layer = nn.BatchNorm2d(out_channels, momentum=0.99, eps=0.001)
        self.act_layer = nn.ReLU(inplace=True)

    def forward(self, x):
        x = self.conv_layer(x)
        x = self.bn_layer(x)
        return self.act_layer(x)


class ResBlock(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.conv1 = BasicConvBlock(channels, channels)
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.bn2   = nn.BatchNorm2d(channels, momentum=0.99, eps=0.001)
        self.act   = nn.ReLU(inplace=True)

    def forward(self, x):
        h = self.conv1(x)
        h = self.conv2(h)
        h = self.bn2(h)
        return self.act(x + h)


class WPODNet(nn.Module):
    """
    WPOD-Net variant with:
      - final prediction stride = 8 (Hf = dim/8, Wf = dim/8)
      - lightweight FPN fusion (C16 upsampled + C8) to improve small-plate recall.

    Output:
      logits  : (B,2,Hf,Wf)
      affines : (B,6,Hf,Wf)
    """
    def __init__(self, fpn_channels: int = 128):
        super().__init__()

        # ----- Stage S1: /2 -----
        self.s1 = nn.Sequential(
            BasicConvBlock(3, 16),
            BasicConvBlock(16, 16),
        )
        self.pool1 = nn.MaxPool2d(2)  # /2

        # ----- Stage S2: /4 -----
        self.s2 = nn.Sequential(
            BasicConvBlock(16, 32),
            ResBlock(32),
        )
        self.pool2 = nn.MaxPool2d(2)  # /4

        # ----- Stage S3: /8 -----
        self.s3 = nn.Sequential(
            BasicConvBlock(32, 64),
            ResBlock(64),
            ResBlock(64),
        )
        self.pool3 = nn.MaxPool2d(2)  # /8  -> C8

        # ----- Stage S4: /16 -----
        # Keep a deeper branch for context, then fuse back to /8 via FPN.
        self.s4 = nn.Sequential(
            BasicConvBlock(64, 64),
            ResBlock(64),
            ResBlock(64),
        )
        self.pool4 = nn.MaxPool2d(2)  # /16 -> C16

        self.s5 = nn.Sequential(
            BasicConvBlock(64, 128),
            ResBlock(128),
            ResBlock(128),
            ResBlock(128),
            ResBlock(128),
        )

        # ----- FPN: lateral + upsample + fuse -----
        # C8: 64ch @ /8, C16: 128ch @ /16
        self.lat_c8  = nn.Conv2d(64,  fpn_channels, kernel_size=1, bias=False)
        self.lat_c16 = nn.Conv2d(128, fpn_channels, kernel_size=1, bias=False)
        self.fpn_smooth = nn.Sequential(
            nn.Conv2d(fpn_channels, fpn_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(fpn_channels, momentum=0.99, eps=0.001),
            nn.ReLU(inplace=True),
        )

        # Heads on P8 (stride 8)
        self.prob_layer = nn.Conv2d(fpn_channels, 2, kernel_size=3, padding=1)
        self.bbox_layer = nn.Conv2d(fpn_channels, 6, kernel_size=3, padding=1)

        # Registry a dummy tensor for retrieving the attached device
        self.register_buffer('dummy', torch.Tensor(), persistent=False)

    @property
    def device(self) -> torch.device:
        return self.dummy.device

    def forward(self, image: torch.Tensor):
        # Backbone
        x = self.s1(image)
        x = self.pool1(x)

        x = self.s2(x)
        x = self.pool2(x)

        x = self.s3(x)
        c8 = self.pool3(x)          # /8, 64ch

        x = self.s4(c8)
        c16 = self.pool4(x)         # /16, 64ch

        c16 = self.s5(c16)          # /16, 128ch

        # FPN fusion: P8 = lat(C8) + up(lat(C16))
        p8 = self.lat_c8(c8)
        p16 = self.lat_c16(c16)
        p16_up = F.interpolate(p16, size=p8.shape[-2:], mode="nearest")
        p8 = p8 + p16_up
        p8 = self.fpn_smooth(p8)

        logits  = self.prob_layer(p8)
        affines = self.bbox_layer(p8)
        return logits, affines
