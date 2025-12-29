"""
U-Net (PyTorch) for DLCV 2025 HW1 Problem 2 (Baseline Version)
- Input: 3x512x512 RGB image
- Output: 7-class semantic segmentation logits (N x 7 x H x W)

Features
- Configurable base channels (default 64)
- Optional BatchNorm/Dropout
- Two upsampling choices: transposed conv (default) or bilinear
- Weight initialization (Kaiming for convs, constant for norms)

This is the BASELINE version: all skip connections are used (no ablation).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class DoubleConv(nn.Module):
    """(Conv => BN? => ReLU) x 2"""
    def __init__(self, in_c: int, out_c: int, use_bn: bool = True, dropout_p: float = 0.0):
        super().__init__()
        layers = []
        layers += [nn.Conv2d(in_c, out_c, kernel_size=3, padding=1, bias=not use_bn)]
        if use_bn:
            layers += [nn.BatchNorm2d(out_c)]
        layers += [nn.ReLU(inplace=True)]
        if dropout_p > 0:
            layers += [nn.Dropout2d(p=dropout_p)]
        layers += [nn.Conv2d(out_c, out_c, kernel_size=3, padding=1, bias=not use_bn)]
        if use_bn:
            layers += [nn.BatchNorm2d(out_c)]
        layers += [nn.ReLU(inplace=True)]
        self.block = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class Down(nn.Module):
    """Downscaling with maxpool then double conv"""
    def __init__(self, in_c: int, out_c: int, use_bn: bool = True, dropout_p: float = 0.0):
        super().__init__()
        self.pool = nn.MaxPool2d(2)
        self.conv = DoubleConv(in_c, out_c, use_bn=use_bn, dropout_p=dropout_p)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.pool(x)
        x = self.conv(x)
        return x


class Up(nn.Module):
    """Upscaling then double conv.

    If bilinear=True, use bilinear upsampling followed by 1x1 conv to reduce channels.
    Else, use transposed conv for learned upsampling.
    """
    def __init__(self, in_c: int, out_c: int, bilinear: bool, use_bn: bool = True, dropout_p: float = 0.0):
        super().__init__()
        if bilinear:
            self.up = nn.Sequential(
                nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False),
                nn.Conv2d(in_c // 2, in_c // 2, kernel_size=1),
            )
        else:
            self.up = nn.ConvTranspose2d(in_c, in_c // 2, kernel_size=2, stride=2)
        self.conv = DoubleConv(in_c, out_c, use_bn=use_bn, dropout_p=dropout_p)

    def forward(self, x1: torch.Tensor, x2: torch.Tensor) -> torch.Tensor:
        """x1: from previous layer, x2: encoder skip"""
        x1 = self.up(x1)
        # input is CHW
        diffY = x2.size()[2] - x1.size()[2]
        diffX = x2.size()[3] - x1.size()[3]
        # pad x1 to match x2 (handles odd dims)
        x1 = F.pad(x1, [diffX // 2, diffX - diffX // 2,
                        diffY // 2, diffY - diffY // 2])
        x = torch.cat([x2, x1], dim=1)
        return self.conv(x)


class OutConv(nn.Module):
    def __init__(self, in_c: int, num_classes: int):
        super().__init__()
        self.conv = nn.Conv2d(in_c, num_classes, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x)


class UNet(nn.Module):
    def __init__(
        self,
        in_channels: int = 3,
        num_classes: int = 7,
        base_c: int = 64,
        bilinear: bool = False,
        use_bn: bool = True,
        dropout_p: float = 0.0,
    ):
        super().__init__()
        factor = 2 if bilinear else 1

        self.inc = DoubleConv(in_channels, base_c, use_bn=use_bn, dropout_p=dropout_p)
        self.down1 = Down(base_c, base_c * 2, use_bn=use_bn, dropout_p=dropout_p)
        self.down2 = Down(base_c * 2, base_c * 4, use_bn=use_bn, dropout_p=dropout_p)
        self.down3 = Down(base_c * 4, base_c * 8, use_bn=use_bn, dropout_p=dropout_p)
        self.down4 = Down(base_c * 8, base_c * 16 // factor, use_bn=use_bn, dropout_p=dropout_p)

        self.up1 = Up(base_c * 16, base_c * 8 // factor, bilinear, use_bn=use_bn, dropout_p=dropout_p)
        self.up2 = Up(base_c * 8, base_c * 4 // factor, bilinear, use_bn=use_bn, dropout_p=dropout_p)
        self.up3 = Up(base_c * 4, base_c * 2 // factor, bilinear, use_bn=use_bn, dropout_p=dropout_p)
        self.up4 = Up(base_c * 2, base_c, bilinear, use_bn=use_bn, dropout_p=dropout_p)
        self.outc = OutConv(base_c, num_classes)

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, (nn.BatchNorm2d, nn.GroupNorm)):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.ConvTranspose2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Encoder
        x1 = self.inc(x)      # B, C
        x2 = self.down1(x1)   # B, 2C
        x3 = self.down2(x2)   # B, 4C
        x4 = self.down3(x3)   # B, 8C
        x5 = self.down4(x4)   # B, 16C

        # Decoder (no ablation, all skips used)
        x = self.up1(x5, x4)
        x = self.up2(x, x3)
        x = self.up3(x, x2)
        x = self.up4(x, x1)

        logits = self.outc(x)
        return logits


if __name__ == "__main__":
    # quick shape sanity check
    model = UNet(in_channels=3, num_classes=7, base_c=64,
                 bilinear=False, use_bn=True, dropout_p=0.1)
    x = torch.randn(1, 3, 512, 512)
    y = model(x)
    print("Output:", y.shape)  # expect: (1, 7, 512, 512)
