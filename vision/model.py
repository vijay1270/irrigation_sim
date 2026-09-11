"""Compact depthwise-separable CNN for edge crop-stress classification.

This implementation uses channel widths 16 -> 32 -> 128 -> 256 and has
40,771 trainable parameters for three classes. The architecture is deliberately
small, but it is *not* claimed to reproduce another paper's layer-by-layer
parameter table. All parameter counts below are computed from the code.
"""
import torch
import torch.nn as nn


class ReLU6(nn.Module):
    def forward(self, x):
        return torch.clamp(x, 0, 6)


class DepthwiseSeparableConv(nn.Module):
    def __init__(self, in_ch, out_ch, stride=1):
        super().__init__()
        self.depthwise = nn.Conv2d(in_ch, in_ch, 3, stride=stride, padding=1, groups=in_ch, bias=True)
        self.pointwise = nn.Conv2d(in_ch, out_ch, 1, bias=True)
        self.act = ReLU6()

    def forward(self, x):
        return self.act(self.pointwise(self.depthwise(x)))


class WaterStressCNN(nn.Module):
    def __init__(self, num_classes=3):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 16, 3, stride=2, padding=1, bias=True)
        self.act1 = ReLU6()
        self.dw1 = DepthwiseSeparableConv(16, 32, stride=2)
        self.dw2 = DepthwiseSeparableConv(32, 128, stride=2)
        self.dw3 = DepthwiseSeparableConv(128, 256, stride=2)
        self.gap = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(256, num_classes)

    def forward(self, x):
        x = self.act1(self.conv1(x))
        x = self.dw1(x)
        x = self.dw2(x)
        x = self.dw3(x)
        return self.fc(self.gap(x).flatten(1))

    def count_params(self):
        return sum(p.numel() for p in self.parameters())


if __name__ == "__main__":
    m = WaterStressCNN()
    print("Trainable parameters:", m.count_params())
    print("Output shape:", m(torch.randn(1, 3, 96, 96)).shape)
