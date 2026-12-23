"""PyTorch port of the archived 64x64 generator and patch discriminator."""
import torch
from torch import nn


class Generator(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.ModuleList()
        channels = 3
        for width in (64, 128, 256, 512, 512, 512):
            self.encoder.append(nn.Sequential(
                nn.Conv2d(channels, width, 3, stride=2, padding=1),
                nn.Identity() if channels == 3 else nn.BatchNorm2d(width),
                nn.LeakyReLU(.2),
            ))
            channels = width
        self.decoder = nn.ModuleList()
        for width, skip in zip((512, 256, 128, 64, 64, 3), (512, 512, 256, 128, 0, 0)):
            self.decoder.append(nn.Sequential(
                nn.ConvTranspose2d(channels, width, 3, stride=2, padding=1, output_padding=1),
                nn.Tanh() if width == 3 else nn.BatchNorm2d(width),
            ))
            channels = width + skip

    def forward(self, x):
        features = []
        for block in self.encoder:
            x = block(x)
            features.append(x)
        for i, block in enumerate(self.decoder):
            x = block(x)
            if i < 4:
                x = torch.cat((x, features[-2-i]), dim=1)
            if i < 5:
                x = torch.relu(x)
        return x


def discriminator():
    layers = []
    channels = 3
    for i, (width, stride) in enumerate(zip(
        (64, 128, 128, 256, 256, 512, 512, 512, 128),
        (1, 2, 1, 2, 1, 2, 1, 2, 2),
    )):
        if i < 6:
            layers.append(nn.Conv2d(channels, width, 3, stride=stride, padding=1))
        else:
            layers.append(nn.ConvTranspose2d(channels, width, 3, stride=stride,
                                             padding=1, output_padding=stride - 1))
        if 0 < i < 8:
            layers.append(nn.BatchNorm2d(width))
        layers.append(nn.LeakyReLU(.2))
        channels = width
    # A 1x1 projection matches Dense(1) on the channel-last feature map.
    # BCEWithLogitsLoss supplies the sigmoid.
    return nn.Sequential(*layers, nn.Conv2d(channels, 1, 1))
