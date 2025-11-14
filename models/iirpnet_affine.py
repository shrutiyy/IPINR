# models/iirpnet_affine.py

import torch
import torch.nn as nn
import torch.nn.functional as F

class ConvBlock(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv3d(in_ch, out_ch, 3, padding=1, bias=False),
            nn.InstanceNorm3d(out_ch),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv3d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.InstanceNorm3d(out_ch),
            nn.LeakyReLU(0.2, inplace=True)
        )

    def forward(self, x):
        return self.net(x)

class AffineRegressor(nn.Module):
    def __init__(self, in_channels, hidden):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv3d(in_channels, hidden, 3, padding=1),
            nn.LeakyReLU(0.2),
            nn.AdaptiveAvgPool3d(1)
        )
        self.fc = nn.Linear(hidden, 12)
        nn.init.zeros_(self.fc.weight)
        self.fc.bias.data.copy_(torch.tensor([1,0,0, 0,1,0, 0,0,1, 0,0,0], dtype=torch.float))

    def forward(self, mov, fix):
        x = torch.cat([mov, fix], dim=1)
        h = self.conv(x).flatten(1)
        theta = self.fc(h).view(-1,3,4)
        return theta

class IIRPNet(nn.Module):
    def __init__(self, in_channels=2, base_channels=64, max_disp=2.0):
        super().__init__()
        self.affine = AffineRegressor(in_channels, base_channels)
        self.enc1 = ConvBlock(in_channels, base_channels)
        self.enc2 = ConvBlock(base_channels, base_channels*2)
        self.enc3 = ConvBlock(base_channels*2, base_channels*4)
        self.pool = nn.MaxPool3d(2)

        self.up3  = nn.Upsample(scale_factor=2, mode='trilinear', align_corners=False)
        self.dec2 = ConvBlock(base_channels*4 + base_channels*2, base_channels*2)
        self.up2  = nn.Upsample(scale_factor=2, mode='trilinear', align_corners=False)
        self.dec1 = ConvBlock(base_channels*2 + base_channels, base_channels)

        self.flow = nn.Conv3d(base_channels, 3, 3, padding=1)
        self.max_disp = max_disp

    def forward(self, mov, fix):
        # affine step
        theta = self.affine(mov, fix)
        grid  = F.affine_grid(theta, mov.size(), align_corners=False)
        mov_aff = F.grid_sample(
            mov, grid,
            mode='bilinear',
            padding_mode='border',
            align_corners=False
        )

        # deformable UNet
        x1 = self.enc1(torch.cat([mov_aff, fix], dim=1))
        x2 = self.enc2(self.pool(x1))
        x3 = self.enc3(self.pool(x2))

        d2 = self.dec2(torch.cat([self.up3(x3), x2], dim=1))
        d1 = self.dec1(torch.cat([self.up2(d2), x1], dim=1))
        flow = self.flow(d1).tanh() * self.max_disp
        return theta, flow
