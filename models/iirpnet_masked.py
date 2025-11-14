# models/iirpnet_masked.py

import torch
import torch.nn as nn

class IIRPNetMasked(nn.Module):
    def __init__(self, in_channels=3, base_ch=32, max_disp=1.0):
        super().__init__()
        self.max_disp = max_disp

        self.enc1 = nn.Sequential(
            nn.Conv3d(in_channels, base_ch, 3, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv3d(base_ch, base_ch, 3, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
        )
        self.enc2 = nn.Sequential(
            nn.Conv3d(base_ch, base_ch*2, 3, stride=2, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv3d(base_ch*2, base_ch*2, 3, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
        )
        self.enc3 = nn.Sequential(
            nn.Conv3d(base_ch*2, base_ch*4, 3, stride=2, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv3d(base_ch*4, base_ch*4, 3, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
        )
        self.dec3 = nn.Sequential(
            nn.ConvTranspose3d(base_ch*4, base_ch*2, 3, stride=2, padding=1, output_padding=1),
            nn.LeakyReLU(0.2, inplace=True),
        )
        self.dec2 = nn.Sequential(
            nn.ConvTranspose3d(base_ch*4, base_ch, 3, stride=2, padding=1, output_padding=1),
            nn.LeakyReLU(0.2, inplace=True),
        )
        self.flow = nn.Conv3d(base_ch*2, 3, 3, padding=1)

    def forward(self, mov, fix, mask, init_flow=None):
        x = torch.cat([mov, fix, mask], dim=1)
        e1 = self.enc1(x)
        e2 = self.enc2(e1)
        e3 = self.enc3(e2)

        d3 = self.dec3(e3)
        d3 = torch.cat([d3, e2], dim=1)
        d2 = self.dec2(d3)
        d2 = torch.cat([d2, e1], dim=1)

        return self.flow(d2).clamp(-self.max_disp, self.max_disp)
