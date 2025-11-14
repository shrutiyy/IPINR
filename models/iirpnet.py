# models/iirpnet.py

import torch
import torch.nn as nn
import torch.nn.functional as F

class IIRPNet(nn.Module):
    def __init__(self, in_channels=2, base_ch=16, max_disp=1.0):
        """
        in_channels: # of channels in mov+fix (for Stage1 CT+MR = 2)
        base_ch:     feature width used during Stage1 training
        max_disp:    maximum allowed per‐voxel displacement
        """
        super().__init__()
        self.max_disp = max_disp

        # encoder
        self.enc1 = nn.Sequential(
            nn.Conv3d(in_channels, base_ch, 3, padding=1),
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

        # decoder
        self.dec3 = nn.Sequential(
            nn.ConvTranspose3d(base_ch*4, base_ch*2, 3, stride=2, padding=1, output_padding=1),
            nn.LeakyReLU(0.2, inplace=True),
        )
        self.dec2 = nn.Sequential(
            nn.ConvTranspose3d(base_ch*4, base_ch,   3, stride=2, padding=1, output_padding=1),
            nn.LeakyReLU(0.2, inplace=True),
        )

        # final flow head
        self.flow = nn.Conv3d(base_ch*2, 3, 3, padding=1)

    def forward(self, mov, fix, init_flow=None):
        """
        mov, fix: (B,1,D,H,W)
        init_flow: ignored here
        returns: flow (B,3,D,H,W)
        """
        x  = torch.cat([mov, fix], dim=1)  # (B,2,D,H,W)
        e1 = self.enc1(x)
        e2 = self.enc2(e1)
        e3 = self.enc3(e2)

        d3 = self.dec3(e3)
        d3 = torch.cat([d3, e2], dim=1)
        d2 = self.dec2(d3)
        d2 = torch.cat([d2, e1], dim=1)

        flow = self.flow(d2).clamp(-self.max_disp, self.max_disp)
        return flow
