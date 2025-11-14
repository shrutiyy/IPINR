import torch
import torch.nn as nn

from .iirpnet import IIRPNet
# ← import warp3d from utils, not models.utils
from utils.warp_jacobian import warp3d

class VPNet(nn.Module):
    """
    Stage‑2 wrapper: reuses IIRPNet and applies STM‑guided losses externally.
    """

    def __init__(self, **kwargs):
        super().__init__()
        self.net = IIRPNet(**kwargs)

    def forward(self, mov, fix, init_flow=None):
        """
        mov:       (B,1,D,H,W) moving image
        fix:       (B,1,D,H,W) fixed image
        init_flow: (B,3,D,H,W) optional initial flow (e.g. from PINN)
        """
        # The IIRPNet handles iterations and returns final flow
        flow = self.net(mov, fix, init_flow)
        # warping and STM/VP integration occur outside in the training loop
        return flow
