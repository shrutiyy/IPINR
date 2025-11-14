# losses/sim_loss.py

import torch
import torch.nn as nn

class NCCLoss(nn.Module):
    def forward(self, flow: torch.Tensor, fix: torch.Tensor) -> torch.Tensor:
        # dummy NCC: negative correlation
        return -torch.mean(flow * fix)
