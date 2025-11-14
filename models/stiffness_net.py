import torch.nn as nn

class StiffnessNet(nn.Module):
    def __init__(self, in_channels=1, hidden=16):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv3d(in_channels, hidden, 3, padding=1),
            nn.LeakyReLU(0.1),
            nn.Conv3d(hidden, hidden, 3, padding=1),
            nn.LeakyReLU(0.1),
            nn.Conv3d(hidden, 1, 3, padding=1),
            nn.Softplus()
        )
    def forward(self, x):
        return self.net(x)
