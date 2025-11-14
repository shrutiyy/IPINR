# models/pinn_deformer.py

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.autograd as autograd

class PINNDeformer(nn.Module):
    def __init__(self, hidden=64, layers=4):
        super().__init__()
        dims = [3] + [hidden]*layers + [3]
        modules = []
        for i in range(len(dims)-2):
            modules += [nn.Linear(dims[i], dims[i+1]), nn.Tanh()]
        modules += [nn.Linear(dims[-2], dims[-1])]
        self.mlp = nn.Sequential(*modules)

    def forward(self, coords):
        """
        coords: (B, N, 3)
        returns: (B, N, 3) displacement at each coord
        """
        B, N, _ = coords.shape
        flat = coords.view(B * N, 3)
        disp = self.mlp(flat)            # (B*N, 3)
        return disp.view(B, N, 3)

    def pde_loss(self, coords, E_field):
        """
        coords:  (B, N, 3) in normalized [-1,1]
        E_field: (B, 1, D, H, W) scalar stiffness map
        """
        B, N, _ = coords.shape

        # 1) Sample E_field at N points
        #    Create grid for grid_sample: (B,1,1,N,3)
        grid = coords.view(B, 1, 1, N, 3)
        E_samp = F.grid_sample(
            E_field, grid, mode='bilinear', align_corners=True
        )  # (B,1,1,N)
        E_samp = E_samp.view(B, N)       # (B, N)

        # 2) Evaluate PINN displacement u at coords
        coords_req = coords.clone().detach().requires_grad_(True)
        u = self.forward(coords_req)      # (B, N, 3)

        # 3) Compute gradients ∂u_k/∂x_k
        grads = autograd.grad(
            outputs=u,
            inputs=coords_req,
            grad_outputs=torch.ones_like(u),
            create_graph=True,
            retain_graph=True
        )[0]  # (B, N, 3)

        # 4) Weighted divergence: sum_k E_samp * ∂u_k/∂x_k
        div = (grads * E_samp.unsqueeze(-1)).sum(dim=-1)  # (B, N)

        # 5) PDE residual loss
        return (div**2).mean()

    def decode_grid(self, shape):
        """
        Decode the MLP over a full D×H×W grid to get a dense flow.
        shape: the shape of the images, e.g. (B,1,D,H,W)
        returns: flow (B,3,D,H,W)
        """
        B, _, D, H, W = shape
        device = next(self.parameters()).device

        # Create normalized coordinate grid
        zz = torch.linspace(-1,1,D,device=device)
        yy = torch.linspace(-1,1,H,device=device)
        xx = torch.linspace(-1,1,W,device=device)
        zz,yy,xx = torch.meshgrid(zz,yy,xx, indexing='ij')
        coords = torch.stack([xx,yy,zz], dim=-1)         # (D,H,W,3)
        coords = coords.view(1, D*H*W, 3).repeat(B,1,1)  # (B,N,3)

        # Forward through MLP
        disp = self.forward(coords)                      # (B,N,3)

        # Reshape to flow
        flow = disp.view(B, D, H, W, 3).permute(0,4,1,2,3) # (B,3,D,H,W)
        return flow
