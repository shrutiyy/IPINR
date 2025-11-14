# utils/warp.py

# utils/warp.py

import torch
import torch.nn.functional as F

def warp3d(img, flow, mode="bilinear"):
    """
    Warp a 5D image (B,C,D,H,W) with a 5D flow field (B,3,D,H,W).
    Accepts 'mode' so you can do nearest‐neighbor for masks.

    Args:
      img:  (B,C,D,H,W) tensor
      flow: (B,3,D,H,W) tensor of displacements
      mode: one of 'bilinear' or 'nearest'

    Returns:
      warped_img: (B,C,D,H,W)
    """
    B, C, D, H, W = img.shape
    device = img.device

    # build base sampling grid in normalized [-1,1]
    dz = torch.linspace(-1, 1, D, device=device)
    dy = torch.linspace(-1, 1, H, device=device)
    dx = torch.linspace(-1, 1, W, device=device)
    zz, yy, xx = torch.meshgrid(dz, dy, dx, indexing='ij')
    base_grid = torch.stack((xx, yy, zz), dim=-1)  # (D,H,W,3)
    base_grid = base_grid.unsqueeze(0).repeat(B,1,1,1,1)  # (B,D,H,W,3)

    # normalize flow to [-1,1]
    # flow is (B,3,D,H,W) → permute to (B,D,H,W,3)
    flow_norm = flow.permute(0,2,3,4,1).clone()
    flow_norm[..., 0] /= (W-1)/2
    flow_norm[..., 1] /= (H-1)/2
    flow_norm[..., 2] /= (D-1)/2

    grid = base_grid + flow_norm  # (B,D,H,W,3)

    # grid_sample supports both 'bilinear' and 'nearest'
    return F.grid_sample(
        img, grid,
        mode=mode,
        padding_mode='border',
        align_corners=True
    )




def compute_raw_jacobian(flow):
    """
    Finite-difference Jacobian determinant of a 3D flow.

    Args:
      flow: (B,3,D,H,W) tensor of displacements

    Returns:
      det: (B,D,H,W) tensor of Jacobian determinants
    """
    B, _, D, H, W = flow.shape
    device = flow.device

    # coordinate grid
    z = torch.arange(D, device=device)
    y = torch.arange(H, device=device)
    x = torch.arange(W, device=device)
    zz, yy, xx = torch.meshgrid(z, y, x, indexing='ij')
    base = torch.stack((xx, yy, zz), dim=0).unsqueeze(0).float()

    mapping = base + flow
    m = F.pad(mapping, (1,1,1,1,1,1), mode='replicate')

    dz = (m[:,:,2:  ,1:-1,1:-1] - m[:,:,0:-2,1:-1,1:-1]) / 2
    dy = (m[:,:,1:-1,2:  ,1:-1] - m[:,:,1:-1,0:-2,1:-1]) / 2
    dx = (m[:,:,1:-1,1:-1,2:  ] - m[:,:,1:-1,1:-1,0:-2]) / 2

    dx_x, dx_y, dx_z = dx[:,0], dx[:,1], dx[:,2]
    dy_x, dy_y, dy_z = dy[:,0], dy[:,1], dy[:,2]
    dz_x, dz_y, dz_z = dz[:,0], dz[:,1], dz[:,2]

    det = (
        dx_x * (dy_y * dz_z - dy_z * dz_y)
      - dy_x * (dx_y * dz_z - dx_z * dz_y)
      + dz_x * (dx_y * dy_z - dx_z * dy_y)
    )
    return det
