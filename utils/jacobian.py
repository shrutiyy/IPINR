# utils/jacobian.py

import torch

def jacobian_determinant(flow):
    """
    Compute det(I + ∇flow) via forward finite differences.
    flow: (B,3,D,H,W)
    returns: (B,D,H,W) Jacobian determinant
    """
    # unpack
    u, v, w = flow[:,0], flow[:,1], flow[:,2]   # each is (B,D,H,W)

    # finite‐difference: roll along spatial dims 1:D,2:H,3:W
    Df = lambda f, axis: torch.roll(f, shifts=-1, dims=axis) - f

    # build Jacobian entries
    Jxx = 1 + Df(u, 1);  Jxy =     Df(u, 2);  Jxz =     Df(u, 3)
    Jyx =     Df(v, 1);  Jyy = 1 + Df(v, 2);  Jyz =     Df(v, 3)
    Jzx =     Df(w, 1);  Jzy =     Df(w, 2);  Jzz = 1 + Df(w, 3)

    # det = a(ei−fh) − b(di−fg) + c(dh−eg)
    det = (
        Jxx * (Jyy * Jzz - Jyz * Jzy)
      - Jxy * (Jyx * Jzz - Jyz * Jzx)
      + Jxz * (Jyx * Jzy - Jyy * Jzx)
    )
    return det
