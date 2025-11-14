import os
import torch

def save_checkpoint(model, optimizer, epoch, path):
    """
    Save model checkpoint.

    Args:
        model: torch.nn.Module
        optimizer: torch.optim.Optimizer
        epoch: int
        path: str - path to save checkpoint
    """
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save({
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'epoch': epoch
    }, path)
    print(f"✅ Saved checkpoint to {path}")
