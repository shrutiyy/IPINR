from .iirpnet import IIRPNet

def get_model(stage):
    if stage == 1:
        return IIRPNet(use_iterstop=True)
    else:
        raise ValueError("Only stage=1 supported here")
