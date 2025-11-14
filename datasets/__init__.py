# just re-export the dataset class; no config logic here
from .tumor_dataset import TumorRegistrationDataset

__all__ = ["TumorRegistrationDataset"]
