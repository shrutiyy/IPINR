Iterative Physics-Informed Neural Registration (IPINR)

A two-stage CT→MR tumor-preserving deformable registration framework combining deep learning with nonlinear biomechanics.

Overview

IPINR performs deformable CT→MR registration in two stages:

Stage 1 – Coarse Alignment (IIRP-Net)

Inputs: CT + MR

Loss: NCC + gradient smoothness

Outputs:

Initial deformation ϕ₁

Soft Tumor Map STM from Jacobian deviations
→ automatically highlights mass-effect regions

Stage 2 – Physics-Aware Refinement

Inputs: CT, MR, STM

Adds:

Dice loss for tumor alignment

STM-weighted volume preservation

Nonlinear Neo-Hookean elasticity

Sparse multi-scale PINN residuals enforcing Navier–Cauchy PDE

Learnable Jacobian log-barrier to prevent folding

Physics curriculum scheduler (gradually increases physics strength)

Outcome: Smooth, diffeomorphic, tumor-preserving CT→MR deformations.

Repository Structure
IPINR/
├── config.yaml
├── dataset_index.csv
├── custom_mapping.csv
├── brats2020_matched.csv
│
├── datasets/
│   ├── stage1_dataset.py
│   ├── stage2_dataset.py
│   ├── tumor_dataset.py
│   ├── tumor_dataset_masked.py
│   ├── transforms.py
│   └── __init__.py
│
├── models/
│   ├── iirpnet.py
│   ├── iirpnet_masked.py
│   ├── stiffness_net.py
│   ├── volume_preserving.py
│   ├── pinn_deformer.py
│   ├── registration_net.py
│   ├── utils.py
│   └── __init__.py
│
├── losses/
│   ├── ncc_loss.py
│   ├── smooth_loss.py
│   ├── dice_loss.py
│   ├── vp_loss.py
│   ├── neo_hookean_loss.py
│   ├── pinn_loss.py
│   ├── pde_loss.py
│   ├── sparse_sampling.py
│   └── loss_function.py
│
├── training/
│   ├── stage1_train.py
│   ├── stage2_train.py
│   ├── debug_inspect_stage2.py
│   └── __init__.py
│
├── evaluation/
│   ├── evaluate.py
│   ├── metrics.py
│   ├── evaluation_results.csv
│   └── __init__.py
│
├── preprocess/
│   ├── preprocess_main.py
│   └── __init__.py
│
├── scripts/
│   ├── prepare_brats_matched.py
│   ├── prepare_matched_from_csv.py
│   ├── prepare_brain_matched.py
│   ├── generate_custom_mapping.py
│   └── make_dummy_brain_dataset.py
│
└── utils/
    ├── warp.py
    ├── jacobian.py
    ├── build_stm.py
    ├── sample_uniform_coords.py
    ├── preprocess_utils.py
    └── utils.py

Installation
conda create -n ipinr python=3.10 -y
conda activate ipinr

pip install torch torchvision torchaudio
pip install numpy scipy matplotlib nibabel tqdm pyyaml

Dataset Preparation
1. Prepare BraTS MRI
python scripts/prepare_brats_matched.py

2. Prepare CT–MR pairs
python scripts/generate_custom_mapping.py
python scripts/prepare_matched_from_csv.py

3. Index file

dataset_index.csv is generated automatically.

Training
Stage 1
PYTHONPATH=. python training/stage1_train.py

Stage 2
PYTHONPATH=. python training/stage2_train.py


Checkpoints appear in:

checkpoints/stage1_*.pth
checkpoints/stage2_*.pth

Evaluation
PYTHONPATH=. python evaluation/evaluate.py


Outputs:
evaluation/evaluation_results.csv

Visualization (Results Only)

Users will find qualitative CT→MR overlays in:

visuals/
   sample_001.png
   sample_002.png
   ...
Each visualization contains four panels (left → right):

Fixed CT (orange / grayscale)
The CT volume is the fixed reference anatomy.
All MR images are registered into this CT coordinate space.

Moving MR (grayscale)
The original MR volume before registration.
Shows soft-tissue contrast and tumor displacement relative to CT.

Warped MR (after Stage-2 IPINR refinement)
The MR volume after deformation to align with CT anatomy.
Demonstrates how the model corrects tumor shift, mass-effect differences, and modality contrast mismatch.

Overlay: CT (orange) + Warped MR (gray)

Orange = fixed CT

Gray = warped MR

Interpretation of the overlay:

Smooth orange-gray blending → good CT-fixed / MR-aligned registration

Remaining gray/ orange edges → modality contrast differences (not misalignment)

Tumor boundaries remain stable → tumor-preserving deformation

Each image shows:

CT (warped) in orange

MR (fixed) in gray

Smooth, diffeomorphic, tumor-preserving alignment

Key Features

CT→MR tumor-preserving registration

Weak supervision (masks + physics)

Soft Tumor Map (STM) from Stage 1 Jacobian

Neo-Hookean elasticity

Sparse multi-scale PINN PDE enforcement

Jacobian log-barrier to prevent folding

Physics curriculum scheduler

Diffeomorphic, clinically meaningful deformations

Results Summary
Model	                    Dice ↑	HD95 ↓	STSR≈1	%J<0 ↓
IIRP-Net (1st stage)        0.87    4.35    1.18    0.20
VoxelMorph      	        0.79	4.80	1.77	0.31
TransMorph	                0.82	5.45	1.50	0.26
LapIRN	                    0.84	4.91	1.35	0.26
IPINR (Ours)	            0.98	2.75	0.99	0.02