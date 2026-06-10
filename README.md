# MMR-DDPM

Multiphase material reconstruction denoising diffusion probabilistic model (MMR-DDPM) is a PyTorch implementation for reconstructing and generating three-dimensional grayscale microstructures of multiphase materials using a DDPM. The model was developed for 3D cement paste microstructure reconstruction from X-ray micro-computed tomography (micro-CT) data, but the framework can be adapted to other multiphase material systems.

The main idea of MMR-DDPM is to represent a 3D grayscale volume as a pseudo-3D tensor. A (128 \times 128 \times 128) CT volume is treated as a 2D tensor with 128 channels, where the channel dimension corresponds to the depth direction of the volume. This representation allows the model to process volumetric information using a memory-efficient 2D U-Net architecture.

## Features

* Pseudo-3D representation of 3D grayscale microstructures
* DDPM-based generation of 3D multiphase material microstructures
* U-Net backbone with ResNet blocks, RMSNorm, SiLU activation, and attention modules
* Support for v-parameterization
* Cosine noise schedule
* DDIM sampling for efficient generation
* Exponential moving average (EMA) for stable sampling
* Automatic mixed precision (AMP) for reduced memory usage
* Post-processing workflow for phase ratio mapping and four-phase microstructure generation

## Model Overview

The model uses a pseudo-3D U-Net-based DDPM. Instead of applying 3D convolution directly to a volumetric CT image, each 3D volume is rearranged as a 2D tensor:

[
128 \times 128 \times 128 \rightarrow C \times H \times W,
\quad C=128,; H=W=128
]

where the 128 channels correspond to the 128 slices along the depth direction.

During training, Gaussian noise is gradually added to the normalized grayscale microstructure. The U-Net is trained to predict the diffusion target at each timestep. In the v-parameterized formulation, the model predicts the velocity target rather than directly predicting the noise or the clean image.

During generation, the model starts from pure Gaussian noise and iteratively denoises it using DDIM sampling. The generated output is a continuous grayscale pseudo-3D tensor, which is then reinterpreted as a (128 \times 128 \times 128) grayscale volume.

## Workflow

The overall workflow consists of the following steps:

1. Prepare 3D grayscale micro-CT volumes.
2. Normalize the voxel intensity values.
3. Convert each 3D volume into a pseudo-3D tensor.
4. Train the DDPM using the pseudo-3D representation.
5. Generate new grayscale microstructures using DDIM sampling.
6. Convert generated grayscale volumes into multiphase microstructures using phase ratio mapping.
7. Evaluate generated specimens using statistical descriptors or downstream numerical simulations.

## Installation

Clone the repository:

```bash
git clone https://github.com/your-username/MMR-DDPM.git
cd MMR-DDPM
```

Create a Python environment:

```bash
conda create -n mmr-ddpm python=3.9
conda activate mmr-ddpm
```

Install the required packages:

```bash
pip install torch torchvision torchaudio
pip install numpy scipy matplotlib tqdm einops accelerate ema-pytorch pillow
```

Depending on your CUDA version and system configuration, install the appropriate PyTorch version from the official PyTorch website.

## Dataset Preparation

The input data should be prepared as normalized 3D grayscale volumes. In this project, each training sample has a size of:

```text
128 × 128 × 128
```

The voxel intensity values are normalized to the range:

```text
0 to 1
```

Each 3D volume is then interpreted as a pseudo-3D tensor with shape:

```text
channels × height × width = 128 × 128 × 128
```

where the channel dimension corresponds to the depth direction.

A typical dataset directory may be organized as:

```text
dataset/
├── train/
│   ├── sample_0001.npy
│   ├── sample_0002.npy
│   ├── sample_0003.npy
│   └── ...
└── test/
    ├── sample_0001.npy
    ├── sample_0002.npy
    └── ...
```

## Training

The DDPM can be trained using the provided training script or notebook.

Example:

```bash
python train.py
```

or, if using Jupyter Notebook:

```text
train_3D_128.ipynb
```

The main model settings used in this project are:

```text
Image size: 128 × 128
Channels: 128
Base U-Net dimension: 256
Channel multipliers: (1, 2, 2, 2, 2, 2)
Diffusion timesteps: 1000
Sampling method: DDIM
Objective: v-parameterization
Noise schedule: cosine
EMA decay: 0.995
```

## Generation

After training, new grayscale microstructures can be generated from Gaussian noise using DDIM sampling.

Example:

```bash
python generate.py
```

or, if using Jupyter Notebook:

```text
gen_3D_128_add_conditions.ipynb
```

The generated output is a continuous grayscale volume with size:

```text
128 × 128 × 128
```

The output can be saved as `.npy` files for further visualization, phase mapping, statistical characterization, or numerical simulation.

## Phase Ratio Mapping

The DDPM generates continuous grayscale volumes. For multiphase material analysis, these grayscale volumes can be converted into discrete phase volumes through phase ratio mapping.

In this procedure, voxel intensities are sorted and assigned to material phases according to target phase volume fractions. For cement paste microstructures, the phases may include:

* Pore
* Outer product
* Inner product
* Unhydrated clinker

This post-processing step allows generated grayscale volumes to be converted into four-phase virtual specimens for statistical and mechanical evaluation.

## Statistical Validation

Generated microstructures can be evaluated using spatial statistical descriptors, such as:

* Two-point correlation function
* Lineal-path function
* Phase volume fraction
* Grayscale histogram comparison

These metrics are more appropriate for multiphase material microstructures than natural-image-based metrics such as FID or Inception Score.

## Repository Structure

A possible repository structure is shown below:

```text
MMR-DDPM/
├── denoising_diffusion_pytorch.py
├── v_param_continuous_time_gaussian_diffusion.py
├── karras_unet.py
├── karras_unet_3d.py
├── attend.py
├── train_3D_128.ipynb
├── gen_3D_128_add_conditions.ipynb
├── README.md
├── LICENSE
└── data/
```

## Citation

If you use this code in your research, please cite the related paper:

```bibtex
@article{Kim_MMR_DDPM,
  title   = {Generative Adversarial and Diffusion Models for 3D Microstructure Reconstruction and Mechanical Response Evaluation of Cement Pastes},
  author  = {Kim, Se-Yun and Stephan, Dietmar and Han, Tong-Seok},
  journal = {To be updated},
  year    = {To be updated}
}
```

## Acknowledgement

This implementation is adapted from the open-source PyTorch diffusion model implementation `lucidrains/denoising-diffusion-pytorch` and modified for pseudo-3D reconstruction of multiphase material microstructures.

## License

This project is released under the MIT License. Please see the `LICENSE` file for details.

If this repository includes code adapted from other open-source projects, the original license terms and attribution should be preserved.
