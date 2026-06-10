# MMR-DDPM

**MMR-DDPM** stands for **Multiphase Material Reconstruction using Denoising Diffusion Probabilistic Models**.

MMR-DDPM is a PyTorch implementation for reconstructing and generating three-dimensional grayscale microstructures of multiphase materials using a denoising diffusion probabilistic model (DDPM). The model was developed for 3D cement paste microstructure reconstruction from X-ray micro-computed tomography (micro-CT) data, but the framework can be adapted to other multiphase material systems.

The main idea of MMR-DDPM is to represent a 3D grayscale volume as a pseudo-3D tensor. A 128 × 128 × 128 CT volume is treated as a 2D tensor with 128 channels, where the channel dimension corresponds to the depth direction of the volume. This representation allows volumetric information to be processed using a memory-efficient 2D U-Net architecture.

## Features

* Pseudo-3D representation of 3D grayscale microstructures
* DDPM-based reconstruction and generation of 3D multiphase material microstructures
* 2D U-Net backbone adapted for volumetric microstructure data
* ResNet blocks with RMSNorm and SiLU activation
* Attention modules for capturing spatial dependencies
* Support for v-parameterization
* Cosine noise schedule
* DDIM sampling for efficient generation
* Exponential moving average (EMA) for stable sampling
* Automatic mixed precision (AMP) for reduced memory usage
* Post-processing workflow for phase ratio mapping and multiphase microstructure generation

## Model Overview

MMR-DDPM uses a pseudo-3D U-Net-based DDPM. Instead of applying 3D convolution directly to volumetric CT images, each 3D volume is rearranged as a 2D tensor.

```text
Original 3D volume:
128 × 128 × 128

Pseudo-3D tensor:
C × H × W

C = 128
H = 128
W = 128

Depth direction → Channel dimension
```

In this representation, the 128 channels correspond to the 128 slices along the depth direction. The model therefore receives the full depth information of the 3D volume through the channel dimension while using standard 2D convolutional operations in the spatial plane.

During training, Gaussian noise is gradually added to the normalized grayscale microstructure. The U-Net is trained to predict the diffusion target at each timestep. In the v-parameterized formulation, the model predicts the velocity target rather than directly predicting the noise or the clean image.

During generation, the model starts from pure Gaussian noise and iteratively denoises it using DDIM sampling. The generated output is a continuous grayscale pseudo-3D tensor, which is then reinterpreted as a 128 × 128 × 128 grayscale volume.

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

The input data should be prepared as normalized 3D grayscale volumes. In this project, each training sample has the following size:

```text
128 × 128 × 128
```

The voxel intensity values should be normalized to the following range:

```text
0 to 1
```

Each 3D volume is interpreted as a pseudo-3D tensor:

```text
Input volume:
128 × 128 × 128

Pseudo-3D tensor:
channels × height × width = 128 × 128 × 128

Meaning:
channels = depth slices
height   = Y-direction
width    = X-direction
```

A typical dataset directory may be organized as follows:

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

The generated output is a continuous grayscale volume with the following size:

```text
128 × 128 × 128
```

The output can be saved as `.npy` files for further visualization, phase mapping, statistical characterization, or numerical simulation.

## Phase Ratio Mapping

MMR-DDPM generates continuous grayscale volumes. For multiphase material analysis, these grayscale volumes can be converted into discrete phase volumes through phase ratio mapping.

In this procedure, voxel intensities are sorted and assigned to material phases according to target phase volume fractions.

For cement paste microstructures, the phases may include:

```text
1. Pore
2. Outer product
3. Inner product
4. Unhydrated clinker
```

This post-processing step converts generated grayscale volumes into multiphase virtual specimens for statistical and mechanical evaluation.

## Statistical Validation

Generated microstructures can be evaluated using spatial statistical descriptors, such as:

```text
- Phase volume fraction
- Grayscale histogram
- Two-point correlation function
- Lineal-path function
```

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

## Notes

This repository focuses on pseudo-3D DDPM-based reconstruction of multiphase material microstructures. Although the model was developed using cement paste micro-CT data, the same framework can be extended to other multiphase material systems if appropriate 3D grayscale training data are available.

The DDPM generation step is not conditioned on a specific target specimen. Instead, the model learns the distribution of grayscale microstructures from the training dataset. Specimen-specific phase comparison can be performed later through post-processing steps such as phase ratio mapping.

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
