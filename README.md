
# STLDT

A Latent Diffusion Framework for Spatial Transcriptomics Simulation and Controllable Virtual Tissue Generation

![Overview of STLDT](framework.png)

STLDT is a two-stage deep generative framework that integrates spatially informed variational representation learning with label-guided latent diffusion for realistic spatial transcriptomics simulation and controllable virtual tissue generation.

## Software dependencies

Python==3.8.20 <br />
torch==2.0.1 <br />
torchvision==0.15.2 <br />
numpy==1.22.0 <br />
pandas==1.5.3 <br />
scipy==1.10.1 <br />
scanpy==1.9.1 <br />
anndata==0.8.0 <br />
timm==1.0.19 <br />
scikit-learn==1.3.2 <br />
matplotlib==3.6.3 <br />
h5py==3.11.0 <br />
numba==0.55.2 <br />
seaborn==0.12.2 <br />
squidpy==1.2.3 <br />
statsmodels==0.14.1 <br />
tqdm==4.67.1 <br />

## Set up

First, clone the repository.

```bash
git clone https://github.com/hydong123/STLDT.git
cd STLDT
```

Then, we suggest creating a new conda environment:

```bash
conda create -n stldt python=3.10
conda activate stldt
```

Install PyTorch according to your CUDA environment and install the other required packages.

```bash
pip install numpy pandas scipy scanpy timm
```

## Datasets

We employed three publicly available spatial transcriptomics datasets to evaluate the performance of STLDT.

### 1. Human Dorsolateral Prefrontal Cortex (DLPFC)

- **Species**: Human
- **Tissue**: Dorsolateral prefrontal cortex
- **Technology**: 10x Genomics Visium
- **Content**: Spatial gene expression profiles and cortical layer annotations from human DLPFC tissue sections.

The dataset can be downloaded from:

https://huggingface.co/datasets/han-shu/st_datasets/tree/main/DLPFC

### 2. Mouse Embryo

- **Species**: Mouse
- **Tissue**: Embryo
- **Technology**: Stereo-seq
- **Developmental stages**: E9.5 and E10.5
- **Content**: Spatial transcriptomic profiles of mouse embryonic tissues across developmental stages.

The dataset can be downloaded from STOmicsDB (accession: STDS0000058):

https://db.cngb.org/stomics/datasets/STDS0000058/summary

### 3. Axolotl Telencephalon

- **Species**: Axolotl
- **Tissue**: Telencephalon
- **Technology**: Single-cell Stereo-seq
- **Sample**: 10DPI_2
- **Content**: Spatial gene expression profiles and cell-type annotations of the regenerating axolotl telencephalon.

The dataset can be downloaded from STOmicsDB (accession: STDS0000056):

https://db.cngb.org/stomics/datasets/STDS0000056/summary

## Source code

The source code of STLDT consists of three main components:

- **GPVAE**: Gaussian process-based variational autoencoder for spatially informed latent representation learning.
- **VAE**: Variational autoencoder for reference-free latent representation learning.
- **DDT**: Label-guided Decoupled Diffusion Transformer for conditional generation of latent representations.

## Tutorials

STLDT supports the following applications:

1. Spatial transcriptomics data simulation.
2. Preservation of statistical characteristics and biological signals.
3. Spatial spot interpolation and gene expression imputation.
4. Conditional generation across tissue sections and developmental stages.
5. Controllable reference-free virtual tissue generation.

## Contact

For any questions regarding STLDT, please contact:

Jing Chen (chen-jing@bistu.edu.cn)
