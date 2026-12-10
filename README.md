# LRSP-PAN

This repository provides the implementation of LRSP-PAN for single-pair
hyperspectral pansharpening.

## Data availability

Because hyperspectral datasets are large, we currently provide only the
publicly available Pavia University source file:

```text
PaviaU.mat
```

The other public datasets used in the experiments can be downloaded from
their corresponding official sources and processed in the same way.

## Environment

Create the Conda environment:

```bash
conda env create -f environment.yml
conda activate hs_pan_toolbox_environment
```

A CUDA-capable GPU is recommended. The provided environment uses Python
3.10, PyTorch 2.5.1, and CUDA 11.8.

## One-command reproduction

Place `PaviaU.mat` in the repository root, activate the Conda environment,
and run:

```bash
bash run_all.sh
```

The script automatically:

1. runs `preprocessing.py` to generate `PaviaU_X4.npz`;
2. trains the HSI-to-PAN degradation model;
3. trains the spectral diffusion prior; and
4. performs the final fusion optimization.

All terminal output is also written to `run_all.log`. A different
configuration can be passed as the first argument:

```bash
bash run_all.sh configs/default.yaml
```

## Manual execution

The same pipeline can be run manually from the repository root.

### Data preprocessing

```bash
python preprocessing.py
```

### Stage 1: HSI-to-PAN degradation model

```bash
python scripts/00_train_hs_to_pan.py --config configs/default.yaml
```

Main output:

```text
outputs_PaviaU_X4/hs_to_pan/checkpoint.pth
```

### Stage 2: spectral diffusion prior

```bash
python scripts/01_train_diffusion.py --config configs/default.yaml
```

Main output:

```text
outputs_PaviaU_X4/diffusion/checkpoint_best.pth
```

### Stage 3: fusion optimization

```bash
python scripts/02_optimize_fusion.py --config configs/default.yaml
```

Main outputs:

```text
outputs_PaviaU_X4/fusion/X_all.npy
outputs_PaviaU_X4/fusion/sample_000/X.npy
outputs_PaviaU_X4/fusion/sample_000/metrics.csv
outputs_PaviaU_X4/fusion/sample_000/RGB_preview.png
```

Additional samples are stored in `sample_001`, `sample_002`, and so on.

To use another public dataset, update the paths and dataset settings at the
bottom of `preprocessing.py`, then update `data_path`, `output_dir`,
`scale_factor`, `visible_band_indices`, and `rgb_bands` in
`configs/default.yaml`.
