# The Interplay of Data Structure and Imbalance in the Learning Dynamics of Diffusion Models

This is the companion code repository for https://arxiv.org/abs/2605.06367. It contains codes for training diffusion models on imbalanced, multimodal datasets that have varying class variances and centroid geometries.

## Getting Started

The repository contains the following folders:

1) Random_Features: study of score-based diffusion through a random feature model. Its subdirectories are:
   - `Training/`: trains the random-feature score model and records train, test, and score-matching loss curves.
   - `Spectrum_Numerical_Semi_Analytical/`: computes numerical spectra and semi-analytical learning curves for the feature covariance matrix.
   - `Spectrum_Asymptotic_Theory/`: computes asymptotic spectra and fully analytical learning curves using self-consistent equations.
   - `Speciation_VS_RF_Inference/`: measures speciation time by probing emergence of outliers eigenvalues and their eigenvectors alignment with mixtures centroids.
2) Experiments: trains U-Net diffusion models (DDPM) on two-class subsets of Fashion-MNIST and CIFAR-10 with different class proportions, and tracks when each class starts to be memorized during training. Its contents are:
   - `train_diffusion.py`, `generate_samples.py`, `train_classifier.py` and `utils/`: train diffusion models, sample from them, and then train classifiers to assign samples to a class.
   - `training_example.ipynb` and `training_instruction.md`: show how the models were trained and cache the results for analysis.
   - `paper_figures.ipynb`: reproduces the figures in the paper from the provided cached results.
   - _Note_: The datasets, generated samples, and trained diffusion models are excluded due to their size. See the README files in the data and models folders for more information.

## Repository Structure

- `Random_Features/` - Main random-feature study directory
  - `Training/` - Random-feature score-model training
    - `Training_random_features_mixture_unbalance.py` - Training script
    - `README.md` - Training instructions, options, and output format
    - `results_training/` - Training output directory
  - `Spectrum_Numerical_Semi_Analytical/` - Numerical spectral analysis and semi-analytical learning curves
    - `Compute_U_spectrum_and_SemiAnalytical_Learning_Curves.py` - Spectral-analysis script
    - `README.md` - Usage and output documentation
    - `results_spectrum/` - Spectral-analysis output directory
  - `Spectrum_Asymptotic_Theory/` - Asymptotic spectral analysis and analytical learning curves
    - `saddle_point_spectrum.py` - Self-consistent spectrum solver
    - `README.md` - Usage and output documentation
  - `Speciation_VS_RF_Inference/` - Diffusion-time sweep for centroids signals
    - `centroids_SNR_at_speciation_scale.py` - Class-inference-probing script
    - `README.md` - Usage and output documentation
    - `results_inference_centroids/` - Speciation output directory
- `Experiments/` - Main experiments directory (diffusion models on two-class Fashion-MNIST and CIFAR-10 subsets)
  - `paper_figures.ipynb` - Reproduces the paper figures from the cached results
  - `training_example.ipynb` - Example of training a model and computing its cached results (one configuration per dataset)
  - `training_instruction.md` - Training instructions for all configurations, including SLURM usage
  - `train_diffusion.py` - Diffusion-model (U-Net DDPM) training script
  - `generate_samples.py` - Generates samples at every saved checkpoint
  - `train_classifier.py` - Trains the binary classifiers that assign generated samples to a class
  - `pyproject.toml`, `uv.lock` - Python environment (install with `uv sync`)
  - `utils/` - Model, diffusion, data-loading and plotting modules
  - `data/` - Dataset location (datasets not included; see `README.md` in `CIFAR/` and `FashionMNIST/`)
  - `models/` - Cached results used by `paper_figures.ipynb`
    - `FashionMNIST_8000/` - Sneaker-vs-partner memorization summaries and nearest-neighbour cache
    - `CIFAR_3000/` - Automobile-vs-deer memorization curve and nearest-neighbour cache
    - `RF_Replication/` - Random-feature memorization gaps (from `Random_Features/`)
    - `class_variance_cache.csv` - Per-class variance of both datasets
    - `*/generated_samples/` - Generated samples (not included, about 850 MB; see `README.md` inside)
  - `images/` - Output figures
    - `pub/` - Paper figures written by `paper_figures.ipynb`
    - `FashionMNIST_8000/`, `CIFAR_3000/` - Example training images and generated samples

## Features

**Random features (`Random_Features/`)**
- Random feature diffusion model implementation
- Support for imbalanced class distributions
- Multiple optimizer options (SGD, Adam)
- Two diffusion types (Free Diffusion, Ornstein-Uhlenbeck)
- Comprehensive logging and evaluation metrics
- Multiple independent training realizations

**Experiments (`Experiments/`)**
- U-Net diffusion model (DDPM) training on two-class subsets of Fashion-MNIST and CIFAR-10 with adjustable class proportions
- Multiple noise schedules (linear, cosine, fixed)
- Log-spaced checkpoints and resumable training and sampling
- Memorization measured by the nearest-neighbour distance ratio, overall and per class (using binary ResNet-18 classifiers)
- Cached results to reproduce the paper figures without retraining
- `uv` environment for reproducibility
