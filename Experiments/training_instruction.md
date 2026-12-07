# Training instructions

This describes the steps to train the models and save the results used by `paper_figures.ipynb`.

You can also find `training_example.ipynb`, which performs the same steps, but only for one configuration per dataset.

## Reproducing the results

| Objective | Script | Outputs |
|---|---|---|
| Train the diffusion model | `train_diffusion.py` | `models/<DATASET>_<N>/model_diffusion_*_logckpt_<step>.pt` |
| Generate samples at each checkpoint | `generate_samples.py` (Fashion-MNIST; CIFAR-10 see `training_example.ipynb`) | `models/<DATASET>_<N>/generated_samples/*.npz` |
| Train binary classifiers for each class pair | `train_classifier.py` | `models/classifiers/ResNet18_<DATASET>_c<a>_<b>` |
| Process memorization analysis | `training_example.ipynb` (memorization sections) | `models/<DATASET>_<N>/analysis_cache/...` |

## Requirements

- Python ≥ 3.12. You can also use [uv](https://docs.astral.sh/uv/) to install the required dependencies:

  ```bash
  uv sync
  uv run python train_diffusion.py --help
  ```

  Alternatively, you can activate the virtual environment manually:

  ```bash
  source .venv/bin/activate
  ```

  The lock file installs PyTorch built for CUDA 13.0 (see `[[tool.uv.index]]` in `pyproject.toml`). For another CUDA version, change that index URL and run `uv lock`.

- The datasets should be placed as described in `data/CIFAR/README.md` and `data/FashionMNIST/README.md`.

## Example: Fashion-MNIST (Sneaker vs partner class)

We consider the Sneaker class (class 7) paired with each of the other nine classes at Sneaker fractions of 0.25, 0.5, and 0.75, for a total of 27 models. Each model is trained using 8,000 images:

```bash
PARTNER=8      # any of 0 1 2 3 4 5 6 8 9
RATIO=0.5      # Sneaker fraction: 0.25, 0.5 or 0.75

# Train (log-spaced checkpoints, 5 per decade)
python train_diffusion.py --dataset FashionMNIST --classes 7 $PARTNER --class_ratio $RATIO --img_ratio 0.8 \
    --timestep 1000 --schedule linear --epochs 10000000 \
    --save_schedule log --save_per_decade 5 --seed 77 --resume_latest

# Generate 500 samples at every checkpoint (resumes from an existing file)
python generate_samples.py --dataset FashionMNIST --classes 7 $PARTNER --class_ratio $RATIO \
    --n_images 8000 --n_samples 500 --diffusion_t 1000 --ckpt_scale log

# Train binary classifiers for each class pair
python train_classifier.py --mode binary --dataset FashionMNIST --classes 7 $PARTNER --epochs 15
```

In the paper, training was stopped after about 3.9M steps (32 checkpoints).

We can further cache the results of every pair and ratio that has saved samples to speed up the nearest-neighbour analysis in `paper_figures.ipynb`:

- `models/FashionMNIST_8000/sample_pair_centroid_summary_logckpt.csv`
- `models/FashionMNIST_8000/analysis_cache/sneaker_pair_ratio_summaries/pair_ratio_summary_*.pkl`

## Example: CIFAR-10 (automobile vs deer)

Similarly, we can train the model using a balanced split (0.5) of 3,000 images of automobiles (class 1) and deer (class 4).

```bash
# Train diffusion model
python train_diffusion.py --dataset CIFAR --classes 1 4 --class_ratio 0.5 \
    --timestep 1000 --schedule linear --epochs 5600000 \
    --save_schedule log --save_per_decade 5 --seed 77 --resume_latest

# Build binary classifier
python train_classifier.py --mode binary --dataset CIFAR --classes 1 4 --epochs 15 --seed 0
```

**Note:** because of limited compute, the CIFAR-10 model in the paper was trained with checkpoints saved at regular (linear) intervals, up to 5.6M steps. The paper then selects checkpoints from these on a log scale (5 per decade). The log-scale training above therefore gives similar, but not identical, checkpoints. The original checkpoints are available from the authors on request.

## Running on a SLURM cluster

The paper models were trained as SLURM array jobs, one task per configuration. A minimal example is:

```bash
#!/usr/bin/env bash
#SBATCH --job-name=JOB_NAME
#SBATCH --account=ACCOUNT_NAME
#SBATCH --gpus=1
#SBATCH --time=3-00:00:00
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --array=0-26

set -euo pipefail
mkdir -p logs

PARTNERS=(0 1 2 3 4 5 6 8 9)
RATIOS=(0.25 0.5 0.75)
PARTNER=${PARTNERS[$((SLURM_ARRAY_TASK_ID % 9))]}
RATIO=${RATIOS[$((SLURM_ARRAY_TASK_ID / 9))]}

python train_diffusion.py --dataset FashionMNIST --classes 7 "$PARTNER" --class_ratio "$RATIO" --img_ratio 0.8 \
    --timestep 1000 --schedule linear --epochs 10000000 \
    --save_schedule log --save_per_decade 5 --seed 77 --resume_latest
```

Because of `--resume_latest`, a task that hits the time limit continues from its latest checkpoint when resubmitted. The sampling step can be submitted the same way, with `--dependency=afterany:<train_job_id>`.

## Other Notes

1. `models/RF_Replication/*.csv` come from the random-feature model part of this work. See the code in the corresponding folder of this repository.

2. `models/class_variance_cache.csv` and `models/CIFAR_3000/analysis_cache/target_class_nn_distances_*.pkl` will be recomputed by `paper_figures.ipynb` if they are deleted.

3. Example images are in `images/<DATASET>_<N>/`: `training_set_*.pdf` is a random batch of the training subset (saved by `training_example.ipynb`), and `sample_diffusion_*.pdf` are samples generated at a checkpoint. By default, `train_diffusion.py` writes such a sample grid at every saved checkpoint.
