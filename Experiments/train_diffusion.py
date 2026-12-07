'''
Diffusion Model Training Script
Command-line interface for training diffusion models on various datasets
'''
#! Import System Modules and Packages
import argparse
import matplotlib.pyplot as plt
import torch
from torch import nn
from torch.amp.grad_scaler import GradScaler
import sys
import os
import numpy as np
import pathlib


#! Import Modules
sys.path.insert(1, './utils/')
import unet
import plot
import diffusion_model as dm
import loader
import cfg


#! Define Auxiliary Functions
def set_seed(seed=None):
    """
    Set random seeds for reproducible results across all libraries
    Parameter:
        seed: random seed; default is None
    """
    if seed:
        np.random.seed(seed)

        # Set PyTorch random seeds
        torch.manual_seed(seed)
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)  # For multi-GPU setups

        # Set PyTorch deterministic behavior
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

        # Set environment variable for CUDA deterministic algorithms
        os.environ['PYTHONHASHSEED'] = str(seed)
        os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'

        # Enable deterministic algorithms (PyTorch 1.8+)
        if hasattr(torch, 'use_deterministic_algorithms'):
            torch.use_deterministic_algorithms(True)

        print(f"All random seeds set to {seed} for reproducible results")


def set_dataset_specifics(config, dataset):
    '''
    Set dataset specific parameters.
    Parameters:
        config: configuration object
        dataset: dataset name
    Returns:
        config: updated configuration object
    '''
    if dataset == 'CIFAR':
        config.n_images = 3000
        config.path_data = f'./data/{dataset}'
    elif dataset == 'MNIST' or dataset == 'FashionMNIST':
        config.n_images = 10000
        config.path_data = f'./data/'
    elif dataset == 'LSUN':
        config.n_images = 5000
        config.path_data = f'./data/{dataset.lower()}'
    else:
        raise NotImplementedError(f"Dataset {dataset} not supported.")

    config.path_save = './'
    return config


def find_latest_checkpoint(model_dir, schedule, timestep, class_ratio, classes, save_schedule):
    '''
    Find the latest checkpoint in the model directory based on step number.
    Parameters:
        model_dir: path to the model directory
        schedule: diffusion schedule (e.g., 'linear')
        timestep: number of diffusion timesteps
        class_ratio: class ratio for naming convention
        classes: list of class indices
        save_schedule: 'linear' or 'log'
    Returns:
        checkpoint_path: path to the latest checkpoint, or None if not found
        step: the step number of the latest checkpoint
    '''
    import glob
    import re

    # Format class_ratio for filename matching (0.5 -> b0_5, 0.2 -> b0_2)
    ratio_str = f"b{class_ratio}".replace('.', '_')

    # Format classes
    class_suffix = f'c{"_".join(str(c) for c in classes)}'

    # Format save schedule tag
    ckpt_tag = '_logckpt' if save_schedule == 'log' else ''

    # Pattern to match checkpoint files
    pattern = f"model_diffusion_{schedule}_t{timestep}_{ratio_str}_{class_suffix}{ckpt_tag}_*.pt"
    checkpoint_pattern = model_dir / pattern

    checkpoints = list(glob.glob(str(checkpoint_pattern)))

    # Filter out any checkpoints with '_wrong' in the name
    checkpoints = [c for c in checkpoints if '_wrong' not in c]

    if not checkpoints:
        print(f"No checkpoints found matching pattern: {checkpoint_pattern}")
        return None, 0

    # Extract step numbers and find the maximum
    step_pattern = re.compile(r'_(\d+)\.pt$')
    max_step = 0
    latest_checkpoint = None

    for ckpt in checkpoints:
        match = step_pattern.search(ckpt)
        if match:
            step = int(match.group(1))
            if step > max_step:
                max_step = step
                latest_checkpoint = ckpt

    if latest_checkpoint:
        print(f"Found latest checkpoint: {latest_checkpoint} (step {max_step})")
        return latest_checkpoint, max_step
    else:
        print("Could not parse step numbers from checkpoint filenames")
        return None, 0


#! Define Parser
def parse_arguments():
    """
    Parse command line arguments
    Returns:
        args: parsed arguments
    """
    parser = argparse.ArgumentParser(
        description='Train a diffusion model on various datasets',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )

    parser.add_argument('--seed', type=int, default=None,
                        help='Random seed for reproducibility')

    parser.add_argument('--dataset', type=str, default='FashionMNIST',
                        choices=['CIFAR', 'MNIST', 'FashionMNIST', 'LSUN'],
                        help='Dataset to use for training')

    parser.add_argument('--img_ratio', type=float, default=1.0,
                        help='Image ratio (affects number of images)')

    parser.add_argument('--class_ratio', type=float, default=0.5,
                        help='Ratio of first class in the dataset')


    parser.add_argument('--timestep', type=int, default=1000,
                        help='Number of diffusion timesteps')


    parser.add_argument('--schedule', type=str, default='linear',
                        choices=['linear', 'cosine', 'fixed'],
                        help='Diffusion schedule to use')

    parser.add_argument('--lr', type=float, default=1e-4,
                        help='Learning rate for the optimizer')


    parser.add_argument('--epochs', type=int, default=int(1e5+1),
                        help='Training time')


    parser.add_argument('--batch_size_divider', type=int, default=1,
                        help='Divider for batch size reduction')


    parser.add_argument('--save_every', type=int, default=1000,
                        help='Save model every N steps (used when --save_schedule=linear)')

    parser.add_argument('--save_schedule', type=str, default='linear',
                        choices=['linear', 'log'],
                        help='Checkpoint saving schedule: linear (every N steps) or log (geomspace)')

    parser.add_argument('--save_per_decade', type=int, default=5,
                        help='Number of checkpoints per log-decade (used when --save_schedule=log)')


    parser.add_argument('--device', type=str, default='cuda',
                        choices=['cuda', 'cpu'],
                        help='Device to use for training')

    parser.add_argument('--gpu_id', type=int, default=None,
                        help='GPU index to use. Sets CUDA_VISIBLE_DEVICES for multi-GPU jobs')


    parser.add_argument('--download', type=bool, default=False,
                        help='Download the dataset if not present (only support MNIST, Fashion MNIST, and CIFAR)')


    parser.add_argument('--classes', type=int, nargs=2, default=[1, 7],
                        help='Two class indices to use for binary classification (e.g., --classes 1 4 for automobile and deer)')


    parser.add_argument('--resume', type=str, default=None,
                        help='Path to checkpoint to resume training from')


    parser.add_argument('--start_step', type=int, default=0,
                        help='Starting step number when resuming (extracted from checkpoint filename)')


    parser.add_argument('--resume_latest', action='store_true',
                        help='Automatically find and resume from the latest checkpoint in the model directory')
    parser.add_argument('--dry_run', action='store_true',
                        help='Validate config and dataset loading, then exit without training')


    args = parser.parse_args()

    # Set CUDA_VISIBLE_DEVICES early, before any CUDA initialization
    if args.gpu_id is not None and args.device == 'cuda':
        os.environ['CUDA_VISIBLE_DEVICES'] = str(args.gpu_id)

    return args


#! Config
def setup_paths_and_config(args):
    """
    Setup configuration and paths based on arguments
    """
    # Set random seed
    set_seed(args.seed)

    # Load and configure dataset
    config = cfg.load_config(args.dataset)
    config = set_dataset_specifics(config, args.dataset)

    # Apply command line parameters
    config.n_images *= args.img_ratio
    config.n_images = int(config.n_images)
    config.props = [args.class_ratio, 1 - args.class_ratio]
    config.DIFFUSION_T = args.timestep
    config.DEVICE = args.device
    config.LR = args.lr
    config.N_STEPS = args.epochs

    # Create suffix for saving
    suffix = f'{config.DATASET}_{int(config.n_images)}'

    # Setup paths
    path_images = pathlib.Path(config.path_save) / 'images' / suffix
    path_models = pathlib.Path(config.path_save) / 'models' / suffix
    path_images.mkdir(parents=True, exist_ok=True)
    path_models.mkdir(parents=True, exist_ok=True)

    # Save configuration files
    os.system(f'cp utils/loader.py {path_models / "_loader.py"}')
    os.system(f'cp utils/cfg.py {path_models / "_cfg.py"}')
    os.system(f'cp utils/diffusion_model.py {path_models / "_diffusion_model.py"}')

    return config, path_images, path_models, suffix


#! Dataloader
def load_and_process_data(config, args):
    """
    Load and process dataset
    params:
        config:
        args:
    """
    print(f"Loading {config.DATASET} dataset...")

    # Load dataset
    if config.DATASET in ['CIFAR', 'MNIST', 'FashionMNIST']:
        fn_loader = f'loader.load_{config.DATASET}' + \
                    f'(config, include_list={args.classes}, loadtest=True,' + \
                    f' download={args.download}, props={config.props})'
    else:
        fn_loader = f'loader.load_{config.DATASET}' + \
                    f'(config, loadtest=True, props={config.props})'

    trainset, testset = eval(fn_loader)

    print(f"Dataset loaded: {len(trainset)} training samples")
    if testset is not None:
        print(f"Test set: {len(testset)} samples")

    return trainset, testset


#!
def setup_model_and_training(config, args):
    """Setup model and training components"""
    print("Setting up model...")

    # Memory Management
    scaler = GradScaler(config.DEVICE)
    if hasattr(torch.backends.cuda, 'enable_flash_sdp'):
        torch.backends.cuda.enable_flash_sdp(True)

    # Define UNet Model
    model = unet.UNet(
        input_channels          = config.IMG_SHAPE[0],
        output_channels         = config.IMG_SHAPE[0],
        base_channels           = 64,
        base_channels_multiples = (1, 2, 4, 4),
        apply_attention         = (False, True, True, False),
        dropout_rate            = 0.1,
    )

    model.to(config.DEVICE)
    n_params = sum(p.numel() for p in model.parameters())
    print(f'Model parameters: {n_params/1e6:.2f}M')

    # Clear cache and adjust batch size
    torch.cuda.empty_cache()

    config.BATCH_SIZE = max(1, config.BATCH_SIZE // args.batch_size_divider)
    print(f"Batch size: {config.BATCH_SIZE}")

    # Setup training components
    optimizer = torch.optim.Adam(model.parameters(), lr=config.LR)
    df = dm.DiffusionConfig(diffusion_T=config.DIFFUSION_T,
                            img_shape=config.IMG_SHAPE,
                            device=config.DEVICE,
                            schedule=args.schedule)
    loss_fn = nn.MSELoss()

    return model, optimizer, df, loss_fn, scaler


def main():
    """Main training function"""
    # Parse arguments
    args = parse_arguments()

    print("=" * 50)
    print("Diffusion Model Training")
    print("=" * 50)
    print(f"Configuration:")
    print(f"  Dataset: {args.dataset}")
    print(f"  Classes: {args.classes}")
    print(f"  Random seed: {args.seed}")
    print(f"  Image ratio: {args.img_ratio}")
    print(f"  First class ratio: {args.class_ratio}")
    print(f"  Diffusion time: {args.timestep}")
    print(f"  Learning rate: {args.lr}")
    print(f"  Epochs: {args.epochs}")
    print(f"  Save schedule: {args.save_schedule}")
    if args.save_schedule == 'log':
        print(f"  Checkpoints per decade: {args.save_per_decade}")
    else:
        print(f"  Save every: {args.save_every} steps")
    print(f"  Device: {args.device}")
    print("=" * 50)

    # Setup configuration and paths
    config, path_images, path_models, suffix = setup_paths_and_config(args)

    # Load and process data
    trainset, testset = load_and_process_data(config, args)

    # Create data loaders
    trainloader = torch.utils.data.DataLoader(trainset,
                                              batch_size=config.BATCH_SIZE,
                                              shuffle=True,
                                              num_workers=0,
                                              pin_memory=False)

    if testset is not None:
        testloader = torch.utils.data.DataLoader(testset,
                                                 batch_size=config.BATCH_SIZE,
                                                 shuffle=False,
                                                 num_workers=0,
                                                 pin_memory=False)

    # Plot and save sample training images
    print("Saving sample training images...")
    dataiter = iter(trainloader)
    images, _ = next(dataiter)
    plot.imshow(images, config.mean, config.std)
    plt.savefig(path_images / 'diffusion_training_set.pdf', bbox_inches='tight')
    plt.close()

    # Compute Lambda (largest eigenvalue)
    print("Computing largest eigenvalue...")
    try:
        # Try with full dataset first
        lambda_loader = torch.utils.data.DataLoader(trainset,
                                                    batch_size=len(trainset),
                                                    shuffle=False,
                                                    num_workers=0,
                                                    pin_memory=False)
        dataiter = iter(lambda_loader)
        images, labels = next(dataiter)
    except:
        # If memory error, use smaller batch
        print("Using smaller batch for eigenvalue computation...")
        lambda_loader = torch.utils.data.DataLoader(trainset,
                                                    batch_size=min(1000, len(trainset)),
                                                    shuffle=False,
                                                    num_workers=0,
                                                    pin_memory=False)
        dataiter = iter(lambda_loader)
        images, labels = next(dataiter)

    # Use only the first channel
    tt = images[:,0,:,:].reshape(-1, np.prod(config.IMG_SHAPE[1::]))
    cov = torch.cov(tt.T)
    Lambda = torch.lobpcg(cov)[0].item()

    print(f'Largest eigenvalue: {Lambda:.4f}')
    with open(path_models / 'largest_lambda.txt', 'w') as f:
        f.write(f'{Lambda}\n')

    # Setup model and training
    model, optimizer, df, loss_fn, _ = setup_model_and_training(config, args)

    # Load checkpoint if resuming
    start_step = 0
    resume_path = args.resume

    # Auto-find latest checkpoint if --resume_latest is set
    if args.resume_latest:
        print("Searching for latest checkpoint...")
        resume_path, start_step = find_latest_checkpoint(
            path_models, args.schedule, args.timestep, args.class_ratio, args.classes, args.save_schedule
        )
        if resume_path is None:
            print("No checkpoint found, starting from scratch.")
    elif args.resume:
        start_step = args.start_step

    if resume_path:
        print(f"Loading checkpoint from: {resume_path}")
        checkpoint = torch.load(resume_path, map_location=config.DEVICE, weights_only=True)
        model.load_state_dict(checkpoint)
        print(f"Resuming from step {start_step}")

    # Create final training loader with adjusted batch size
    trainloader = torch.utils.data.DataLoader(trainset,
                                              batch_size=config.BATCH_SIZE,
                                              shuffle=True,
                                              num_workers=2,
                                              persistent_workers=True,
                                              pin_memory=True)

    # Compute save steps
    save_steps = None
    if args.save_schedule == 'log':
        # Compute log-spaced save steps with args.save_per_decade checkpoints per decade
        t_min = max(start_step, 1)  # avoid log(0)
        t_max = config.N_STEPS
        n_decades = np.log10(t_max) - np.log10(t_min)
        n_checkpoints = max(1, int(np.ceil(n_decades * args.save_per_decade)))
        save_steps = set(int(s) for s in np.geomspace(t_min, t_max, n_checkpoints))
        # Always include the final step
        save_steps.add(config.N_STEPS)
        print(f"Log-scale saving: {len(save_steps)} checkpoints across {n_decades:.1f} decades")
        print(f"Save steps (first 10): {sorted(save_steps)[:10]}")
        print(f"Save steps (last 10):  {sorted(save_steps)[-10:]}")

    # Start training
    print("Starting training...")
    print(f"Training for {config.N_STEPS} steps with batch size {config.BATCH_SIZE}")
    print(f"Diffusion timesteps: {config.DIFFUSION_T}")

    if args.dry_run:
        print("[DRY RUN] Configuration validated successfully. Exiting without training.")
        print(f"[DRY RUN] Classes: {args.classes}")
        print(f"[DRY RUN] Class ratio: {args.class_ratio}")
        print(f"[DRY RUN] Schedule: {args.schedule}, Timesteps: {args.timestep}")
        print(f"[DRY RUN] Save schedule: {args.save_schedule}")
        if save_steps is not None:
            print(f"[DRY RUN] Save steps count: {len(save_steps)}")
        return

    dm.train(model, trainloader, optimizer, config, df,
             loss_fn, args.save_every, suffix, start_step=start_step,
             classes=args.classes, save_steps=save_steps,
             save_schedule=args.save_schedule)

    print("Training completed!")


if __name__ == "__main__":
    main()
