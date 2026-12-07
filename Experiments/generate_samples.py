#!/usr/bin/env python3
"""
Generate samples at each checkpoint and save them as .npz files.

Replicates the behavior of sections 1-2 of basic_fashionmnist_analysis_pipeline.ipynb
with RELOAD_SAMPLES=False and SAVE_SAMPLES=True.

Usage:
    python generate_samples.py --classes 7 0 --class_ratio 0.25 --diffusion_t 1000
    python generate_samples.py --classes 7 0 --class_ratio 0.25 --ckpt_scale log
"""

import argparse
import sys
import re
import numpy as np
import torch
from pathlib import Path

sys.path.insert(0, './utils/')

import unet
import diffusion_model as dm
import cfg
import loader


def parse_checkpoint_step(filename):
    """Extract training step from model filename."""
    match = re.search(r'_(\d+)\.pt$', str(filename))
    return int(match.group(1)) if match else None


def load_model(model_path, config, device='cuda'):
    """Load a trained UNet model."""
    model = unet.UNet(
        input_channels=config.IMG_SHAPE[0],
        output_channels=config.IMG_SHAPE[0],
        base_channels=64,
        base_channels_multiples=(1, 2, 4, 4),
        apply_attention=(False, True, True, False),
        dropout_rate=0.1,
    )
    model.load_state_dict(torch.load(model_path, map_location=device, weights_only=True))
    model.to(device)
    model.eval()
    return model


def generate_samples(model, config, n_samples=500, device='cuda', diffusion_T=1000):
    """Generate samples from diffusion model."""
    model.eval()
    df = dm.DiffusionConfig(
        diffusion_T=diffusion_T,
        img_shape=config.IMG_SHAPE,
        device=device,
        schedule='linear'
    )
    samples, _ = dm.sample_diffusion_from_noise(
        model, n_images=n_samples, config=config, df=df, dim=4
    )
    return samples


def main():
    parser = argparse.ArgumentParser(
        description='Generate samples at each checkpoint and save as .npz',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument('--classes', type=int, nargs=2, required=True,
                        help='Two class indices (e.g., 7 0)')
    parser.add_argument('--class_ratio', type=float, required=True,
                        help='Proportion of the FIRST class (e.g., 0.25)')
    parser.add_argument('--dataset', type=str, default='FashionMNIST',
                        choices=['FashionMNIST', 'MNIST', 'CIFAR'],
                        help='Dataset name')
    parser.add_argument('--diffusion_t', type=int, default=1000,
                        help='Number of diffusion timesteps')
    parser.add_argument('--n_samples', type=int, default=500,
                        help='Number of samples to generate per checkpoint')
    parser.add_argument('--ckpt_scale', type=str, default='log',
                        choices=['linear', 'log'],
                        help='Checkpoint scale (linear or log)')
    parser.add_argument('--eval_every', type=int, default=None,
                        help='Evaluate every N checkpoints. Default: 10 for linear, 1 for log')
    parser.add_argument('--n_images', type=int, default=8000,
                        help='Total number of training images (determines model dir name)')
    parser.add_argument('--model_dir', type=str, default=None,
                        help='Model directory. Default: ./models/{dataset}_{n_images}')
    parser.add_argument('--gpu_id', type=int, default=0,
                        help='GPU index to use (for multi-GPU jobs)')
    parser.add_argument('--device', type=str, default='cuda',
                        choices=['cuda', 'cpu'],
                        help='Device to use')
    parser.add_argument('--schedule', type=str, default='linear',
                        choices=['linear', 'cosine', 'fixed'],
                        help='Diffusion noise schedule name (used in filename)')

    args = parser.parse_args()

    # Derived settings
    include_classes = list(args.classes)
    class_ratio = [args.class_ratio, 1.0 - args.class_ratio]
    class_suffix = f'c{"_".join(str(c) for c in include_classes)}'
    ckpt_tag = '_logckpt' if args.ckpt_scale == 'log' else ''
    eval_every = args.eval_every if args.eval_every is not None else (1 if args.ckpt_scale == 'log' else 10)

    if args.device == 'cuda':
        import os
        os.environ['CUDA_VISIBLE_DEVICES'] = str(args.gpu_id)

    model_dir = Path(args.model_dir) if args.model_dir else Path(f'./models/{args.dataset}_{args.n_images}')
    samples_dir = model_dir / 'generated_samples'
    samples_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print("Sample Generation")
    print("=" * 60)
    print(f"  Dataset:       {args.dataset}")
    print(f"  Classes:       {include_classes} (suffix: {class_suffix})")
    print(f"  Class ratio:   {class_ratio}")
    print(f"  Diffusion T:   {args.diffusion_t}")
    print(f"  Ckpt scale:    {args.ckpt_scale} (tag: '{ckpt_tag}')")
    print(f"  N samples:     {args.n_samples}")
    print(f"  Eval every:    {eval_every}")
    print(f"  Model dir:     {model_dir}")
    print(f"  Samples dir:   {samples_dir}")
    print(f"  Device:        {args.device}")
    print()

    # Load config
    config = cfg.load_config(args.dataset)
    config.DEVICE = args.device
    config.n_images = args.n_images
    # CIFAR10 lives under ./data/CIFAR (symlink to ./datasets/CIFAR); MNIST/FashionMNIST
    # sit directly under ./data/.
    config.path_data = './data/CIFAR' if args.dataset == 'CIFAR' else './data/'
    config.props = class_ratio

    # Load training data (needed for normalization: the model samples in the same
    # normalized space, so the subset must match the one the diffusion model was trained on).
    print("Loading training data...")
    loaders = {
        'FashionMNIST': loader.load_FashionMNIST,
        'MNIST':        loader.load_MNIST,
        'CIFAR':        loader.load_CIFAR,
    }
    trainset, _ = loaders[args.dataset](
        config,
        include_list=include_classes,
        props=class_ratio,
        loadtest=False,
        download=False
    )
    train_loader = torch.utils.data.DataLoader(trainset, batch_size=len(trainset), shuffle=False)
    training_images, training_labels = next(iter(train_loader))
    print(f"Loaded {len(training_images)} training images, shape: {training_images.shape}")

    # Find checkpoints
    ratio_str = f"b{class_ratio[0]}".replace('.', '_')
    model_pattern = f'model_diffusion_{args.schedule}_t{args.diffusion_t}_{ratio_str}_{class_suffix}{ckpt_tag}_*.pt'

    checkpoints = sorted(
        model_dir.glob(model_pattern),
        key=lambda x: parse_checkpoint_step(x.name) or 0
    )
    checkpoints = checkpoints[::eval_every]

    print(f"Model pattern: {model_pattern}")
    print(f"Found {len(checkpoints)} checkpoints to evaluate")
    if not checkpoints:
        print("ERROR: No checkpoints found!")
        sys.exit(1)

    steps = [parse_checkpoint_step(c.name) for c in checkpoints]
    print(f"Steps: {steps[:5]}...{steps[-3:]}")
    print()

    # Output filename
    samples_filename = samples_dir / f'samples_t{args.diffusion_t}_{ratio_str}_{class_suffix}{ckpt_tag}_n{args.n_samples}.npz'

    save_config = {
        'diffusion_t': args.diffusion_t,
        'class_ratio': class_ratio,
        'n_samples': args.n_samples,
        'dataset': args.dataset,
        'include_classes': include_classes,
        'ckpt_scale': args.ckpt_scale,
    }

    # Resume: load already-generated steps if the file exists
    stored_samples = {}
    if samples_filename.exists():
        print(f"Resuming from existing file: {samples_filename}")
        loaded = np.load(samples_filename, allow_pickle=True)
        stored_samples = {int(k): torch.from_numpy(v)
                         for k, v in loaded['samples'].item().items()}
        print(f"  Loaded {len(stored_samples)} already-done steps: "
              f"{sorted(stored_samples.keys())[:5]}...")
    else:
        print(f"No existing file found — starting from scratch.")

    # Generate samples for each checkpoint, skipping already-done steps
    skipped = 0
    new_steps = 0
    for i, checkpoint in enumerate(checkpoints):
        step = parse_checkpoint_step(checkpoint.name)

        if step in stored_samples:
            skipped += 1
            print(f"[{i+1}/{len(checkpoints)}] Step {step:,}: already done — skipping.")
            continue

        print(f"[{i+1}/{len(checkpoints)}] Step {step:,}: ", end='', flush=True)

        model = load_model(checkpoint, config, args.device)
        samples = generate_samples(model, config, n_samples=args.n_samples,
                                   device=args.device, diffusion_T=args.diffusion_t)
        stored_samples[step] = samples.cpu()
        new_steps += 1

        print(f"generated {len(samples)} samples, shape {samples.shape}")

        # Incremental save after every new checkpoint so progress is not lost
        np.savez_compressed(
            samples_filename,
            samples={k: v.numpy() for k, v in stored_samples.items()},
            config=save_config,
        )

        # Cleanup
        del model
        if args.device == 'cuda':
            torch.cuda.empty_cache()

    print(f"\nDone.  Total steps: {len(stored_samples)}  "
          f"(new: {new_steps}, skipped: {skipped})")
    print(f"Saved to: {samples_filename}")


if __name__ == '__main__':
    main()
