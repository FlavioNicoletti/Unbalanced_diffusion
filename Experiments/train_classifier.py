'''Training classifiers for diffusion model analysis.

Usage
-----
  # Train binary classifier for a class pair  (e.g. Sneaker vs Bag)
  python train_classifier.py --mode binary --classes 7 8

  # Evaluate a saved classifier without re-training
  python train_classifier.py --mode binary --classes 7 8 --eval_only

Normalization
-------------
  binary : class-pair subset mean, std=1  (matches diffusion training)

  Binary classifiers are trained in the same normalisation space as the
  diffusion model so generated samples can be classified directly at
  inference time without any extra pre-processing.
'''

from copy import deepcopy
import pathlib
import argparse
import os
import numpy as np

import torch
import torchvision
import torchvision.transforms as transforms_module
from torch import nn
from torch.utils.data import random_split, DataLoader, Subset


# Class-name look-up tables
FASHION_CLASS_NAMES = {
    0: 'T-shirt', 1: 'Trouser', 2: 'Pullover', 3: 'Dress', 4: 'Coat',
    5: 'Sandal',  6: 'Shirt',   7: 'Sneaker',  8: 'Bag',   9: 'Boot',
}
CIFAR_CLASS_NAMES = {
    0: 'plane', 1: 'car',  2: 'bird', 3: 'cat',  4: 'deer',
    5: 'dog',   6: 'frog', 7: 'horse', 8: 'ship', 9: 'truck',
}
MNIST_CLASS_NAMES = {i: str(i) for i in range(10)}


def set_seed(seed: int):
    """Fix all random seeds for reproducible training."""
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark     = False
    os.environ['PYTHONHASHSEED']               = str(seed)
    os.environ['CUBLAS_WORKSPACE_CONFIG']      = ':4096:8'
    if hasattr(torch, 'use_deterministic_algorithms'):
        torch.use_deterministic_algorithms(True)
    print(f"Seed fixed to {seed}")


class ResNet(nn.Module):
    """ResNet18 classifier with configurable number of output classes.

    Supports grayscale datasets (FashionMNIST, MNIST) via a custom first
    conv layer, and RGB datasets (CIFAR) via the standard ResNet18 head.
    """
    def __init__(self, n_classes: int = 10, dataset: str = 'FashionMNIST'):
        super().__init__()
        base = torchvision.models.resnet18(
            weights=torchvision.models.ResNet18_Weights.DEFAULT
        )
        if dataset in ('MNIST', 'FashionMNIST'):
            self.conv1 = nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)
            self.base  = nn.Sequential(*list(base.children())[1:-1])
        else:
            self.conv1 = None
            self.base  = nn.Sequential(*list(base.children())[:-1])
        in_features   = base.fc.in_features
        self.drop      = nn.Dropout(0.3)
        self.final     = nn.Linear(in_features, n_classes)
        self._dataset  = dataset

    def forward(self, x):
        if self._dataset in ('MNIST', 'FashionMNIST'):
            x = self.conv1(x)
        x = self.base(x)
        x = self.drop(x.view(x.size(0), -1))
        return self.final(x)


class BinarySubset(torch.utils.data.Dataset):
    """Subset of a full dataset filtered to exactly two classes, labels remapped to {0,1}."""
    def __init__(self, dataset, class_pair: list, indices):
        self.dataset = dataset
        self.indices = indices
        targets_arr  = np.array(dataset.targets)
        self.labels  = [class_pair.index(int(targets_arr[i])) for i in indices]

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, idx):
        img, _ = self.dataset[self.indices[idx]]
        return img, self.labels[idx]



# Training helpers (binary per-pair classifiers)
RESIZE_224 = torchvision.transforms.Resize(224)

# Supported dataset factories
TRAIN_DATASETS = {
    'FashionMNIST': lambda path, tf: torchvision.datasets.FashionMNIST(
        root=path, train=True,  download=False, transform=tf),
    'MNIST':        lambda path, tf: torchvision.datasets.MNIST(
        root=path, train=True,  download=False, transform=tf),
    'CIFAR':        lambda path, tf: torchvision.datasets.CIFAR10(
        root=path + 'CIFAR', train=True, download=False, transform=tf),
}
TEST_DATASETS = {
    'FashionMNIST': lambda path, tf: torchvision.datasets.FashionMNIST(
        root=path, train=False, download=False, transform=tf),
    'MNIST':        lambda path, tf: torchvision.datasets.MNIST(
        root=path, train=False, download=False, transform=tf),
    'CIFAR':        lambda path, tf: torchvision.datasets.CIFAR10(
        root=path + 'CIFAR', train=False, download=False, transform=tf),
}


def raw_transform(dataset_name: str) -> transforms_module.Compose:
    """ToTensor (+ Pad for grayscale) without any normalization."""
    if dataset_name in ('FashionMNIST', 'MNIST'):
        return transforms_module.Compose([transforms_module.ToTensor(),
                                          transforms_module.Pad(2)])
    return transforms_module.ToTensor()  # CIFAR is already 32×32


def load_full_dataset(dataset_name: str, transform, data_path: str = './data/'):
    """Return (trainset, testset) for the given dataset with the given transform."""
    trainset = TRAIN_DATASETS[dataset_name](data_path, transform)
    testset  = TEST_DATASETS[dataset_name](data_path, transform)
    # CIFAR10 stores targets as a list; normalise to a list for consistency
    if dataset_name == 'CIFAR':
        trainset.targets = list(trainset.targets)
        testset.targets  = list(testset.targets)
    return trainset, testset


def get_binary_transform(class_pair: list, dataset_name: str = 'FashionMNIST',
                           data_path: str = './data/', n_train: int = 8000):
    """Diffusion-compatible normalization for binary classifiers.

    The diffusion training pipeline applies:
        Normalize( (subset_mean,), (1,) )  -- mean centering only, std = 1.

    Binary classifiers trained with this transform see images in the same
    value range as diffusion-generated samples, so no extra preprocssing is
    needed at inference time (only Resize(224)).

    Returns:
        transform  – ready to pass to a torch Dataset
        norm_mean  – the scalar (or per-channel list) mean; save alongside model
    """
    raw, _ = load_full_dataset(dataset_name, raw_transform(dataset_name), data_path)
    tgt = np.array(raw.targets)

    # Collect a balanced subset matching the diffusion training size
    n_per = n_train // len(class_pair)
    imgs  = torch.cat([
        next(iter(DataLoader(Subset(raw, np.where(tgt == c)[0][:n_per]),
                             batch_size=n_per, shuffle=False, num_workers=0)))[0]
        for c in class_pair
    ])

    if dataset_name in ('FashionMNIST', 'MNIST'):
        mean = imgs.mean().item()
        print(f"[DiffNorm] {dataset_name} subset {class_pair}  mean={mean:.4f}  std=1.0")
        transform = transforms_module.Compose([
            transforms_module.ToTensor(), transforms_module.Pad(2),
            transforms_module.Normalize((mean,), (1.0,))
        ])
        return transform, mean
    else:  # CIFAR
        mean = imgs.mean(dim=[0, 2, 3]).tolist()
        print(f"[DiffNorm] CIFAR subset {class_pair}  "
              f"mean={[f'{m:.4f}' for m in mean]}  std=1.0")
        transform = transforms_module.Compose([
            transforms_module.ToTensor(),
            transforms_module.Normalize(mean, [1.0] * len(mean))
        ])
        return transform, mean


def load_binary_subset(class_pair: list, transform, dataset_name: str = 'FashionMNIST',
                        data_path: str = './data/'):
    """Return balanced (trainset, testset) for two classes with labels remapped to {0, 1}."""
    trainset_raw, testset_raw = load_full_dataset(dataset_name, transform, data_path)

    def make_subset(dataset, n_per_class):
        tgt     = np.array(dataset.targets)
        indices = np.concatenate([
            np.where(tgt == class_pair[0])[0][:n_per_class],
            np.where(tgt == class_pair[1])[0][:n_per_class],
        ])
        np.random.shuffle(indices)
        return BinarySubset(dataset, class_pair, indices)

    return make_subset(trainset_raw, 4000), make_subset(testset_raw, 1000)


class AugmentedDataset(torch.utils.data.Dataset):
    """Thin wrapper that applies RandomHorizontalFlip to an existing dataset."""
    flip = torchvision.transforms.RandomHorizontalFlip(p=0.5)

    def __init__(self, dataset):
        self.dataset = dataset

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        x, y = self.dataset[idx]
        return self.flip(x), y


def train_model(model, trainset, valset, epochs, lr, device, batch_size, num_workers,
                    augment: bool = True, optimizer: str = 'adamw',
                    label_smoothing: float = 0.1, weight_decay: float = 0.01):
    """Train ResNet; return model with best validation accuracy."""
    if augment:
        trainset = AugmentedDataset(trainset)
    crit  = nn.CrossEntropyLoss(label_smoothing=label_smoothing)
    optimizer_cls = torch.optim.AdamW if optimizer == 'adamw' else torch.optim.Adam
    wd = weight_decay if optimizer == 'adamw' else 0.0
    opt   = optimizer_cls([
        {'params': model.conv1.parameters() if model.conv1 is not None else [],
         'lr': lr * 0.1, 'weight_decay': wd},
        {'params': model.base.parameters(),  'lr': lr * 0.1, 'weight_decay': wd},
        {'params': model.final.parameters(), 'lr': lr,       'weight_decay': wd},
    ])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    pin   = (device == 'cuda')
    train_dl = DataLoader(trainset, batch_size=batch_size, shuffle=True,
                          num_workers=num_workers, pin_memory=pin)
    val_dl   = DataLoader(valset,   batch_size=256, shuffle=False,
                          num_workers=max(1, num_workers // 2), pin_memory=pin)

    best_correct, best_weights = -1, None
    for epoch in range(1, epochs + 1):
        model.train()
        tot_loss = tot_correct = 0
        for X, y in train_dl:
            X, y = X.to(device), y.to(device)
            X    = RESIZE_224(X)
            opt.zero_grad()
            out  = model(X)
            loss = crit(out, y)
            loss.backward()
            opt.step()
            tot_loss    += loss.item() * X.size(0)
            tot_correct += (out.argmax(1) == y).sum().item()
        model.eval()
        val_correct = 0
        with torch.no_grad():
            for X, y in val_dl:
                X, y = X.to(device), y.to(device)
                val_correct += (model(RESIZE_224(X)).argmax(1) == y).sum().item()
        print(f"  Epoch {epoch:02d}/{epochs}  "
              f"loss={tot_loss/len(trainset):.4f}  "
              f"train={tot_correct/len(trainset):.4f}  "
              f"val={val_correct/len(valset):.4f}")
        if val_correct > best_correct:
            best_correct  = val_correct
            best_weights  = deepcopy(model.state_dict())
        sched.step()
    model.load_state_dict(best_weights)
    print(f"  Best val accuracy: {best_correct/len(valset):.4f}")
    return model


def evaluate_two_class(model, testset_full, class_pair, n_classes_model, device,
                        class_names=None):
    """Evaluate the model on balanced and 3:1 / 1:3 imbalanced 2-class splits."""
    if class_names is None:
        class_names = FASHION_CLASS_NAMES
    targets = np.array(testset_full.targets)
    idx0    = np.where(targets == class_pair[0])[0]
    idx1    = np.where(targets == class_pair[1])[0]
    n_min   = min(len(idx0), len(idx1))
    splits  = [(n_min, n_min), (n_min // 3, n_min), (n_min, n_min // 3)]

    model.eval()
    name0, name1 = class_names.get(class_pair[0], str(class_pair[0])), \
                   class_names.get(class_pair[1], str(class_pair[1]))
    print(f"  {'Ratio':45s}  accuracy")
    for n0, n1 in splits:
        dl = DataLoader(Subset(testset_full, np.concatenate([idx0[:n0], idx1[:n1]])),
                        batch_size=256, shuffle=False, num_workers=0)
        correct = total = 0
        with torch.no_grad():
            for X, y in dl:
                logits = model(RESIZE_224(X.to(device))).cpu()
                if n_classes_model == 2:
                    # Binary model: remap ground-truth labels to {0, 1}
                    y = torch.tensor([class_pair.index(int(l)) for l in y])
                    preds = logits.argmax(1)
                elif n_classes_model == 10:
                    # 10-class model: subset argmax over the two target classes only
                    sub_logits = logits[:, class_pair]  # [B, 2]
                    sub_idx = sub_logits.argmax(1)      # 0 or 1
                    preds = torch.tensor([class_pair[i] for i in sub_idx.tolist()])
                else:
                    preds = logits.argmax(1)
                correct += (preds == y).sum().item()
                total   += len(y)
        print(f"  {n0}:{n1}  ({name0} vs {name1}):".ljust(47) + f" {correct/total*100:.2f}%")


def run_training(args):
    """Train a binary classifier for a class pair of any supported dataset."""
    clsf_path    = pathlib.Path('models/classifiers/')
    clsf_path.mkdir(parents=True, exist_ok=True)

    dataset_name = args.dataset
    device       = args.device or ('cuda' if torch.cuda.is_available() else 'cpu')
    batch_size   = args.batch_size
    num_workers  = args.num_workers
    epochs       = args.epochs
    lr           = args.lr
    class_pair   = sorted(args.classes)   # sort → matches notebook's sorted() path lookup
    class_names  = {'FashionMNIST': FASHION_CLASS_NAMES,
                    'MNIST': MNIST_CLASS_NAMES,
                    'CIFAR': CIFAR_CLASS_NAMES}[dataset_name]

    if args.seed is not None:
        set_seed(args.seed)

    print(f"\n[Train] dataset={dataset_name}, mode={args.mode}, device={device}")
    print(f"[Train] epochs={epochs}, lr={lr}, batch={batch_size}, workers={num_workers}")
    if args.mode == 'binary':
        print(f"[Train] classes={class_pair} "
              f"({class_names.get(class_pair[0],'?')} vs {class_names.get(class_pair[1],'?')})")

    # ------------------------------------------------------------------
    # Binary classifier  (diffusion-compatible normalization)
    #
    # The diffusion model normalises training images as:
    #     x_norm = x - subset_mean   (std = 1, no std division)
    # Generated samples are in the same x_norm space, so the binary
    # classifier must also be trained in this space.
    # ------------------------------------------------------------------
    if args.mode == 'binary':
        cls_tag   = 'c' + '_'.join(str(c) for c in class_pair)
        save_path = clsf_path / f'ResNet18_{dataset_name}_{cls_tag}'
        norm_path = clsf_path / f'ResNet18_{dataset_name}_{cls_tag}_norm.pt'

        print("\n" + "=" * 60)
        print(f"Binary classifier — {dataset_name}: "
              f"{class_names[class_pair[0]]} ({class_pair[0]}) vs "
              f"{class_names[class_pair[1]]} ({class_pair[1]})")
        print("=" * 60)

        bin_tf, norm_mean = get_binary_transform(class_pair, dataset_name)
        _, testset_eval   = load_full_dataset(dataset_name, bin_tf)

        model = ResNet(n_classes=2, dataset=dataset_name).to(device)
        if args.eval_only:
            model.load_state_dict(torch.load(save_path, map_location=device, weights_only=True))
            print(f"Loaded from {save_path}")
        else:
            trainset_bin, _ = load_binary_subset(class_pair, bin_tf, dataset_name)
            val_n = int(len(trainset_bin) * 0.1)
            train_s, val_s = random_split(trainset_bin, [len(trainset_bin) - val_n, val_n])
            model = train_model(model, train_s, val_s, epochs, lr,
                                    device, batch_size, num_workers,
                                    augment=not args.no_augment,
                                    optimizer=args.optimizer,
                                    label_smoothing=args.label_smoothing,
                                    weight_decay=args.weight_decay)
            torch.save(model.state_dict(), save_path)
            torch.save({'mean': norm_mean, 'std': 1.0,
                        'class_pair': class_pair, 'dataset': dataset_name}, norm_path)
            print(f"Saved → {save_path}")
            # norm_mean is a scalar for grayscale datasets and a per-channel list for CIFAR
            mean_str = (f"{norm_mean:.4f}" if isinstance(norm_mean, (int, float))
                         else '[' + ', '.join(f"{m:.4f}" for m in norm_mean) + ']')
            print(f"Saved norm → {norm_path}  (mean={mean_str}  std=1.0)")

        print(f"\n[Binary {cls_tag}] Balanced / imbalanced split accuracy:")
        evaluate_two_class(model, testset_eval, class_pair,
                            n_classes_model=2, device=device, class_names=class_names)



# Argument parser
def parse_args():
    """Parse command-line arguments for training classifiers."""
    p = argparse.ArgumentParser(
        description='Train classifiers for diffusion model analysis.',
        formatter_class=argparse.RawTextHelpFormatter,
    )
    p.add_argument('--mode', choices=['binary'], default='binary',
                   help='binary: binary classifier for --classes pair, diffusion-space normalization')
    p.add_argument('--classes', type=int, nargs=2, default=[7, 8],
                   help='Class pair for binary mode  (default: 7=Sneaker, 8=Bag)')
    p.add_argument('--eval_only', action='store_true',
                   help='Skip training; load saved model and evaluate only')
    p.add_argument('--no_augment', action='store_true',
                   help='Disable random horizontal-flip augmentation during training')
    p.add_argument('--optimizer', choices=['adam', 'adamw'], default='adamw',
                   help='Optimizer: adamw (default, with weight decay) or adam (old behaviour)')
    p.add_argument('--label_smoothing', type=float, default=0.1,
                   help='Label smoothing epsilon for CrossEntropyLoss (0=disabled, default=0.1)')
    p.add_argument('--weight_decay', type=float, default=0.01,
                   help='Weight decay used with AdamW (ignored for adam, default=0.01)')
    p.add_argument('--seed', type=int, default=None,
                   help='Random seed for reproducibility (default: no fixed seed)')
    p.add_argument('--dataset', type=str, default='FashionMNIST',
                   choices=['FashionMNIST', 'MNIST', 'CIFAR'],
                   help='Dataset  (default: FashionMNIST)')
    p.add_argument('--epochs',      type=int,   default=15)
    p.add_argument('--lr',          type=float, default=1e-4)
    p.add_argument('--batch_size',  type=int,   default=64)
    p.add_argument('--num_workers', type=int,   default=4)
    p.add_argument('--device',      type=str,   default=None,
                   help='Device override  (default: auto-detect cuda/cpu)')
    return p.parse_args()


if __name__ == '__main__':
    run_training(parse_args())

