# CIFAR-10 data

The CIFAR-10 is NOT included in this repository.
So before running scripts, place the data in this folder with the following structure:

```
data/CIFAR/
└── cifar-10-batches-py/
    ├── batches.meta
    ├── data_batch_1
    ├── data_batch_2
    ├── data_batch_3
    ├── data_batch_4
    ├── data_batch_5
    └── test_batch
```

## Obtaining the data

The easiest way is to let torchvision download it:

```python
import torchvision
torchvision.datasets.CIFAR10(root='data/CIFAR', train=True, download=True)
```

You can find sample usages of the codes from our scripts, too.

This downloads `cifar-10-python.tar.gz` (about 163 MB) from https://www.cs.toronto.edu/~kriz/cifar.html and extracts it to `data/CIFAR/cifar-10-batches-py/`. Feel free to delete the `.tar.gz` file afterwards.
