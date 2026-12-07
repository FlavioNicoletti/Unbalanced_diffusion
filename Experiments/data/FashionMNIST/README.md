# Fashion-MNIST data

The Fashion-MNIST training data is NOT included.
So before running scripts, place the data in this folder with the following structure:

```
data/FashionMNIST/
└── raw/
    ├── train-images-idx3-ubyte
    ├── train-labels-idx1-ubyte
    ├── t10k-images-idx3-ubyte
    └── t10k-labels-idx1-ubyte
```

## Obtaining the data

The easiest way is to let torchvision download it:

```python
import torchvision
torchvision.datasets.FashionMNIST(root='data', train=True, download=True)
```

This downloads the 4 `.gz` archives (about 30 MB in total) from https://github.com/zalandoresearch/fashion-mnist into `data/FashionMNIST/raw/` and unpacks them there. Feel free to delete the `.gz` files afterwards.
