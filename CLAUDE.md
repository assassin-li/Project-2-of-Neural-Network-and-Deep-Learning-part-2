# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

A PyTorch project implementing VGG-A variants for CIFAR-10 classification, with a focus on training loss landscape visualization. This is a student/research codebase with several incomplete implementation blocks marked by `## --------------------` comments.

## Running the Code

There is no build system, test suite, or dependency manifest. Run scripts directly with Python:

```bash
# Main training script (produces loss landscape data)
python VGG_Loss_Landscape.py

# Inspect model parameter counts
python models/vgg.py

# Test data loader and visualize a sample
python data/loaders.py
```

## Code Architecture

- **`models/vgg.py`** — Contains `VGG_A`, `VGG_A_Light`, and `VGG_A_Dropout`. `VGG_A_BatchNorm` is referenced in `VGG_Loss_Landscape.py` but **not yet implemented** here. The models expect 32x32x3 inputs (CIFAR-10) and use a custom `init_weights_` from `utils.nn`.
- **`data/loaders.py`** — `get_cifar_loader()` returns a `DataLoader` for CIFAR-10 with `ToTensor` + normalization (mean=0.5, std=0.5). Data is downloaded automatically to `./data/` or `../data/`.
- **`utils/nn.py`** — Xavier normal weight initialization for `Conv2d`, `BatchNorm*`, and `Linear` layers.
- **`VGG_Loss_Landscape.py`** — Main training loop. It records per-step losses and gradients across epochs, then plots training curves. Contains many unfilled `pass` blocks and placeholder comments where implementation is expected.

## Important Details

- **GPU device**: Hardcoded to `cuda:3` in `VGG_Loss_Landscape.py`. Change `torch.device("cuda:3" ...)` if that device is unavailable.
- **Matplotlib backend**: Scripts use `mpl.use('Agg')` for non-interactive rendering.
- **Expected directory structure**: The script assumes `reports/figures` and `reports/models` exist in the parent directory (`../reports/...`). `loss_save_path` and `grad_save_path` are empty strings by default, so `np.savetxt` calls will fail unless paths are set or directories are created.
- **Import path discrepancy**: `models/vgg.py` imports `init_weights_` from `codes_for_pj.utils.nn`, but the actual file is at `utils/nn.py`. You may need to fix this import to run the model file standalone.
- **CIFAR-10 data**: Already downloaded at `../data/` and `./data/`.
