import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from torch import nn
import numpy as np
import torch
import os
import random
from tqdm import tqdm

from models.vgg import VGG_A, VGG_A_BatchNorm
from data.loaders import get_cifar_loader

# ## Constants (parameters) initialization
device_id = [0, 1, 2, 3]
num_workers = 4
batch_size = 128

home_path = os.getcwd()
figures_path = os.path.join(home_path, 'reports', 'figures')
models_path = os.path.join(home_path, 'reports', 'models')


if __name__ == '__main__':
    os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    device = torch.device("cuda:{}".format(0) if torch.cuda.is_available() else "cpu")
    print(device)
    if torch.cuda.is_available():
        print(torch.cuda.get_device_name(0))

    # create output directories
    os.makedirs(figures_path, exist_ok=True)
    os.makedirs(models_path, exist_ok=True)

    # Initialize data loader
    train_loader = get_cifar_loader(train=True)
    val_loader = get_cifar_loader(train=False)


def get_accuracy(model, loader, device):
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for x, y in loader:
            x = x.to(device)
            y = y.to(device)
            prediction = model(x)
            preds = prediction.argmax(dim=1)
            correct += (preds == y).sum().item()
            total += y.size(0)
    return correct / total


def set_random_seeds(seed_value=0, device='cpu'):
    np.random.seed(seed_value)
    torch.manual_seed(seed_value)
    random.seed(seed_value)
    if device != 'cpu':
        torch.cuda.manual_seed(seed_value)
        torch.cuda.manual_seed_all(seed_value)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def train_model(model, optimizer, criterion, train_loader, val_loader, epochs_n=20):
    model.to(device)
    train_losses = []
    train_accs = []
    val_accs = []

    for epoch in tqdm(range(epochs_n), unit='epoch'):
        model.train()
        epoch_loss = 0
        for data in train_loader:
            x, y = data
            x = x.to(device)
            y = y.to(device)
            optimizer.zero_grad()
            prediction = model(x)
            loss = criterion(prediction, y)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()

        epoch_loss /= len(train_loader)
        train_acc = get_accuracy(model, train_loader, device)
        val_acc = get_accuracy(model, val_loader, device)

        train_losses.append(epoch_loss)
        train_accs.append(train_acc)
        val_accs.append(val_acc)

        print(f"Epoch {epoch + 1}/{epochs_n}: loss={epoch_loss:.4f}, train_acc={train_acc:.4f}, val_acc={val_acc:.4f}")

    return train_losses, train_accs, val_accs


if __name__ == '__main__':
    # Train settings
    epo = 20
    lr = 1e-3
    seed = 2020

    # Train VGG-A (without BN)
    print("\n=== Training VGG-A (without BN) ===")
    set_random_seeds(seed_value=seed, device=device)
    model_vgg = VGG_A()
    optimizer = torch.optim.Adam(model_vgg.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()
    losses_vgg, train_acc_vgg, val_acc_vgg = train_model(
        model_vgg, optimizer, criterion, train_loader, val_loader, epochs_n=epo
    )

    # Train VGG-A-BN
    print("\n=== Training VGG-A-BN ===")
    set_random_seeds(seed_value=seed, device=device)
    model_vgg_bn = VGG_A_BatchNorm()
    optimizer = torch.optim.Adam(model_vgg_bn.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()
    losses_bn, train_acc_bn, val_acc_bn = train_model(
        model_vgg_bn, optimizer, criterion, train_loader, val_loader, epochs_n=epo
    )

    # Plot comparison
    fig, axes = plt.subplots(1, 2, figsize=(15, 5))

    axes[0].plot(losses_vgg, label='VGG-A', linewidth=2)
    axes[0].plot(losses_bn, label='VGG-A-BN', linewidth=2)
    axes[0].set_title('Training Loss Comparison')
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Loss')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(val_acc_vgg, label='VGG-A', linewidth=2)
    axes[1].plot(val_acc_bn, label='VGG-A-BN', linewidth=2)
    axes[1].set_title('Validation Accuracy Comparison')
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('Accuracy')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(figures_path, 'VGG_BN_comparison.png'))
    plt.close()

    # Save results
    np.savetxt(os.path.join(figures_path, 'loss_vgg.txt'), losses_vgg, fmt='%.6f')
    np.savetxt(os.path.join(figures_path, 'loss_vgg_bn.txt'), losses_bn, fmt='%.6f')
    np.savetxt(os.path.join(figures_path, 'val_acc_vgg.txt'), val_acc_vgg, fmt='%.6f')
    np.savetxt(os.path.join(figures_path, 'val_acc_vgg_bn.txt'), val_acc_bn, fmt='%.6f')

    print("\n=== Final Results ===")
    print(f"VGG-A    : final val_acc={val_acc_vgg[-1]:.4f}, best val_acc={max(val_acc_vgg):.4f}")
    print(f"VGG-A-BN : final val_acc={val_acc_bn[-1]:.4f}, best val_acc={max(val_acc_bn):.4f}")
    print(f"Comparison figure saved to: {os.path.join(figures_path, 'VGG_BN_comparison.png')}")
