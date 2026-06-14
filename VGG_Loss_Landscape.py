import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from torch import nn
import numpy as np
import torch
import os
import random
from tqdm import tqdm as tqdm
from IPython import display

from models.vgg import VGG_A
from models.vgg import VGG_A_BatchNorm # you need to implement this network
from data.loaders import get_cifar_loader

# ## Constants (parameters) initialization
device_id = [0,1,2,3]
num_workers = 4
batch_size = 128

# add our package dir to path
home_path = os.getcwd()
figures_path = os.path.join(home_path, 'reports', 'figures')
models_path = os.path.join(home_path, 'reports', 'models')


if __name__ == '__main__':
    # Make sure you are using the right device.
    device_id = device_id
    os.environ["CUDA_DEVICE_ORDER"]="PCI_BUS_ID"
    device = torch.device("cuda:{}".format(0) if torch.cuda.is_available() else "cpu")
    print(device)
    if torch.cuda.is_available():
        print(torch.cuda.get_device_name(0))

    # Initialize your data loader and
    # make sure that dataloader works
    # as expected by observing one
    # sample from it.
    train_loader = get_cifar_loader(train=True)
    val_loader = get_cifar_loader(train=False)
    for X,y in train_loader:
        ## --------------------
        # Add code as needed
        #
        #
        #
        #
        ## --------------------
        break



# This function is used to calculate the accuracy of model classification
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

# Set a random seed to ensure reproducible results
def set_random_seeds(seed_value=0, device='cpu'):
    np.random.seed(seed_value)
    torch.manual_seed(seed_value)
    random.seed(seed_value)
    if device != 'cpu': 
        torch.cuda.manual_seed(seed_value)
        torch.cuda.manual_seed_all(seed_value)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


# We use this function to complete the entire
# training process. In order to plot the loss landscape,
# you need to record the loss value of each step.
# Of course, as before, you can test your model
# after drawing a training round and save the curve
# to observe the training
def train(model, optimizer, criterion, train_loader, val_loader, scheduler=None, epochs_n=100, best_model_path=None):
    model.to(device)
    learning_curve = [np.nan] * epochs_n
    train_accuracy_curve = [np.nan] * epochs_n
    val_accuracy_curve = [np.nan] * epochs_n
    max_val_accuracy = 0
    max_val_accuracy_epoch = 0

    batches_n = len(train_loader)
    losses_list = []
    grads = []
    for epoch in tqdm(range(epochs_n), unit='epoch'):
        if scheduler is not None:
            scheduler.step()
        model.train()

        loss_list = []  # use this to record the loss value of each step
        grad = []  # use this to record the loss gradient of each step
        learning_curve[epoch] = 0  # maintain this to plot the training curve

        for data in train_loader:
            x, y = data
            x = x.to(device)
            y = y.to(device)
            optimizer.zero_grad()
            prediction = model(x)
            loss = criterion(prediction, y)
            loss_list.append(loss.item())
            learning_curve[epoch] += loss.item()

            loss.backward()
            # record gradient norm of the last classifier layer
            if model.classifier[4].weight.grad is not None:
                g = model.classifier[4].weight.grad.clone().detach().cpu().numpy().flatten()
                grad.append(np.linalg.norm(g))
            optimizer.step()

        losses_list.append(loss_list)
        grads.append(grad)

        # compute accuracy
        train_acc = get_accuracy(model, train_loader, device)
        val_acc = get_accuracy(model, val_loader, device)
        train_accuracy_curve[epoch] = train_acc
        val_accuracy_curve[epoch] = val_acc
        if val_acc > max_val_accuracy:
            max_val_accuracy = val_acc
            max_val_accuracy_epoch = epoch
            if best_model_path is not None:
                torch.save(model.state_dict(), best_model_path)

        learning_curve[epoch] /= batches_n

        try:
            display.clear_output(wait=True)
        except Exception:
            pass
        f, axes = plt.subplots(1, 2, figsize=(15, 3))

        axes[0].plot(learning_curve, label='train loss')
        axes[0].set_title('Training Loss')
        axes[0].set_xlabel('Epoch')
        axes[0].set_ylabel('Loss')
        axes[0].legend()

        axes[1].plot(train_accuracy_curve, label='train acc')
        axes[1].plot(val_accuracy_curve, label='val acc')
        axes[1].set_title('Accuracy')
        axes[1].set_xlabel('Epoch')
        axes[1].set_ylabel('Accuracy')
        axes[1].legend()

        plt.tight_layout()
        plt.savefig(os.path.join(figures_path, 'training_curves.png'))
        plt.close()

    return losses_list, grads, learning_curve, train_accuracy_curve, val_accuracy_curve, max_val_accuracy, max_val_accuracy_epoch


if __name__ == '__main__':
    # Train your model
    # feel free to modify
    epo = 10

    # create output directories
    os.makedirs(figures_path, exist_ok=True)
    os.makedirs(models_path, exist_ok=True)
    loss_save_path = figures_path
    grad_save_path = figures_path


    def run_experiment(model_cls, lrs, epochs_n=20, seed=2020):
        """Train models with different learning rates and collect per-step losses."""
        all_losses = []
        for lr in lrs:
            set_random_seeds(seed_value=seed, device=device)
            model = model_cls()
            optimizer = torch.optim.Adam(model.parameters(), lr=lr)
            criterion = nn.CrossEntropyLoss()
            losses_list, grads, learning_curve, train_acc_curve, val_acc_curve, max_val_acc, max_val_epoch = train(
                model, optimizer, criterion, train_loader, val_loader, epochs_n=epochs_n
            )
            # flatten per-step losses across epochs
            flat_losses = [loss for epoch_losses in losses_list for loss in epoch_losses]
            all_losses.append(flat_losses)
            print(f"{model_cls.__name__} lr={lr}: best val acc={max_val_acc:.4f} at epoch {max_val_epoch}")
        return all_losses


    learning_rates = [1e-4, 2e-3]

    # Run for VGG-A (without BN)
    print("Training VGG-A ...")
    losses_vgg = run_experiment(VGG_A, learning_rates, epochs_n=epo, seed=2020)

    # Run for VGG-A-BN
    print("Training VGG-A-BN ...")
    losses_vgg_bn = run_experiment(VGG_A_BatchNorm, learning_rates, epochs_n=epo, seed=2020)


    def compute_min_max_curves(all_losses):
        """Given list of per-step loss trajectories, compute min and max curves."""
        min_len = min(len(run) for run in all_losses)
        min_curve = [min(run[i] for run in all_losses) for i in range(min_len)]
        max_curve = [max(run[i] for run in all_losses) for i in range(min_len)]
        return min_curve, max_curve


    min_curve, max_curve = compute_min_max_curves(losses_vgg)
    min_curve_bn, max_curve_bn = compute_min_max_curves(losses_vgg_bn)

    # Save curves
    np.savetxt(os.path.join(loss_save_path, 'loss_min_vgg.txt'), min_curve, fmt='%.6f')
    np.savetxt(os.path.join(loss_save_path, 'loss_max_vgg.txt'), max_curve, fmt='%.6f')
    np.savetxt(os.path.join(loss_save_path, 'loss_min_vgg_bn.txt'), min_curve_bn, fmt='%.6f')
    np.savetxt(os.path.join(loss_save_path, 'loss_max_vgg_bn.txt'), max_curve_bn, fmt='%.6f')

    # Plot
    def plot_loss_landscape(min_curve, max_curve, min_curve_bn, max_curve_bn, save_path):
        plt.figure(figsize=(10, 6))
        steps = range(len(min_curve))
        plt.fill_between(steps, min_curve, max_curve, alpha=0.5, label='VGG-A')
        plt.fill_between(steps, min_curve_bn, max_curve_bn, alpha=0.5, label='VGG-A-BN')
        plt.xlabel('Training Step')
        plt.ylabel('Loss')
        plt.title('Loss Landscape: VGG-A vs VGG-A-BN')
        plt.legend()
        plt.savefig(os.path.join(save_path, 'loss_landscape.png'))
        plt.close()

    plot_loss_landscape(min_curve, max_curve, min_curve_bn, max_curve_bn, figures_path)
    print("Done. Figures saved to", figures_path)