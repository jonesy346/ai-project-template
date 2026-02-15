import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from tqdm import tqdm
import numpy as np
import random
import math
import json
import os
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend (no display needed)
import matplotlib.pyplot as plt

# Seeds for reproducibility across multiple runs
SEEDS = [42, 123, 456, 789, 2026]

# TODOs:
# Use validation dataset for discovering which model to evaluate on test set (and report in results)
# Implement baseline evaluation to compare with finetuned result
# Use multiple seeds and calculate variance across the seeds


def set_seed(seed):
    """
    Set random seeds for reproducibility across all libraries.

    This ensures that:
    - Python's random module uses the seed
    - NumPy's random operations use the seed
    - PyTorch CPU operations use the seed
    - PyTorch CUDA operations use the seed
    - DataLoader worker processes use deterministic behavior

    Args:
        seed (int): Random seed value
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)  # For multi-GPU setups

    # Make PyTorch operations deterministic (may impact performance)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    # Set seed for DataLoader workers
    def seed_worker(worker_id):
        worker_seed = seed + worker_id
        np.random.seed(worker_seed)
        random.seed(worker_seed)

    return seed_worker


def compute_random_baseline(num_classes):
    """
    Compute the theoretical random guess baseline for classification.

    For a uniform random guess over num_classes:
    - Expected accuracy: 1 / num_classes
    - Expected loss: -log(1 / num_classes) = log(num_classes)

    These are fixed theoretical values, independent of any seed.

    Args:
        num_classes (int): Number of classes in the classification task

    Returns:
        dict with 'accuracy' (%) and 'loss' (cross-entropy)
    """
    accuracy = 100.0 / num_classes
    loss = math.log(num_classes)
    return {"accuracy": accuracy, "loss": loss}


def compute_seed_statistics(all_results):
    """
    Compute mean and std of metrics across seeds, per epoch.

    Args:
        all_results (dict): Results keyed by seed, each containing 'epochs' list.

    Returns:
        dict with per-epoch mean and std for each metric, plus final-epoch stats.
    """
    num_epochs = len(next(iter(all_results.values()))["epochs"])
    metrics = ["train_loss", "train_acc", "test_loss", "test_acc"]

    per_epoch = {metric: {"mean": [], "std": []} for metric in metrics}

    for epoch_idx in range(num_epochs):
        for metric in metrics:
            values = [result["epochs"][epoch_idx][metric] for result in all_results.values()]
            per_epoch[metric]["mean"].append(np.mean(values))
            per_epoch[metric]["std"].append(np.std(values))

    # Final epoch summary
    final = {}
    for metric in metrics:
        final[metric] = {
            "mean": per_epoch[metric]["mean"][-1],
            "std": per_epoch[metric]["std"][-1]
        }

    return {"per_epoch": per_epoch, "final": final}


def plot_training_curves(all_results, baseline, stats, save_dir="results", enabled=True):
    """
    Plot training curves with mean line and std shading across seeds.
    Saves plots as PNG files.

    Args:
        all_results (dict): Results keyed by seed.
        baseline (dict): Random baseline with 'accuracy' and 'loss'.
        stats (dict): Output from compute_seed_statistics().
        save_dir (str): Directory to save plot images.
        enabled (bool): If False, skip plotting entirely.
    """
    if not enabled:
        print("Plotting disabled, skipping.")
        return

    os.makedirs(save_dir, exist_ok=True)
    per_epoch = stats["per_epoch"]
    epochs = list(range(1, len(per_epoch["train_loss"]["mean"]) + 1))

    # Plot 1: Loss curves
    fig, ax = plt.subplots(figsize=(8, 5))

    # Train loss (mean + std band)
    train_mean = np.array(per_epoch["train_loss"]["mean"])
    train_std = np.array(per_epoch["train_loss"]["std"])
    ax.plot(epochs, train_mean, label="Train Loss (mean)", color="blue")
    ax.fill_between(epochs, train_mean - train_std, train_mean + train_std, alpha=0.2, color="blue")

    # Test loss (mean + std band)
    test_mean = np.array(per_epoch["test_loss"]["mean"])
    test_std = np.array(per_epoch["test_loss"]["std"])
    ax.plot(epochs, test_mean, label="Test Loss (mean)", color="orange")
    ax.fill_between(epochs, test_mean - test_std, test_mean + test_std, alpha=0.2, color="orange")

    # Random baseline
    ax.axhline(y=baseline["loss"], color="red", linestyle="--", label=f"Random Baseline ({baseline['loss']:.2f})")

    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.set_title("Training & Test Loss Across Seeds")
    ax.legend()
    ax.grid(True, alpha=0.3)

    loss_path = os.path.join(save_dir, "loss_curves.png")
    fig.savefig(loss_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Loss plot saved to {loss_path}")

    # Plot 2: Accuracy curves
    fig, ax = plt.subplots(figsize=(8, 5))

    # Train accuracy (mean + std band)
    train_mean = np.array(per_epoch["train_acc"]["mean"])
    train_std = np.array(per_epoch["train_acc"]["std"])
    ax.plot(epochs, train_mean, label="Train Acc (mean)", color="blue")
    ax.fill_between(epochs, train_mean - train_std, train_mean + train_std, alpha=0.2, color="blue")

    # Test accuracy (mean + std band)
    test_mean = np.array(per_epoch["test_acc"]["mean"])
    test_std = np.array(per_epoch["test_acc"]["std"])
    ax.plot(epochs, test_mean, label="Test Acc (mean)", color="orange")
    ax.fill_between(epochs, test_mean - test_std, test_mean + test_std, alpha=0.2, color="orange")

    # Random baseline
    ax.axhline(y=baseline["accuracy"], color="red", linestyle="--", label=f"Random Baseline ({baseline['accuracy']:.1f}%)")

    ax.set_xlabel("Epoch")
    ax.set_ylabel("Accuracy (%)")
    ax.set_title("Training & Test Accuracy Across Seeds")
    ax.legend()
    ax.grid(True, alpha=0.3)

    acc_path = os.path.join(save_dir, "accuracy_curves.png")
    fig.savefig(acc_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Accuracy plot saved to {acc_path}")


def print_summary(all_results, baseline):
    """
    Print a summary table comparing baselines vs trained results across seeds,
    including delta metrics showing improvement over baselines.

    Args:
        all_results (dict): Results keyed by seed, each containing
            'untrained' and 'epochs' metrics.
        baseline (dict): Random baseline with 'accuracy' and 'loss'.
    """
    # Collect final test metrics across seeds
    final_test_accs = []
    final_test_losses = []
    untrained_accs = []
    untrained_losses = []

    for seed, result in all_results.items():
        untrained_accs.append(result["untrained"]["test_acc"])
        untrained_losses.append(result["untrained"]["test_loss"])
        final_epoch = result["epochs"][-1]
        final_test_accs.append(final_epoch["test_acc"])
        final_test_losses.append(final_epoch["test_loss"])

    trained_loss_mean = np.mean(final_test_losses)
    trained_loss_std = np.std(final_test_losses)
    trained_acc_mean = np.mean(final_test_accs)
    trained_acc_std = np.std(final_test_accs)
    untrained_loss_mean = np.mean(untrained_losses)
    untrained_acc_mean = np.mean(untrained_accs)

    print("\n" + "=" * 70)
    print("SUMMARY")
    print("=" * 70)
    print(f"{'':>25} {'Loss':>12} {'Accuracy':>12}")
    print("-" * 50)
    print(f"{'Random Baseline':>25} {baseline['loss']:>12.4f} {baseline['accuracy']:>11.2f}%")
    print(f"{'Untrained Model (avg)':>25} {untrained_loss_mean:>12.4f} {untrained_acc_mean:>11.2f}%")
    print(f"{'Trained Model (mean)':>25} {trained_loss_mean:>12.4f} {trained_acc_mean:>11.2f}%")
    print(f"{'Trained Model (std)':>25} {trained_loss_std:>12.4f} {trained_acc_std:>11.2f}%")
    print("-" * 50)

    # Delta metrics
    delta_loss_vs_random = baseline["loss"] - trained_loss_mean
    delta_acc_vs_random = trained_acc_mean - baseline["accuracy"]
    delta_loss_vs_untrained = untrained_loss_mean - trained_loss_mean
    delta_acc_vs_untrained = trained_acc_mean - untrained_acc_mean

    print(f"\n{'DELTAS (improvement)':>25} {'Loss':>12} {'Accuracy':>12}")
    print("-" * 50)
    print(f"{'vs Random Baseline':>25} {delta_loss_vs_random:>+12.4f} {delta_acc_vs_random:>+11.2f}%")
    print(f"{'vs Untrained Model':>25} {delta_loss_vs_untrained:>+12.4f} {delta_acc_vs_untrained:>+11.2f}%")
    print("-" * 50)

    # Per-seed breakdown
    print(f"\nPer-seed final test accuracy:")
    for seed, result in all_results.items():
        final_acc = result["epochs"][-1]["test_acc"]
        print(f"  Seed {seed:>5}: {final_acc:.2f}%")
    print()


def save_results(all_results, baseline, hyperparams, path="results/mnist_mlp_results.json"):
    """
    Save all experiment results to a JSON file.

    Args:
        all_results (dict): Results keyed by seed.
        baseline (dict): Random baseline metrics.
        hyperparams (dict): Hyperparameters used for the experiment.
        path (str): File path to save the JSON.
    """
    os.makedirs(os.path.dirname(path), exist_ok=True)

    output = {
        "hyperparams": hyperparams,
        "baseline": baseline,
        "seeds": {str(k): v for k, v in all_results.items()}
    }

    with open(path, "w") as f:
        json.dump(output, f, indent=2)

    print(f"Results saved to {path}")


class TinyMLP(nn.Module):
    """Simple MLP for MNIST classification."""

    def __init__(self, input_size=784, hidden_size=128, num_classes=10):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(input_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, num_classes)
        )

    def forward(self, x):
        # Flatten the input images
        x = x.view(x.size(0), -1)
        return self.network(x)


def train_epoch(model, dataloader, criterion, optimizer, device):
    """Train for one epoch."""
    model.train()
    total_loss = 0
    correct = 0
    total = 0

    for images, labels in tqdm(dataloader, desc="Training"):
        images, labels = images.to(device), labels.to(device)

        # Forward pass
        outputs = model(images)
        loss = criterion(outputs, labels)

        # Backward pass
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        # Track metrics
        total_loss += loss.item()
        _, predicted = outputs.max(1)
        total += labels.size(0)
        correct += predicted.eq(labels).sum().item()

    avg_loss = total_loss / len(dataloader)
    accuracy = 100. * correct / total
    return avg_loss, accuracy


def evaluate(model, dataloader, criterion, device):
    """Evaluate the model."""
    model.eval()
    total_loss = 0
    correct = 0
    total = 0

    with torch.no_grad():
        for images, labels in tqdm(dataloader, desc="Evaluating"):
            images, labels = images.to(device), labels.to(device)

            outputs = model(images)
            loss = criterion(outputs, labels)

            total_loss += loss.item()
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()

    avg_loss = total_loss / len(dataloader)
    accuracy = 100. * correct / total
    return avg_loss, accuracy


def main():
    # Hyperparameters
    batch_size = 64
    learning_rate = 0.001
    num_epochs = 5
    hidden_size = 128

    # Device configuration
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}\n")

    # Data transforms
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))  # MNIST mean and std
    ])

    # Load datasets (only once, outside seed loop)
    train_dataset = datasets.MNIST(
        root='./data',
        train=True,
        download=True,
        transform=transform
    )

    test_dataset = datasets.MNIST(
        root='./data',
        train=False,
        download=True,
        transform=transform
    )

    # Random guess baseline (printed once, before seed loop)
    num_classes = 10
    baseline = compute_random_baseline(num_classes)
    print(f"Random Baseline ({num_classes} classes): Loss: {baseline['loss']:.4f} | Acc: {baseline['accuracy']:.2f}%\n")

    hyperparams = {
        "batch_size": batch_size,
        "learning_rate": learning_rate,
        "num_epochs": num_epochs,
        "hidden_size": hidden_size,
        "seeds": SEEDS
    }

    # Collect results across all seeds
    all_results = {}

    # Iterate over all seeds
    for seed in SEEDS:
        print("=" * 70)
        print(f"Training with seed: {seed}")
        print("=" * 70)

        # Set all random seeds for reproducibility
        seed_worker = set_seed(seed)

        # Create dataloaders with seed
        train_loader = DataLoader(
            train_dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=2,
            worker_init_fn=seed_worker,
            generator=torch.Generator().manual_seed(seed)
        )

        test_loader = DataLoader(
            test_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=2
        )

        # Initialize model, loss, and optimizer (fresh for each seed)
        model = TinyMLP(hidden_size=hidden_size).to(device)
        criterion = nn.CrossEntropyLoss()
        optimizer = optim.Adam(model.parameters(), lr=learning_rate)

        print(f"\nModel: {model}")
        print(f"Total parameters: {sum(p.numel() for p in model.parameters()):,}\n")

        # Untrained model baseline (random weights, before any training)
        untrained_loss, untrained_acc = evaluate(model, test_loader, criterion, device)
        print(f"Untrained Model:  Loss: {untrained_loss:.4f} | Acc: {untrained_acc:.2f}%\n")

        seed_results = {
            "untrained": {"test_loss": untrained_loss, "test_acc": untrained_acc},
            "epochs": []
        }

        # Training loop over epochs
        # Notes from Nile: evaluating on test accuracy each epoch, leads to train-test leakage/contamination, should evaluate on validation set instead
        for epoch in range(num_epochs):
            print(f"Epoch {epoch + 1}/{num_epochs}")

            train_loss, train_acc = train_epoch(model, train_loader, criterion, optimizer, device)
            test_loss, test_acc = evaluate(model, test_loader, criterion, device)

            print(f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.2f}%")
            print(f"Test Loss: {test_loss:.4f} | Test Acc: {test_acc:.2f}%\n")

            seed_results["epochs"].append({
                "epoch": epoch + 1,
                "train_loss": train_loss,
                "train_acc": train_acc,
                "test_loss": test_loss,
                "test_acc": test_acc
            })

        all_results[seed] = seed_results

        # Save the model for this seed
        torch.save(model.state_dict(), f'checkpoints/mnist_mlp_seed_{seed}.pth')
        print(f"Model saved to checkpoints/mnist_mlp_seed_{seed}.pth\n")

    # Compute statistics across seeds
    stats = compute_seed_statistics(all_results)

    # Print summary with delta metrics
    print_summary(all_results, baseline)

    # Plot training curves (set enabled=False to skip)
    plot_training_curves(all_results, baseline, stats, save_dir="results", enabled=True)

    # Save results to JSON
    save_results(all_results, baseline, hyperparams)


if __name__ == '__main__':
    main()
