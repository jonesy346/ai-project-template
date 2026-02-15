import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from tqdm import tqdm
import math
import json
import os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# TODOs:
# Use validation dataset for discovering which model to evaluate on test set (and report in results)
# Implement baseline evaluation to compare with finetuned result
# Use multiple seeds and calculate variance across the seeds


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


def save_results(results, baseline, hyperparams, path="results/mnist_mlp_single_run.json"):
    """
    Save experiment results to a JSON file.

    Args:
        results (dict): Results containing 'untrained' and 'epochs' metrics.
        baseline (dict): Random baseline metrics.
        hyperparams (dict): Hyperparameters used for the experiment.
        path (str): File path to save the JSON.
    """
    os.makedirs(os.path.dirname(path), exist_ok=True)

    output = {
        "hyperparams": hyperparams,
        "baseline": baseline,
        "results": results
    }

    with open(path, "w") as f:
        json.dump(output, f, indent=2)

    print(f"Results saved to {path}")


def plot_training_curves(results, baseline, save_dir="results", enabled=True):
    """
    Plot training curves for a single run. Saves plots as PNG files.

    Args:
        results (dict): Results containing 'epochs' list with per-epoch metrics.
        baseline (dict): Random baseline with 'accuracy' and 'loss'.
        save_dir (str): Directory to save plot images.
        enabled (bool): If False, skip plotting entirely.
    """
    if not enabled:
        print("Plotting disabled, skipping.")
        return

    os.makedirs(save_dir, exist_ok=True)
    epochs = [e["epoch"] for e in results["epochs"]]
    train_losses = [e["train_loss"] for e in results["epochs"]]
    test_losses = [e["test_loss"] for e in results["epochs"]]
    train_accs = [e["train_acc"] for e in results["epochs"]]
    test_accs = [e["test_acc"] for e in results["epochs"]]

    # Plot 1: Loss curves
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(epochs, train_losses, label="Train Loss", color="blue", marker="o")
    ax.plot(epochs, test_losses, label="Test Loss", color="orange", marker="o")
    ax.axhline(y=baseline["loss"], color="red", linestyle="--", label=f"Random Baseline ({baseline['loss']:.2f})")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.set_title("Training & Test Loss")
    ax.legend()
    ax.grid(True, alpha=0.3)
    loss_path = os.path.join(save_dir, "loss_curves_single.png")
    fig.savefig(loss_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Loss plot saved to {loss_path}")

    # Plot 2: Accuracy curves
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(epochs, train_accs, label="Train Acc", color="blue", marker="o")
    ax.plot(epochs, test_accs, label="Test Acc", color="orange", marker="o")
    ax.axhline(y=baseline["accuracy"], color="red", linestyle="--", label=f"Random Baseline ({baseline['accuracy']:.1f}%)")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Accuracy (%)")
    ax.set_title("Training & Test Accuracy")
    ax.legend()
    ax.grid(True, alpha=0.3)
    acc_path = os.path.join(save_dir, "accuracy_curves_single.png")
    fig.savefig(acc_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Accuracy plot saved to {acc_path}")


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
    print(f"Using device: {device}")

    # Data transforms
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))  # MNIST mean and std
    ])

    # Load datasets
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

    # Create dataloaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=2
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=2
    )

    # Initialize model, loss, and optimizer
    model = TinyMLP(hidden_size=hidden_size).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)

    print(f"\nModel: {model}")
    print(f"Total parameters: {sum(p.numel() for p in model.parameters()):,}\n")

    # Random guess baseline
    num_classes = 10
    baseline = compute_random_baseline(num_classes)
    print(f"Random Baseline ({num_classes} classes): Loss: {baseline['loss']:.4f} | Acc: {baseline['accuracy']:.2f}%\n")

    # Untrained model baseline (random weights, before any training)
    untrained_loss, untrained_acc = evaluate(model, test_loader, criterion, device)
    print(f"Untrained Model:  Loss: {untrained_loss:.4f} | Acc: {untrained_acc:.2f}%\n")

    hyperparams = {
        "batch_size": batch_size,
        "learning_rate": learning_rate,
        "num_epochs": num_epochs,
        "hidden_size": hidden_size
    }

    results = {
        "untrained": {"test_loss": untrained_loss, "test_acc": untrained_acc},
        "epochs": []
    }

    # Training loop
    # Notes from Nile: evaluating on test accuracy each epoch, leads to train-test leakage/contamination, should evaluate on validation set instead
    for epoch in range(num_epochs):
        print(f"Epoch {epoch + 1}/{num_epochs}")

        train_loss, train_acc = train_epoch(model, train_loader, criterion, optimizer, device)
        test_loss, test_acc = evaluate(model, test_loader, criterion, device)

        print(f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.2f}%")
        print(f"Test Loss: {test_loss:.4f} | Test Acc: {test_acc:.2f}%\n")

        results["epochs"].append({
            "epoch": epoch + 1,
            "train_loss": train_loss,
            "train_acc": train_acc,
            "test_loss": test_loss,
            "test_acc": test_acc
        })

    # Print final summary with delta metrics
    final = results["epochs"][-1]
    delta_loss_vs_random = baseline["loss"] - final["test_loss"]
    delta_acc_vs_random = final["test_acc"] - baseline["accuracy"]
    delta_loss_vs_untrained = untrained_loss - final["test_loss"]
    delta_acc_vs_untrained = final["test_acc"] - untrained_acc

    print("\n" + "=" * 70)
    print("SUMMARY")
    print("=" * 70)
    print(f"{'':>25} {'Loss':>12} {'Accuracy':>12}")
    print("-" * 50)
    print(f"{'Random Baseline':>25} {baseline['loss']:>12.4f} {baseline['accuracy']:>11.2f}%")
    print(f"{'Untrained Model':>25} {untrained_loss:>12.4f} {untrained_acc:>11.2f}%")
    print(f"{'Trained Model (final)':>25} {final['test_loss']:>12.4f} {final['test_acc']:>11.2f}%")
    print("-" * 50)

    print(f"\n{'DELTAS (improvement)':>25} {'Loss':>12} {'Accuracy':>12}")
    print("-" * 50)
    print(f"{'vs Random Baseline':>25} {delta_loss_vs_random:>+12.4f} {delta_acc_vs_random:>+11.2f}%")
    print(f"{'vs Untrained Model':>25} {delta_loss_vs_untrained:>+12.4f} {delta_acc_vs_untrained:>+11.2f}%")
    print("-" * 50)

    # Plot training curves (set enabled=False to skip)
    plot_training_curves(results, baseline, save_dir="results", enabled=True)

    # Save the model
    torch.save(model.state_dict(), 'checkpoints/mnist_mlp.pth')
    print("\nModel saved to checkpoints/mnist_mlp.pth")

    # Save results to JSON
    save_results(results, baseline, hyperparams)


if __name__ == '__main__':
    main()
