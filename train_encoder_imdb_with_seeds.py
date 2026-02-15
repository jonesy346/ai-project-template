import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup
from datasets import load_dataset
from tqdm import tqdm
import numpy as np
import random
import math
import json
import os
import matplotlib
matplotlib.use('Agg')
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

    train_mean = np.array(per_epoch["train_loss"]["mean"])
    train_std = np.array(per_epoch["train_loss"]["std"])
    ax.plot(epochs, train_mean, label="Train Loss (mean)", color="blue")
    ax.fill_between(epochs, train_mean - train_std, train_mean + train_std, alpha=0.2, color="blue")

    test_mean = np.array(per_epoch["test_loss"]["mean"])
    test_std = np.array(per_epoch["test_loss"]["std"])
    ax.plot(epochs, test_mean, label="Test Loss (mean)", color="orange")
    ax.fill_between(epochs, test_mean - test_std, test_mean + test_std, alpha=0.2, color="orange")

    ax.axhline(y=baseline["loss"], color="red", linestyle="--", label=f"Random Baseline ({baseline['loss']:.2f})")

    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.set_title("IMDB: Training & Test Loss Across Seeds")
    ax.legend()
    ax.grid(True, alpha=0.3)

    loss_path = os.path.join(save_dir, "imdb_loss_curves.png")
    fig.savefig(loss_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Loss plot saved to {loss_path}")

    # Plot 2: Accuracy curves
    fig, ax = plt.subplots(figsize=(8, 5))

    train_mean = np.array(per_epoch["train_acc"]["mean"])
    train_std = np.array(per_epoch["train_acc"]["std"])
    ax.plot(epochs, train_mean, label="Train Acc (mean)", color="blue")
    ax.fill_between(epochs, train_mean - train_std, train_mean + train_std, alpha=0.2, color="blue")

    test_mean = np.array(per_epoch["test_acc"]["mean"])
    test_std = np.array(per_epoch["test_acc"]["std"])
    ax.plot(epochs, test_mean, label="Test Acc (mean)", color="orange")
    ax.fill_between(epochs, test_mean - test_std, test_mean + test_std, alpha=0.2, color="orange")

    ax.axhline(y=baseline["accuracy"], color="red", linestyle="--", label=f"Random Baseline ({baseline['accuracy']:.1f}%)")

    ax.set_xlabel("Epoch")
    ax.set_ylabel("Accuracy (%)")
    ax.set_title("IMDB: Training & Test Accuracy Across Seeds")
    ax.legend()
    ax.grid(True, alpha=0.3)

    acc_path = os.path.join(save_dir, "imdb_accuracy_curves.png")
    fig.savefig(acc_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Accuracy plot saved to {acc_path}")


def print_summary(all_results, baseline):
    """
    Print a summary table comparing baselines vs trained results across seeds,
    including delta metrics showing improvement over baselines.
    """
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


def save_results(all_results, baseline, hyperparams, path="results/imdb_distilbert_results.json"):
    """Save all experiment results to a JSON file."""
    os.makedirs(os.path.dirname(path), exist_ok=True)

    output = {
        "hyperparams": hyperparams,
        "baseline": baseline,
        "seeds": {str(k): v for k, v in all_results.items()}
    }

    with open(path, "w") as f:
        json.dump(output, f, indent=2)

    print(f"Results saved to {path}")


def tokenize_function(examples, tokenizer, max_length=512):
    """Tokenize text examples for the model."""
    return tokenizer(
        examples["text"],
        padding="max_length",
        truncation=True,
        max_length=max_length
    )


def train_epoch(model, dataloader, optimizer, scheduler, device):
    """Train for one epoch."""
    model.train()
    total_loss = 0
    correct = 0
    total = 0

    for batch in tqdm(dataloader, desc="Training"):
        # Move batch to device
        input_ids = batch['input_ids'].to(device)
        attention_mask = batch['attention_mask'].to(device)
        labels = batch['labels'].to(device)

        # Forward pass - model computes loss internally
        outputs = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            labels=labels
        )
        loss = outputs.loss
        logits = outputs.logits

        # Backward pass
        optimizer.zero_grad()
        loss.backward()

        # Gradient clipping to prevent exploding gradients
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

        optimizer.step()
        scheduler.step()

        # Track metrics
        total_loss += loss.item()
        predictions = torch.argmax(logits, dim=-1)
        correct += (predictions == labels).sum().item()
        total += labels.size(0)

    avg_loss = total_loss / len(dataloader)
    accuracy = 100. * correct / total
    return avg_loss, accuracy


def evaluate(model, dataloader, device):
    """Evaluate the model."""
    model.eval()
    total_loss = 0
    correct = 0
    total = 0

    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Evaluating"):
            # Move batch to device
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            labels = batch['labels'].to(device)

            # Forward pass
            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                labels=labels
            )
            loss = outputs.loss
            logits = outputs.logits

            # Track metrics
            total_loss += loss.item()
            predictions = torch.argmax(logits, dim=-1)
            correct += (predictions == labels).sum().item()
            total += labels.size(0)

    avg_loss = total_loss / len(dataloader)
    accuracy = 100. * correct / total
    return avg_loss, accuracy


def main():
    # Hyperparameters
    model_name = "distilbert-base-uncased"  # Smaller, faster than BERT
    batch_size = 16
    learning_rate = 2e-5
    num_epochs = 3
    max_length = 256  # Reduced from 512 for faster training
    num_train_samples = 5000  # Use subset for faster experimentation (full dataset: 25000)
    num_test_samples = 1000

    # Device configuration
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}\n")

    # Load tokenizer
    print(f"Loading tokenizer: {model_name}")
    tokenizer = AutoTokenizer.from_pretrained(model_name)

    # Load IMDB dataset
    print("Loading IMDB dataset...")
    dataset = load_dataset("imdb")

    # Use a subset for faster training (remove these lines to use full dataset)
    train_dataset = dataset["train"].shuffle(seed=42).select(range(num_train_samples))
    test_dataset = dataset["test"].shuffle(seed=42).select(range(num_test_samples))

    print(f"Train samples: {len(train_dataset)}")
    print(f"Test samples: {len(test_dataset)}\n")

    # Tokenize datasets (do this once, outside the seed loop)
    print("Tokenizing datasets...")
    train_dataset = train_dataset.map(
        lambda x: tokenize_function(x, tokenizer, max_length),
        batched=True,
        remove_columns=["text"]
    )
    test_dataset = test_dataset.map(
        lambda x: tokenize_function(x, tokenizer, max_length),
        batched=True,
        remove_columns=["text"]
    )

    # Set format to PyTorch tensors
    train_dataset.set_format(type='torch', columns=['input_ids', 'attention_mask', 'label'])
    test_dataset.set_format(type='torch', columns=['input_ids', 'attention_mask', 'label'])

    # Rename 'label' to 'labels' for the model
    def collate_fn(batch):
        return {
            'input_ids': torch.stack([item['input_ids'] for item in batch]),
            'attention_mask': torch.stack([item['attention_mask'] for item in batch]),
            'labels': torch.stack([item['label'] for item in batch])
        }

    # Random guess baseline (printed once, before seed loop)
    num_classes = 2
    baseline = compute_random_baseline(num_classes)
    print(f"Random Baseline ({num_classes} classes): Loss: {baseline['loss']:.4f} | Acc: {baseline['accuracy']:.2f}%\n")

    hyperparams = {
        "model_name": model_name,
        "batch_size": batch_size,
        "learning_rate": learning_rate,
        "num_epochs": num_epochs,
        "max_length": max_length,
        "num_train_samples": num_train_samples,
        "num_test_samples": num_test_samples,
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
            generator=torch.Generator().manual_seed(seed),
            collate_fn=collate_fn
        )

        test_loader = DataLoader(
            test_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=2,
            collate_fn=collate_fn
        )

        # Initialize model (fresh for each seed)
        print(f"\nLoading model: {model_name}")
        model = AutoModelForSequenceClassification.from_pretrained(
            model_name,
            num_labels=2  # Binary classification: positive/negative
        ).to(device)

        # Count parameters
        total_params = sum(p.numel() for p in model.parameters())
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f"Total parameters: {total_params:,}")
        print(f"Trainable parameters: {trainable_params:,}\n")

        # Untrained model baseline (before any training)
        untrained_loss, untrained_acc = evaluate(model, test_loader, device)
        print(f"Untrained Model:  Loss: {untrained_loss:.4f} | Acc: {untrained_acc:.2f}%\n")

        seed_results = {
            "untrained": {"test_loss": untrained_loss, "test_acc": untrained_acc},
            "epochs": []
        }

        # Optimizer and scheduler
        optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)

        # Learning rate scheduler with warmup
        total_steps = len(train_loader) * num_epochs
        warmup_steps = total_steps // 10  # 10% warmup
        scheduler = get_linear_schedule_with_warmup(
            optimizer,
            num_warmup_steps=warmup_steps,
            num_training_steps=total_steps
        )

        # Training loop over epochs
        for epoch in range(num_epochs):
            print(f"Epoch {epoch + 1}/{num_epochs}")

            train_loss, train_acc = train_epoch(model, train_loader, optimizer, scheduler, device)
            test_loss, test_acc = evaluate(model, test_loader, device)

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
        model.save_pretrained(f'checkpoints/imdb_distilbert_seed_{seed}')
        print(f"Model saved to checkpoints/imdb_distilbert_seed_{seed}\n")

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
