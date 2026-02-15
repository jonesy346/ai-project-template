import torch
from torch.utils.data import DataLoader
from transformers import AutoModelForCausalLM, AutoTokenizer, get_linear_schedule_with_warmup
from peft import LoraConfig, get_peft_model, TaskType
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


def compute_random_baseline(vocab_size):
    """
    Compute the theoretical random guess baseline for causal language modeling.

    For a uniform random guess over the vocabulary:
    - Expected loss: -log(1 / vocab_size) = log(vocab_size)
    - Expected perplexity: vocab_size

    Args:
        vocab_size (int): Size of the model's vocabulary

    Returns:
        dict with 'loss' (cross-entropy) and 'perplexity'
    """
    loss = math.log(vocab_size)
    perplexity = float(vocab_size)
    return {"loss": loss, "perplexity": perplexity}


def compute_seed_statistics(all_results):
    """
    Compute mean and std of metrics across seeds, per epoch.

    Args:
        all_results (dict): Results keyed by seed, each containing 'epochs' list.

    Returns:
        dict with per-epoch mean and std for each metric, plus final-epoch stats.
    """
    num_epochs = len(next(iter(all_results.values()))["epochs"])
    metrics = ["train_loss", "train_ppl", "eval_loss", "eval_ppl"]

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
    For causal LM: plots loss and perplexity (not accuracy).

    Args:
        all_results (dict): Results keyed by seed.
        baseline (dict): Random baseline with 'loss' and 'perplexity'.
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

    eval_mean = np.array(per_epoch["eval_loss"]["mean"])
    eval_std = np.array(per_epoch["eval_loss"]["std"])
    ax.plot(epochs, eval_mean, label="Eval Loss (mean)", color="orange")
    ax.fill_between(epochs, eval_mean - eval_std, eval_mean + eval_std, alpha=0.2, color="orange")

    # Note: random baseline loss is very large (log(vocab_size) ~ 10.8), so we skip
    # plotting it to keep the y-axis readable. It's printed in the summary instead.

    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.set_title("Alpaca: Training & Eval Loss Across Seeds")
    ax.legend()
    ax.grid(True, alpha=0.3)

    loss_path = os.path.join(save_dir, "alpaca_loss_curves.png")
    fig.savefig(loss_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Loss plot saved to {loss_path}")

    # Plot 2: Perplexity curves
    fig, ax = plt.subplots(figsize=(8, 5))

    train_mean = np.array(per_epoch["train_ppl"]["mean"])
    train_std = np.array(per_epoch["train_ppl"]["std"])
    ax.plot(epochs, train_mean, label="Train PPL (mean)", color="blue")
    ax.fill_between(epochs, train_mean - train_std, train_mean + train_std, alpha=0.2, color="blue")

    eval_mean = np.array(per_epoch["eval_ppl"]["mean"])
    eval_std = np.array(per_epoch["eval_ppl"]["std"])
    ax.plot(epochs, eval_mean, label="Eval PPL (mean)", color="orange")
    ax.fill_between(epochs, eval_mean - eval_std, eval_mean + eval_std, alpha=0.2, color="orange")

    ax.set_xlabel("Epoch")
    ax.set_ylabel("Perplexity")
    ax.set_title("Alpaca: Training & Eval Perplexity Across Seeds")
    ax.legend()
    ax.grid(True, alpha=0.3)

    ppl_path = os.path.join(save_dir, "alpaca_perplexity_curves.png")
    fig.savefig(ppl_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Perplexity plot saved to {ppl_path}")


def print_summary(all_results, baseline):
    """
    Print a summary table comparing baselines vs trained results across seeds,
    including delta metrics. Adapted for causal LM (loss + perplexity, no accuracy).
    """
    final_eval_losses = []
    final_eval_ppls = []
    untrained_losses = []
    untrained_ppls = []

    for seed, result in all_results.items():
        untrained_losses.append(result["untrained"]["eval_loss"])
        untrained_ppls.append(result["untrained"]["eval_ppl"])
        final_epoch = result["epochs"][-1]
        final_eval_losses.append(final_epoch["eval_loss"])
        final_eval_ppls.append(final_epoch["eval_ppl"])

    trained_loss_mean = np.mean(final_eval_losses)
    trained_loss_std = np.std(final_eval_losses)
    trained_ppl_mean = np.mean(final_eval_ppls)
    trained_ppl_std = np.std(final_eval_ppls)
    untrained_loss_mean = np.mean(untrained_losses)
    untrained_ppl_mean = np.mean(untrained_ppls)

    print("\n" + "=" * 70)
    print("SUMMARY")
    print("=" * 70)
    print(f"{'':>25} {'Loss':>12} {'Perplexity':>12}")
    print("-" * 50)
    print(f"{'Random Baseline':>25} {baseline['loss']:>12.4f} {baseline['perplexity']:>12.1f}")
    print(f"{'Untrained Model (avg)':>25} {untrained_loss_mean:>12.4f} {untrained_ppl_mean:>12.2f}")
    print(f"{'Trained Model (mean)':>25} {trained_loss_mean:>12.4f} {trained_ppl_mean:>12.2f}")
    print(f"{'Trained Model (std)':>25} {trained_loss_std:>12.4f} {trained_ppl_std:>12.2f}")
    print("-" * 50)

    # Delta metrics (for loss/perplexity, positive delta = improvement = decrease)
    delta_loss_vs_random = baseline["loss"] - trained_loss_mean
    delta_ppl_vs_random = baseline["perplexity"] - trained_ppl_mean
    delta_loss_vs_untrained = untrained_loss_mean - trained_loss_mean
    delta_ppl_vs_untrained = untrained_ppl_mean - trained_ppl_mean

    print(f"\n{'DELTAS (improvement)':>25} {'Loss':>12} {'Perplexity':>12}")
    print("-" * 50)
    print(f"{'vs Random Baseline':>25} {delta_loss_vs_random:>+12.4f} {delta_ppl_vs_random:>+12.2f}")
    print(f"{'vs Untrained Model':>25} {delta_loss_vs_untrained:>+12.4f} {delta_ppl_vs_untrained:>+12.2f}")
    print("-" * 50)

    # Per-seed breakdown
    print(f"\nPer-seed final eval perplexity:")
    for seed, result in all_results.items():
        final_ppl = result["epochs"][-1]["eval_ppl"]
        print(f"  Seed {seed:>5}: {final_ppl:.2f}")
    print()


def save_results(all_results, baseline, hyperparams, path="results/alpaca_phi2_lora_results.json"):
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


def format_alpaca_prompt(example):
    """
    Format an Alpaca dataset example into the standard instruction prompt template.

    Alpaca dataset has three fields:
    - instruction: the task description
    - input: optional additional context
    - output: the expected response
    """
    if example["input"].strip():
        prompt = (
            f"### Instruction:\n{example['instruction']}\n\n"
            f"### Input:\n{example['input']}\n\n"
            f"### Response:\n{example['output']}"
        )
    else:
        prompt = (
            f"### Instruction:\n{example['instruction']}\n\n"
            f"### Response:\n{example['output']}"
        )
    return {"text": prompt}


def tokenize_function(examples, tokenizer, max_length):
    """Tokenize and prepare labels for causal language modeling."""
    tokenized = tokenizer(
        examples["text"],
        padding="max_length",
        truncation=True,
        max_length=max_length
    )
    # For causal LM, labels = input_ids (model predicts next token)
    # Set padding token labels to -100 so they are ignored in loss
    labels = []
    for input_ids in tokenized["input_ids"]:
        label = [token if token != tokenizer.pad_token_id else -100 for token in input_ids]
        labels.append(label)
    tokenized["labels"] = labels
    return tokenized


def train_epoch(model, dataloader, optimizer, scheduler, device, gradient_accumulation_steps=4):
    """Train for one epoch with gradient accumulation."""
    model.train()
    total_loss = 0
    num_batches = 0

    optimizer.zero_grad()

    for step, batch in enumerate(tqdm(dataloader, desc="Training")):
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels = batch["labels"].to(device)

        # Forward pass - model computes causal LM loss internally
        outputs = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            labels=labels
        )

        # Scale loss by gradient accumulation steps
        loss = outputs.loss / gradient_accumulation_steps
        loss.backward()

        total_loss += outputs.loss.item()
        num_batches += 1

        # Update weights every gradient_accumulation_steps
        if (step + 1) % gradient_accumulation_steps == 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()

    avg_loss = total_loss / num_batches
    perplexity = math.exp(avg_loss)
    return avg_loss, perplexity


def evaluate(model, dataloader, device):
    """Evaluate the model, returning loss and perplexity."""
    model.eval()
    total_loss = 0
    num_batches = 0

    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Evaluating"):
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)

            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                labels=labels
            )

            total_loss += outputs.loss.item()
            num_batches += 1

    avg_loss = total_loss / num_batches
    perplexity = math.exp(avg_loss)
    return avg_loss, perplexity


def generate_sample(model, tokenizer, device, prompt="### Instruction:\nWrite a haiku about programming.\n\n### Response:\n"):
    """Generate a sample response to qualitatively check model output."""
    model.eval()
    inputs = tokenizer(prompt, return_tensors="pt").to(device)

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=128,
            temperature=0.7,
            do_sample=True,
            pad_token_id=tokenizer.eos_token_id
        )

    generated = tokenizer.decode(outputs[0], skip_special_tokens=True)
    return generated


def main():
    # Hyperparameters
    model_name = "microsoft/phi-2"
    batch_size = 4
    learning_rate = 2e-4  # Higher LR is typical for LoRA
    num_epochs = 3
    max_length = 256
    gradient_accumulation_steps = 4  # Effective batch size = 4 * 4 = 16
    num_train_samples = 5000  # Use subset for faster experimentation (full dataset: ~52k)
    num_eval_samples = 500

    # LoRA hyperparameters
    lora_rank = 16
    lora_alpha = 32  # Scaling factor, typically 2x rank
    lora_dropout = 0.05

    # Device configuration
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}\n")

    # Load tokenizer
    print(f"Loading tokenizer: {model_name}")
    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # Load Alpaca dataset
    print("Loading Alpaca dataset...")
    dataset = load_dataset("tatsu-lab/alpaca")

    # Format into instruction prompts
    dataset = dataset.map(format_alpaca_prompt, remove_columns=["instruction", "input", "output"])

    # Split into train and eval subsets
    train_dataset = dataset["train"].shuffle(seed=42).select(range(num_train_samples))
    eval_dataset = dataset["train"].shuffle(seed=42).select(
        range(num_train_samples, num_train_samples + num_eval_samples)
    )

    print(f"Train samples: {len(train_dataset)}")
    print(f"Eval samples: {len(eval_dataset)}\n")

    # Tokenize datasets (do this once, outside the seed loop)
    print("Tokenizing datasets...")
    train_dataset = train_dataset.map(
        lambda x: tokenize_function(x, tokenizer, max_length),
        batched=True,
        remove_columns=["text"]
    )
    eval_dataset = eval_dataset.map(
        lambda x: tokenize_function(x, tokenizer, max_length),
        batched=True,
        remove_columns=["text"]
    )

    train_dataset.set_format(type="torch", columns=["input_ids", "attention_mask", "labels"])
    eval_dataset.set_format(type="torch", columns=["input_ids", "attention_mask", "labels"])

    # Random guess baseline (printed once, before seed loop)
    # We'll get vocab_size from the tokenizer
    vocab_size = len(tokenizer)
    baseline = compute_random_baseline(vocab_size)
    print(f"Random Baseline (vocab_size={vocab_size}): Loss: {baseline['loss']:.4f} | Perplexity: {baseline['perplexity']:.1f}\n")

    hyperparams = {
        "model_name": model_name,
        "batch_size": batch_size,
        "learning_rate": learning_rate,
        "num_epochs": num_epochs,
        "max_length": max_length,
        "gradient_accumulation_steps": gradient_accumulation_steps,
        "num_train_samples": num_train_samples,
        "num_eval_samples": num_eval_samples,
        "lora_rank": lora_rank,
        "lora_alpha": lora_alpha,
        "lora_dropout": lora_dropout,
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

        eval_loader = DataLoader(
            eval_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=2
        )

        # Load base model (fresh for each seed)
        print(f"\nLoading base model: {model_name}")
        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            trust_remote_code=True,
            torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
            device_map="auto" if torch.cuda.is_available() else None
        )

        # Apply LoRA
        lora_config = LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            r=lora_rank,
            lora_alpha=lora_alpha,
            lora_dropout=lora_dropout,
            target_modules=["q_proj", "k_proj", "v_proj", "dense"],  # Attention layers
        )
        model = get_peft_model(model, lora_config)

        # Print parameter counts
        total_params = sum(p.numel() for p in model.parameters())
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f"Total parameters: {total_params:,}")
        print(f"Trainable parameters (LoRA): {trainable_params:,} ({100 * trainable_params / total_params:.2f}%)\n")

        # Untrained model baseline (before any finetuning)
        untrained_loss, untrained_ppl = evaluate(model, eval_loader, device)
        print(f"Untrained Model:  Loss: {untrained_loss:.4f} | Perplexity: {untrained_ppl:.2f}\n")

        seed_results = {
            "untrained": {"eval_loss": untrained_loss, "eval_ppl": untrained_ppl},
            "epochs": []
        }

        # Optimizer and scheduler
        optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)

        total_steps = (len(train_loader) // gradient_accumulation_steps) * num_epochs
        warmup_steps = total_steps // 10
        scheduler = get_linear_schedule_with_warmup(
            optimizer,
            num_warmup_steps=warmup_steps,
            num_training_steps=total_steps
        )

        # Training loop over epochs
        for epoch in range(num_epochs):
            print(f"Epoch {epoch + 1}/{num_epochs}")

            train_loss, train_ppl = train_epoch(
                model, train_loader, optimizer, scheduler, device, gradient_accumulation_steps
            )
            eval_loss, eval_ppl = evaluate(model, eval_loader, device)

            print(f"Train Loss: {train_loss:.4f} | Train Perplexity: {train_ppl:.2f}")
            print(f"Eval Loss:  {eval_loss:.4f} | Eval Perplexity:  {eval_ppl:.2f}")

            seed_results["epochs"].append({
                "epoch": epoch + 1,
                "train_loss": train_loss,
                "train_ppl": train_ppl,
                "eval_loss": eval_loss,
                "eval_ppl": eval_ppl
            })

            # Generate a sample to qualitatively check progress
            sample = generate_sample(model, tokenizer, device)
            print(f"Sample generation:\n{sample}\n")

        all_results[seed] = seed_results

        # Save LoRA adapter (not the full model - much smaller!)
        model.save_pretrained(f"checkpoints/alpaca_phi2_lora_seed_{seed}")
        print(f"LoRA adapter saved to checkpoints/alpaca_phi2_lora_seed_{seed}\n")

    # Compute statistics across seeds
    stats = compute_seed_statistics(all_results)

    # Print summary with delta metrics
    print_summary(all_results, baseline)

    # Plot training curves (set enabled=False to skip)
    plot_training_curves(all_results, baseline, stats, save_dir="results", enabled=True)

    # Save results to JSON
    save_results(all_results, baseline, hyperparams)


if __name__ == "__main__":
    main()
