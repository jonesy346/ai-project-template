import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, AutoConfig


def print_model_info(model, tokenizer, model_name):
    """Print detailed information about the loaded model."""

    print("=" * 80)
    print(f"MODEL: {model_name}")
    print("=" * 80)

    # Basic model info
    print("\n📊 BASIC INFO:")
    print(f"  Model class: {model.__class__.__name__}")
    print(f"  Device: {model.device}")
    print(f"  Dtype: {model.dtype}")

    # Parameter count
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    print("\n🔢 PARAMETERS:")
    print(f"  Total parameters: {total_params:,} ({total_params / 1e9:.2f}B)")
    print(f"  Trainable parameters: {trainable_params:,}")
    print(f"  Non-trainable parameters: {total_params - trainable_params:,}")

    # Model size estimate
    param_size_mb = total_params * 4 / (1024 ** 2)  # assuming float32
    print(f"  Estimated size (float32): {param_size_mb:.2f} MB ({param_size_mb / 1024:.2f} GB)")

    # Configuration
    config = model.config
    print("\n⚙️  CONFIGURATION:")
    print(f"  Hidden size: {config.hidden_size}")
    print(f"  Number of layers: {config.num_hidden_layers}")
    print(f"  Number of attention heads: {config.num_attention_heads}")
    print(f"  Vocabulary size: {config.vocab_size}")
    print(f"  Max position embeddings: {getattr(config, 'max_position_embeddings', 'N/A')}")

    # Tokenizer info
    print("\n📝 TOKENIZER:")
    print(f"  Tokenizer class: {tokenizer.__class__.__name__}")
    print(f"  Vocabulary size: {len(tokenizer)}")
    print(f"  Special tokens: {tokenizer.special_tokens_map}")

    # Layer structure
    print("\n🏗️  ARCHITECTURE:")
    print(f"  Number of layers: {len(list(model.named_modules()))}")

    # Show layer names (first few and last few)
    layer_names = [name for name, _ in model.named_modules() if name]
    print(f"\n  First 10 layers:")
    for name in layer_names[:10]:
        print(f"    - {name}")

    if len(layer_names) > 20:
        print(f"    ... ({len(layer_names) - 20} more layers) ...")

    print(f"\n  Last 10 layers:")
    for name in layer_names[-10:]:
        print(f"    - {name}")

    # Memory info
    if torch.cuda.is_available():
        print("\n💾 GPU MEMORY:")
        print(f"  Allocated: {torch.cuda.memory_allocated() / 1e9:.2f} GB")
        print(f"  Reserved: {torch.cuda.memory_reserved() / 1e9:.2f} GB")
        print(f"  Max allocated: {torch.cuda.max_memory_allocated() / 1e9:.2f} GB")

    print("\n" + "=" * 80)


def main():
    # Model selection - choose one of these popular 1B-3B models:

    # Option 1: Phi-2 (2.7B parameters) - Microsoft's small but capable model
    model_name = "microsoft/phi-2"

    # Option 2: GPT-2 XL (1.5B parameters) - Classic, well-tested
    # model_name = "gpt2-xl"

    # Option 3: Pythia (1.4B parameters) - EleutherAI's research model
    # model_name = "EleutherAI/pythia-1.4b"

    # Option 4: OPT (2.7B parameters) - Meta's open model
    # model_name = "facebook/opt-2.7b"

    # Option 5: Gemma (2B parameters) - Google's small model
    # model_name = "google/gemma-2b"

    print(f"\n🚀 Loading model: {model_name}\n")

    # Device configuration
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}\n")

    # Load tokenizer
    print("Loading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)

    # Load model
    print("Loading model (this may take a minute)...")
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        trust_remote_code=True,
        torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
        device_map="auto" if torch.cuda.is_available() else None
    )

    print("✅ Model loaded successfully!\n")

    # Print model information
    print_model_info(model, tokenizer, model_name)

    # Optional: Show a simple generation example
    print("\n🧪 QUICK TEST (optional):")
    test_prompt = "The future of artificial intelligence is"
    print(f"Prompt: '{test_prompt}'")

    response = input("\nRun a quick generation test? (y/n): ")
    if response.lower() == 'y':
        inputs = tokenizer(test_prompt, return_tensors="pt").to(device)

        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=50,
                temperature=0.7,
                do_sample=True,
                pad_token_id=tokenizer.eos_token_id
            )

        generated_text = tokenizer.decode(outputs[0], skip_special_tokens=True)
        print(f"\nGenerated text:\n{generated_text}\n")


if __name__ == '__main__':
    main()
