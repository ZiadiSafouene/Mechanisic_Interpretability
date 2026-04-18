import torch
from transformer_lens import HookedTransformer

def load_and_inspect(model_name="gpt2-small", prompt="Interpretability is fun"):
    # 1. Load Model
    model = HookedTransformer.from_pretrained(model_name)
    
    # 2. Run forward pass and Capture activations
    # run_with_cache returns (logits, cache)
    # The 'cache' object contains all internal tensors
    logits, cache = model.run_with_cache(prompt)
    
    print(f"Model {model_name} loaded.")
    print(f"Prompt: {prompt}")
    
    # 3. Deliverable: Inspect internal tensors
    print("\n--- Captured Tensors ---")
    print(f"Residual Stream (Layer 0): {cache['blocks.0.hook_resid_post'].shape}")
    print(f"MLP Output (Layer 0):      {cache['blocks.0.hook_mlp_out'].shape}")
    print(f"Attention Pattern (L0H0):  {cache['blocks.0.attn.hook_pattern'].shape}")
    
    return model, logits, cache

if __name__ == "__main__":
    load_and_inspect()