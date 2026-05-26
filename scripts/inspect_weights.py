"""Inspect the actual structure of the bitsandbytes 4-bit weights"""
import torch
import os

path = "models/kisanmitra-export/weights_part0.pt"
print(f"Loading {path}...")
data = torch.load(path, map_location="cpu", weights_only=False)

# Find one quantized weight and inspect its structure
print(f"\nTotal keys: {len(data)}")
print(f"\n{'='*60}")
print("First 30 keys:")
print(f"{'='*60}")
for i, (k, v) in enumerate(data.items()):
    if i >= 30:
        break
    if isinstance(v, torch.Tensor):
        print(f"  {k}: Tensor {v.shape} {v.dtype}")
    elif isinstance(v, list):
        print(f"  {k}: list[{len(v)}]")
        for j, item in enumerate(v):
            if isinstance(item, torch.Tensor):
                print(f"    [{j}]: Tensor {item.shape} {item.dtype}")
            else:
                print(f"    [{j}]: {type(item).__name__} = {item}")
    else:
        print(f"  {k}: {type(v).__name__}")

# Find a specific quantized weight and show full structure
print(f"\n{'='*60}")
print("Looking for q_proj weight structure:")
print(f"{'='*60}")
target = "model.language_model.layers.0.self_attn.q_proj.weight"
for k, v in data.items():
    if "layers.0.self_attn.q_proj" in k:
        if isinstance(v, torch.Tensor):
            print(f"  {k}: Tensor shape={v.shape} dtype={v.dtype} numel={v.numel()}")
        elif isinstance(v, list):
            print(f"  {k}: list with {len(v)} items:")
            for j, item in enumerate(v):
                if isinstance(item, torch.Tensor):
                    print(f"    [{j}]: Tensor shape={item.shape} dtype={item.dtype}")
                elif item is None:
                    print(f"    [{j}]: None")
                else:
                    print(f"    [{j}]: {type(item).__name__} = {repr(item)[:100]}")
        else:
            print(f"  {k}: {type(v).__name__} = {repr(v)[:100]}")

# Count LoRA keys vs base keys
print(f"\n{'='*60}")
print("Key categories:")
print(f"{'='*60}")
lora_keys = [k for k in data if "lora" in k.lower()]
quant_keys = [k for k in data if any(x in k for x in [".absmax", ".quant_map", ".quant_state", ".nested"])]
weight_keys = [k for k in data if k.endswith(".weight") and "lora" not in k.lower()]
other_keys = [k for k in data if k not in lora_keys + quant_keys + weight_keys]

print(f"  LoRA adapter weights: {len(lora_keys)}")
print(f"  Quantization metadata: {len(quant_keys)}")
print(f"  Base model weights: {len(weight_keys)}")
print(f"  Other: {len(other_keys)}")

if lora_keys:
    print(f"\n  Sample LoRA keys:")
    for k in lora_keys[:5]:
        v = data[k]
        if isinstance(v, torch.Tensor):
            print(f"    {k}: {v.shape} {v.dtype}")

del data
print("\nDone!")
