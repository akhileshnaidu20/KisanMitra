import torch
import os
import json
import shutil
from safetensors.torch import save_file

EXPORT_DIR = "models/kisanmitra-export"
OUTPUT_DIR = "models/kisanmitra-hf"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Save each part as separate safetensors (one at a time to save RAM)
for i in range(4):
    path = f"{EXPORT_DIR}/weights_part{i}.pt"
    if not os.path.exists(path):
        print(f"Part {i} not found, skipping")
        continue

    print(f"Converting part {i}...")
    chunk = torch.load(path, map_location="cpu", weights_only=False)

    # Convert any non-contiguous tensors
    clean = {}
    for k, v in chunk.items():
        if isinstance(v, torch.Tensor):
            clean[k] = v.contiguous().to(torch.float16)
        else:
            clean[k] = v

    save_file(clean, f"{OUTPUT_DIR}/model-{i+1:05d}-of-00004.safetensors")
    size = os.path.getsize(f"{OUTPUT_DIR}/model-{i+1:05d}-of-00004.safetensors") / (1024*1024)
    print(f"  Saved: {len(clean)} tensors ({size:.0f} MB)")

    # Free memory immediately
    del chunk, clean
    import gc
    gc.collect()

# Build weight map index
print("\nBuilding index...")
weight_map = {}
total_size = 0
for i in range(4):
    shard = f"model-{i+1:05d}-of-00004.safetensors"
    fpath = f"{OUTPUT_DIR}/{shard}"
    if not os.path.exists(fpath):
        continue
    from safetensors import safe_open
    with safe_open(fpath, framework="pt") as f:
        for key in f.keys():
            weight_map[key] = shard
            total_size += f.get_tensor(key).numel() * 2

index = {"metadata": {"total_size": total_size}, "weight_map": weight_map}
with open(f"{OUTPUT_DIR}/model.safetensors.index.json", "w") as f:
    json.dump(index, f)
print(f"  Index: {len(weight_map)} tensors")

# Copy tokenizer files
print("Copying tokenizer files...")
for f in os.listdir(EXPORT_DIR):
    if not f.startswith("weights_") and not f.startswith("."):
        shutil.copy2(os.path.join(EXPORT_DIR, f), os.path.join(OUTPUT_DIR, f))
        print(f"  Copied {f}")

# Create config
config = {
    "architectures": ["Gemma3ForCausalLM"],
    "model_type": "gemma3",
    "hidden_size": 2560,
    "intermediate_size": 10240,
    "num_attention_heads": 10,
    "num_hidden_layers": 36,
    "num_key_value_heads": 2,
    "head_dim": 256,
    "vocab_size": 262144,
    "rms_norm_eps": 1e-6,
    "rope_theta": 1000000.0,
    "max_position_embeddings": 131072,
    "torch_dtype": "float16",
    "transformers_version": "4.52.0"
}
with open(f"{OUTPUT_DIR}/config.json", "w") as f:
    json.dump(config, f, indent=2)

print("\nOutput files:")
for f in sorted(os.listdir(OUTPUT_DIR)):
    size = os.path.getsize(f"{OUTPUT_DIR}/{f}") / (1024*1024)
    if size > 1:
        print(f"  {f}: {size:.0f} MB")
print("\nMerge complete!")
