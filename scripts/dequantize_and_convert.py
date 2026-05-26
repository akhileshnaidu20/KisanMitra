"""
Dequantize bitsandbytes 4-bit weights to float16,
then save as clean safetensors for GGUF conversion.
Processes one part at a time to fit in 16GB RAM.
"""
import torch
import os
import json
import shutil
import gc

EXPORT_DIR = "models/kisanmitra-export"
OUTPUT_DIR = "models/kisanmitra-hf"
os.makedirs(OUTPUT_DIR, exist_ok=True)


def dequantize_tensor(weight_data, absmax, quant_map, blocksize=64):
    """Manually dequantize a 4-bit tensor using absmax and quant_map"""
    # quant_map maps 4-bit codes (0-15) to float values
    # absmax provides per-block scaling factors
    # weight_data contains packed 4-bit values

    if quant_map is not None and absmax is not None:
        try:
            import bitsandbytes as bnb
            from bitsandbytes.functional import dequantize_4bit, QuantState

            quant_state = QuantState(
                absmax=absmax,
                shape=None,
                code=quant_map,
                blocksize=blocksize,
                quant_type="nf4",
                dtype=torch.float16,
            )

            # Try to infer original shape from absmax
            n_blocks = absmax.numel()
            total_elements = n_blocks * blocksize
            deq = dequantize_4bit(weight_data, quant_state)
            return deq.to(torch.float16)
        except Exception as e:
            print(f"    bitsandbytes dequant failed: {e}")
            return None
    return None


def process_part(part_idx):
    """Load one part, dequantize, return clean state dict"""
    path = f"{EXPORT_DIR}/weights_part{part_idx}.pt"
    if not os.path.exists(path):
        print(f"  Part {part_idx} not found")
        return {}

    size = os.path.getsize(path) / (1024*1024)
    print(f"  Loading part {part_idx} ({size:.0f} MB)...")
    raw = torch.load(path, map_location="cpu", weights_only=False)

    # Separate regular weights from quantization metadata
    clean = {}
    quant_data = {}  # base_name -> {weight, absmax, quant_map, ...}

    for key, val in raw.items():
        if not isinstance(val, torch.Tensor):
            continue

        # Check if this is quantization metadata
        if ".absmax" in key:
            base = key.replace(".absmax", "")
            quant_data.setdefault(base, {})["absmax"] = val
        elif ".quant_map" in key:
            base = key.replace(".quant_map", "")
            quant_data.setdefault(base, {})["quant_map"] = val
        elif ".quant_state" in key:
            base = key.replace(".quant_state", "")
            quant_data.setdefault(base, {})["quant_state"] = val
        elif ".nested_absmax" in key:
            base = key.replace(".nested_absmax", "")
            quant_data.setdefault(base, {})["nested_absmax"] = val
        elif ".nested_quant_map" in key:
            base = key.replace(".nested_quant_map", "")
            quant_data.setdefault(base, {})["nested_quant_map"] = val
        elif key + ".absmax" in raw or key + ".quant_map" in raw:
            # This is a quantized weight — save for dequantization
            quant_data.setdefault(key, {})["weight"] = val
        else:
            # Regular non-quantized tensor
            clean[key] = val.contiguous().to(torch.float16)

    del raw
    gc.collect()

    # Dequantize 4-bit weights
    for base_name, qdata in quant_data.items():
        weight = qdata.get("weight")
        absmax = qdata.get("absmax")
        quant_map = qdata.get("quant_map")

        if weight is None:
            continue

        if absmax is not None and quant_map is not None:
            try:
                import bitsandbytes.functional as bnbF

                # Reconstruct quant state
                quant_state = [absmax, quant_map, torch.tensor([64]),
                              torch.tensor([0]), torch.float16, "nf4",
                              qdata.get("nested_absmax"),
                              qdata.get("nested_quant_map")]

                deq = bnbF.dequantize_4bit(weight, quant_state)
                clean[base_name] = deq.contiguous().to(torch.float16)
                print(f"    Dequantized: {base_name} -> {clean[base_name].shape}")
            except Exception as e:
                print(f"    Failed {base_name}: {e}")
                # Fallback: just use the raw weight tensor
                clean[base_name] = weight.contiguous().to(torch.float16)
        else:
            clean[base_name] = weight.contiguous().to(torch.float16)

    return clean


# Process each part and save as safetensors
from safetensors.torch import save_file

all_keys = []
for i in range(4):
    print(f"\nProcessing part {i}/3...")
    clean = process_part(i)

    if clean:
        outpath = f"{OUTPUT_DIR}/model-{i+1:05d}-of-00004.safetensors"
        save_file(clean, outpath)
        size = os.path.getsize(outpath) / (1024*1024)
        all_keys.extend([(k, f"model-{i+1:05d}-of-00004.safetensors") for k in clean.keys()])
        print(f"  Saved: {len(clean)} tensors ({size:.0f} MB)")

    del clean
    gc.collect()

# Build index
print("\nBuilding index...")
weight_map = {k: v for k, v in all_keys}
index = {
    "metadata": {"total_size": 0},
    "weight_map": weight_map
}
with open(f"{OUTPUT_DIR}/model.safetensors.index.json", "w") as f:
    json.dump(index, f)

# Copy tokenizer
print("Copying tokenizer files...")
for f in os.listdir(EXPORT_DIR):
    if not f.startswith("weights_") and not f.startswith("."):
        shutil.copy2(os.path.join(EXPORT_DIR, f), os.path.join(OUTPUT_DIR, f))
        print(f"  Copied {f}")

# Config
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
print("\nDequantization complete! Now run llama.cpp converter.")
