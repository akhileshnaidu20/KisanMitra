"""
Fix the 2 weights that were split across part boundaries.
Loads only the relevant parts to find weight + metadata pairs.
"""
import torch
import os
import gc
from safetensors.torch import save_file, load_file

EXPORT_DIR = "models/kisanmitra-export"
OUTPUT_DIR = "models/kisanmitra-clean"

MISSING = [
    "model.language_model.layers.13.mlp.gate_proj.weight",
    "model.language_model.layers.23.mlp.down_proj.weight",
]

BLOCKSIZE = 64
NESTED_BLOCKSIZE = 256


def dequantize_nf4(weight, absmax, quant_map, nested_absmax, nested_quant_map, key_name):
    """Same dequantization as before"""
    absmax_indices = absmax.to(torch.long)
    absmax_float = quant_map_nested = nested_quant_map[absmax_indices].clone()

    n_nested = (len(absmax_float) + NESTED_BLOCKSIZE - 1) // NESTED_BLOCKSIZE
    for b in range(n_nested):
        s = b * NESTED_BLOCKSIZE
        e = min(s + NESTED_BLOCKSIZE, len(absmax_float))
        if b < len(nested_absmax):
            absmax_float[s:e] *= nested_absmax[b]

    flat = weight.flatten().to(torch.uint8)
    low = (flat & 0x0F).to(torch.long)
    high = ((flat >> 4) & 0x0F).to(torch.long)
    unpacked = torch.empty(flat.numel() * 2, dtype=torch.long)
    unpacked[0::2] = low
    unpacked[1::2] = high

    dequant = quant_map[unpacked]
    n_blocks = (dequant.numel() + BLOCKSIZE - 1) // BLOCKSIZE
    for b in range(n_blocks):
        s = b * BLOCKSIZE
        e = min(s + BLOCKSIZE, dequant.numel())
        if b < len(absmax_float):
            dequant[s:e] *= absmax_float[b]

    return dequant.to(torch.float16)


def find_across_parts(base_name):
    """Search all 4 parts for scattered weight + metadata"""
    pieces = {}
    suffixes = ["", ".absmax", ".quant_map", ".nested_absmax",
                ".nested_quant_map", ".quant_state.bitsandbytes__nf4"]

    for part_idx in range(4):
        path = f"{EXPORT_DIR}/weights_part{part_idx}.pt"
        if not os.path.exists(path):
            continue

        print(f"  Searching part {part_idx}...")
        data = torch.load(path, map_location="cpu", weights_only=False)

        for suffix in suffixes:
            full_key = base_name + suffix
            if full_key in data:
                pieces[suffix] = data[full_key]
                print(f"    Found: {full_key} in part {part_idx}")

        del data
        gc.collect()

        # Stop early if we have everything
        needed = ["", ".absmax", ".quant_map", ".nested_absmax", ".nested_quant_map"]
        if all(s in pieces for s in needed):
            break

    return pieces


# Determine shape mapping
SHAPE_MAP = {
    "gate_proj": (10240, 2560),
    "down_proj": (2560, 10240),
}


print("Recovering 2 missing weights from across part boundaries...\n")

recovered = {}
for base_name in MISSING:
    print(f"Recovering: {base_name}")
    pieces = find_across_parts(base_name)

    needed = ["", ".absmax", ".quant_map", ".nested_absmax", ".nested_quant_map"]
    missing_pieces = [s for s in needed if s not in pieces]

    if missing_pieces:
        print(f"  FAILED — still missing: {missing_pieces}")
        continue

    dequant = dequantize_nf4(
        pieces[""],
        pieces[".absmax"],
        pieces[".quant_map"],
        pieces[".nested_absmax"],
        pieces[".nested_quant_map"],
        base_name,
    )

    # Reshape
    for proj, shape in SHAPE_MAP.items():
        if proj in base_name:
            expected = shape[0] * shape[1]
            if dequant.numel() >= expected:
                dequant = dequant[:expected].reshape(shape)
                print(f"  Reshaped to {shape}")
            break

    recovered[base_name] = dequant
    print(f"  Recovered! Shape: {dequant.shape}")

if not recovered:
    print("\nNo weights recovered. Check if all part files exist.")
    exit(1)

# Now patch the safetensors files
print(f"\nPatching safetensors files...")

# Find which shard each missing weight should go in
# Layer 13 → should be in shard 2 or 3, Layer 23 → shard 3 or 4
# We'll check which shard has other layer 13/23 weights

index_path = os.path.join(OUTPUT_DIR, "model.safetensors.index.json")
with open(index_path) as f:
    index = json.load(f)

import json

# Find target shards
for base_name, tensor in recovered.items():
    layer_num = base_name.split("layers.")[1].split(".")[0]

    # Find which shard has other weights from this layer
    target_shard = None
    for k, shard in index["weight_map"].items():
        if f"layers.{layer_num}." in k and "mlp" in k:
            target_shard = shard
            break

    if target_shard is None:
        # Fallback: find any weight from this layer
        for k, shard in index["weight_map"].items():
            if f"layers.{layer_num}." in k:
                target_shard = shard
                break

    if target_shard is None:
        print(f"  Cannot find shard for {base_name}")
        continue

    print(f"  Adding {base_name} to {target_shard}")

    # Load existing shard, add the recovered weight, save
    shard_path = os.path.join(OUTPUT_DIR, target_shard)
    existing = dict(load_file(shard_path))
    existing[base_name] = tensor
    save_file(existing, shard_path)

    # Update index
    index["weight_map"][base_name] = target_shard

    new_size = os.path.getsize(shard_path) / (1024*1024)
    print(f"  Shard updated: {new_size:.0f} MB ({len(existing)} tensors)")

    del existing
    gc.collect()

# Save updated index
with open(index_path, "w") as f:
    json.dump(index, f)

print(f"\n{'='*60}")
print(f"RECOVERY COMPLETE!")
print(f"Total tensors in index: {len(index['weight_map'])}")
print(f"Recovered: {len(recovered)} missing weights")
print(f"{'='*60}")
