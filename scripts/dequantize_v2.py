"""
Dequantize bitsandbytes NF4 weights to float16.
Uses bnb's own QuantState reconstruction.
Processes one file at a time to fit in 16GB RAM.
"""
import torch
import os
import json
import shutil
import gc
from safetensors.torch import save_file

EXPORT_DIR = "models/kisanmitra-export"
OUTPUT_DIR = "models/kisanmitra-clean"

# Gemma 3 4B architecture — needed for reshaping
HIDDEN = 2560
NUM_HEADS = 8
NUM_KV_HEADS = 4
HEAD_DIM = 256
INTERMEDIATE = 10240

SHAPE_MAP = {
    "q_proj": (NUM_HEADS * HEAD_DIM, HIDDEN),       # (2048, 2560)
    "k_proj": (NUM_KV_HEADS * HEAD_DIM, HIDDEN),    # (1024, 2560)
    "v_proj": (NUM_KV_HEADS * HEAD_DIM, HIDDEN),    # (1024, 2560)
    "o_proj": (HIDDEN, NUM_HEADS * HEAD_DIM),        # (2560, 2048)
    "gate_proj": (INTERMEDIATE, HIDDEN),              # (10240, 2560)
    "up_proj": (INTERMEDIATE, HIDDEN),                # (10240, 2560)
    "down_proj": (HIDDEN, INTERMEDIATE),              # (2560, 10240)
}


def get_original_shape(key_name, n_elements):
    """Determine original 2D shape from key name and element count"""
    for proj_name, shape in SHAPE_MAP.items():
        if proj_name in key_name:
            expected = shape[0] * shape[1]
            if expected == n_elements:
                return shape
            else:
                print(f"    Shape mismatch for {proj_name}: expected {expected}, got {n_elements}")
                # Try to infer: one dimension must be HIDDEN or INTERMEDIATE
                if n_elements % HIDDEN == 0:
                    other = n_elements // HIDDEN
                    return (other, HIDDEN) if "down" not in key_name else (HIDDEN, other)
                if n_elements % INTERMEDIATE == 0:
                    other = n_elements // INTERMEDIATE
                    return (other, INTERMEDIATE)
    
    # Generic fallback: try common dimensions
    if n_elements % HIDDEN == 0:
        return (n_elements // HIDDEN, HIDDEN)
    
    # Last resort: 1D
    return (n_elements,)


def dequantize_nf4_weight(weight_data, absmax, quant_map, nested_absmax, nested_quant_map, key_name):
    """
    Manually dequantize NF4 double-quantized weight.
    
    Steps:
    1. Dequantize absmax (uint8 → float32 using nested lookup)
    2. Unpack weight (uint8 → two 4-bit indices per byte)
    3. Look up each 4-bit index in quant_map
    4. Scale by dequantized absmax per block
    """
    BLOCKSIZE = 64
    NESTED_BLOCKSIZE = 256
    
    # Step 1: Dequantize the absmax values
    # absmax is uint8, quantized using nested_quant_map and nested_absmax
    absmax_indices = absmax.to(torch.long)
    absmax_float = nested_quant_map[absmax_indices]  # Look up float values
    
    # Scale by nested_absmax (per nested block)
    n_nested_blocks = (len(absmax_float) + NESTED_BLOCKSIZE - 1) // NESTED_BLOCKSIZE
    for b in range(n_nested_blocks):
        start = b * NESTED_BLOCKSIZE
        end = min(start + NESTED_BLOCKSIZE, len(absmax_float))
        if b < len(nested_absmax):
            absmax_float[start:end] *= nested_absmax[b]
    
    # Step 2: Unpack 4-bit weights
    # Each uint8 byte contains two 4-bit values
    weight_flat = weight_data.flatten().to(torch.uint8)
    
    # Low nibble and high nibble
    low = (weight_flat & 0x0F).to(torch.long)
    high = ((weight_flat >> 4) & 0x0F).to(torch.long)
    
    # Interleave: for each byte, low nibble comes first, then high
    n_bytes = weight_flat.numel()
    unpacked = torch.empty(n_bytes * 2, dtype=torch.long)
    unpacked[0::2] = low
    unpacked[1::2] = high
    
    # Step 3: Look up in quant_map (NF4 codebook)
    dequant_values = quant_map[unpacked]  # float32
    
    # Step 4: Scale by absmax per block
    n_elements = dequant_values.numel()
    n_blocks = (n_elements + BLOCKSIZE - 1) // BLOCKSIZE
    
    for b in range(n_blocks):
        start = b * BLOCKSIZE
        end = min(start + BLOCKSIZE, n_elements)
        if b < len(absmax_float):
            dequant_values[start:end] *= absmax_float[b]
    
    # Step 5: Reshape
    shape = get_original_shape(key_name, n_elements)
    try:
        result = dequant_values[:shape[0] * (shape[1] if len(shape) > 1 else 1)].reshape(shape)
    except Exception:
        result = dequant_values
        print(f"    Could not reshape to {shape}, keeping flat ({n_elements},)")
    
    return result.to(torch.float16)


def process_part(part_idx):
    """Load one part, dequantize all quantized tensors, return clean dict"""
    path = f"{EXPORT_DIR}/weights_part{part_idx}.pt"
    if not os.path.exists(path):
        return {}
    
    size_mb = os.path.getsize(path) / (1024*1024)
    print(f"\nLoading part {part_idx} ({size_mb:.0f} MB)...")
    raw = torch.load(path, map_location="cpu", weights_only=False)
    
    # Group keys by base parameter name
    base_params = {}
    for key in raw:
        # Strip metadata suffixes to find base parameter name
        base = key
        for suffix in [".absmax", ".quant_map", ".nested_absmax", 
                       ".nested_quant_map", ".quant_state.bitsandbytes__nf4"]:
            if key.endswith(suffix):
                base = key[:-len(suffix)]
                break
        
        base_params.setdefault(base, {})[key] = raw[key]
    
    clean = {}
    dequant_count = 0
    skip_count = 0
    
    for base_name, tensors in base_params.items():
        # Check if this parameter is quantized (has absmax metadata)
        absmax_key = f"{base_name}.absmax"
        
        if absmax_key in tensors:
            # This is a quantized parameter — dequantize it
            weight = tensors.get(base_name)
            absmax = tensors.get(f"{base_name}.absmax")
            quant_map = tensors.get(f"{base_name}.quant_map")
            nested_absmax = tensors.get(f"{base_name}.nested_absmax")
            nested_quant_map = tensors.get(f"{base_name}.nested_quant_map")
            
            if weight is None or absmax is None or quant_map is None:
                print(f"  SKIP {base_name}: missing weight/absmax/quant_map")
                skip_count += 1
                continue
            
            if nested_absmax is None or nested_quant_map is None:
                print(f"  SKIP {base_name}: missing nested quantization data")
                skip_count += 1
                continue
            
            try:
                deq = dequantize_nf4_weight(
                    weight, absmax, quant_map, 
                    nested_absmax, nested_quant_map, 
                    base_name
                )
                clean[base_name] = deq
                dequant_count += 1
                
                if dequant_count % 20 == 0:
                    print(f"  Dequantized {dequant_count} tensors...")
                    
            except Exception as e:
                print(f"  FAILED {base_name}: {e}")
                skip_count += 1
        else:
            # Regular tensor — just convert to float16
            if base_name in tensors:
                val = tensors[base_name]
                if isinstance(val, torch.Tensor):
                    if val.dtype == torch.float32:
                        clean[base_name] = val.to(torch.float16).contiguous()
                    elif val.dtype in (torch.float16, torch.bfloat16):
                        clean[base_name] = val.to(torch.float16).contiguous()
                    else:
                        clean[base_name] = val.contiguous()
    
    del raw
    gc.collect()
    
    print(f"  Part {part_idx}: {dequant_count} dequantized, {len(clean)-dequant_count} regular, {skip_count} skipped")
    return clean


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    # Remove old output
    for f in os.listdir(OUTPUT_DIR):
        os.remove(os.path.join(OUTPUT_DIR, f))
    
    all_key_to_shard = {}
    
    for i in range(4):
        clean = process_part(i)
        
        if not clean:
            print(f"  Part {i}: no tensors extracted!")
            continue
        
        shard_name = f"model-{i+1:05d}-of-00004.safetensors"
        shard_path = os.path.join(OUTPUT_DIR, shard_name)
        
        save_file(clean, shard_path)
        size_mb = os.path.getsize(shard_path) / (1024*1024)
        print(f"  Saved {shard_name}: {len(clean)} tensors ({size_mb:.0f} MB)")
        
        for k in clean:
            all_key_to_shard[k] = shard_name
        
        del clean
        gc.collect()
    
    # Build index
    print("\nBuilding index...")
    index = {
        "metadata": {"total_size": 0},
        "weight_map": all_key_to_shard
    }
    with open(os.path.join(OUTPUT_DIR, "model.safetensors.index.json"), "w") as f:
        json.dump(index, f)
    print(f"  {len(all_key_to_shard)} tensors indexed")
    
    # Copy tokenizer
    print("Copying tokenizer files...")
    for f in os.listdir(EXPORT_DIR):
        if not f.startswith("weights_") and not f.startswith("."):
            shutil.copy2(os.path.join(EXPORT_DIR, f), os.path.join(OUTPUT_DIR, f))
            print(f"  Copied {f}")
    
    # Create config
    config = {
        "architectures": ["Gemma3ForCausalLM"],
        "model_type": "gemma3",
        "hidden_size": HIDDEN,
        "intermediate_size": INTERMEDIATE,
        "num_attention_heads": NUM_HEADS,
        "num_hidden_layers": 36,
        "num_key_value_heads": NUM_KV_HEADS,
        "head_dim": HEAD_DIM,
        "vocab_size": 262144,
        "rms_norm_eps": 1e-6,
        "rope_theta": 1000000.0,
        "max_position_embeddings": 131072,
        "torch_dtype": "float16",
        "transformers_version": "4.52.0"
    }
    with open(os.path.join(OUTPUT_DIR, "config.json"), "w") as f:
        json.dump(config, f, indent=2)
    
    print(f"\n{'='*60}")
    print("DEQUANTIZATION COMPLETE!")
    print(f"{'='*60}")
    print(f"Output: {OUTPUT_DIR}/")
    total = 0
    for f in sorted(os.listdir(OUTPUT_DIR)):
        size = os.path.getsize(os.path.join(OUTPUT_DIR, f)) / (1024*1024)
        total += size
        if size > 1:
            print(f"  {f}: {size:.0f} MB")
    print(f"  Total: {total:.0f} MB")
    print(f"\nNext step: python /tmp/llama.cpp/convert_hf_to_gguf.py {OUTPUT_DIR} --outfile models/kisanmitra.gguf --outtype f16")


if __name__ == "__main__":
    main()
