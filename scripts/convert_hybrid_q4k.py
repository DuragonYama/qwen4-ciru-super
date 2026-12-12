#!/usr/bin/env python3
"""Convert incoai/Qwen4-35B-A3B-DFlash2 model.safetensors (BF16, 81 tensors)
to Hybrid Q4_K / Q8_0 / F32 GGUF v3 matching Ciru MASTERCLASS v6.1's exact
parameter/dflash2-qwen4-q4_k.gguf tensor types and dims.
"""
import argparse
import hashlib
import json
import os
import struct
import numpy as np

GGUF_MAGIC = 0x46554747  # "GGUF"
GGUF_VERSION = 3
GGUF_ALIGNMENT = 32

GGML_TYPE_F32 = 0
GGML_TYPE_Q8_0 = 8
GGML_TYPE_Q4_K = 12

GGUF_TYPE_STRING = 8

Q4K_SUFFIXES = {
    "selector_hidden.weight",
    "attn_conv_proj.weight",
    "attn_q.weight",
    "attn_output.weight",
    "ffn_conv_proj.weight",
    "ffn_gate.weight",
    "ffn_up.weight",
    "ffn_down.weight",
}


def map_tensor_name(hf_name: str):
    static = {
        "fc.weight": ("fc.weight", GGML_TYPE_Q8_0),
        "hidden_norm.weight": ("enc.output_norm.weight", GGML_TYPE_F32),
        "norm.weight": ("output_norm.weight", GGML_TYPE_F32),
        "candidate_selector.hidden_projection.weight": ("selector_hidden.weight", GGML_TYPE_Q4_K),
        "candidate_selector.predecessor_codebook": ("selector_predecessor.weight", GGML_TYPE_Q8_0),
        "candidate_selector.successor_codebook": ("selector_successor.weight", GGML_TYPE_Q8_0),
    }
    if hf_name in static:
        return static[hf_name]
    if hf_name.startswith("layers."):
        parts = hf_name.split(".")
        layer = int(parts[1])
        rest = ".".join(parts[2:])
        per_layer = {
            "input_layernorm.weight": (f"blk.{layer}.attn_norm.weight", GGML_TYPE_F32),
            "attention_conv.kernel_projection.weight": (f"blk.{layer}.attn_conv_proj.weight", GGML_TYPE_Q4_K),
            "attention_conv.base_kernel": (f"blk.{layer}.attn_conv_base", GGML_TYPE_F32),
            "self_attn.q_proj.weight": (f"blk.{layer}.attn_q.weight", GGML_TYPE_Q4_K),
            "self_attn.k_proj.weight": (f"blk.{layer}.attn_k.weight", GGML_TYPE_Q8_0),
            "self_attn.v_proj.weight": (f"blk.{layer}.attn_v.weight", GGML_TYPE_Q8_0),
            "self_attn.q_norm.weight": (f"blk.{layer}.attn_q_norm.weight", GGML_TYPE_F32),
            "self_attn.k_norm.weight": (f"blk.{layer}.attn_k_norm.weight", GGML_TYPE_F32),
            "self_attn.o_proj.weight": (f"blk.{layer}.attn_output.weight", GGML_TYPE_Q4_K),
            "post_attention_layernorm.weight": (f"blk.{layer}.ffn_norm.weight", GGML_TYPE_F32),
            "mlp_conv.kernel_projection.weight": (f"blk.{layer}.ffn_conv_proj.weight", GGML_TYPE_Q4_K),
            "mlp_conv.base_kernel": (f"blk.{layer}.ffn_conv_base", GGML_TYPE_F32),
            "mlp.gate_proj.weight": (f"blk.{layer}.ffn_gate.weight", GGML_TYPE_Q4_K),
            "mlp.up_proj.weight": (f"blk.{layer}.ffn_up.weight", GGML_TYPE_Q4_K),
            "mlp.down_proj.weight": (f"blk.{layer}.ffn_down.weight", GGML_TYPE_Q4_K),
        }
        if rest in per_layer:
            return per_layer[rest]
    raise KeyError(f"Unmapped safetensors key: {hf_name}")


def quantize_q8_0(arr_f32: np.ndarray) -> bytes:
    assert arr_f32.shape[-1] % 32 == 0
    blocks = arr_f32.reshape(-1, 32)
    amax = np.max(np.abs(blocks), axis=1)
    scales_f16 = (amax / 127.0).astype(np.float16)
    d = scales_f16.astype(np.float32)
    inv_d = np.where(d != 0.0, 1.0 / d, 0.0)[:, None]
    q = np.rint(blocks * inv_d).clip(-127, 127).astype(np.int8)
    out = np.empty((blocks.shape[0], 34), dtype=np.uint8)
    out[:, :2] = scales_f16.view(np.uint8).reshape(-1, 2)
    out[:, 2:] = q.view(np.uint8)
    return out.tobytes()


def quantize_q4_k(arr_f32: np.ndarray) -> bytes:
    """Exact GGML block_q4_K (144 bytes per 256 elements):
      - d:    f16 (2 B)
      - dmin: f16 (2 B)
      - scales[12]: 6-bit packed (8 scales + 8 mins)
      - qs[128]: 4-bit nibbles, 4 chunks of 64 weights:
                 low nibbles = first 32 weights (group 2p),
                 high nibbles = next 32 weights (group 2p+1)
    Uses 2-pass weighted MSE refinement per 32-element sub-block (matching ggml make_qkx2_quants).
    """
    assert arr_f32.shape[-1] % 256 == 0
    sb = arr_f32.reshape(-1, 8, 32).astype(np.float32)  # (N, 8, 32)
    N = sb.shape[0]

    # Initial min/max per sub-block (min <= 0, max >= 0)
    xmin = np.minimum(0.0, np.min(sb, axis=2))  # (N, 8)
    xmax = np.maximum(0.0, np.max(sb, axis=2))  # (N, 8)
    rng = xmax - xmin
    scales = rng / 15.0  # (N, 8) >= 0
    mins = -xmin         # (N, 8) >= 0

    # Refine (scale, min) with 1 weighted least-squares step for high quality
    w = np.abs(sb) + 1e-6
    sw = np.sum(w, axis=2)
    sx = np.sum(w * sb, axis=2)
    for _ in range(2):
        inv_s = np.where(scales > 0.0, 1.0 / scales, 0.0)[:, :, None]
        q = np.rint((sb + mins[:, :, None]) * inv_s).clip(0, 15)
        sq = np.sum(w * q, axis=2)
        sq2 = np.sum(w * q * q, axis=2)
        sxq = np.sum(w * sb * q, axis=2)
        det = sw * sq2 - sq * sq
        good = det > 1e-8
        new_s = np.where(good, (sw * sxq - sq * sx) / np.where(good, det, 1.0), scales)
        new_m = np.where(good, (sq * sxq - sq2 * sx) / np.where(good, det, 1.0), mins)
        # Keep non-negative scales & mins (Q4_K requires scale >= 0, min >= 0)
        ok = good & (new_s > 0.0) & (new_m >= 0.0)
        scales = np.where(ok, new_s, scales)
        mins = np.where(ok, new_m, mins)

    max_scale = np.max(scales, axis=1)  # (N,)
    max_min = np.max(mins, axis=1)      # (N,)

    d_f16 = (max_scale / 63.0).astype(np.float16)
    dmin_f16 = (max_min / 63.0).astype(np.float16)
    d = d_f16.astype(np.float32)
    dmin = dmin_f16.astype(np.float32)

    inv_d = np.where(d > 0.0, 1.0 / d, 0.0)[:, None]
    inv_dm = np.where(dmin > 0.0, 1.0 / dmin, 0.0)[:, None]

    sc_q = np.rint(scales * inv_d).clip(0, 63).astype(np.uint8)     # (N, 8)
    mn_q = np.rint(mins * inv_dm).clip(0, 63).astype(np.uint8)      # (N, 8)

    eff_s = d[:, None] * sc_q.astype(np.float32)    # (N, 8)
    eff_m = dmin[:, None] * mn_q.astype(np.float32) # (N, 8)

    inv_es = np.where(eff_s > 0.0, 1.0 / eff_s, 0.0)[:, :, None]
    q = np.rint((sb + eff_m[:, :, None]) * inv_es).clip(0, 15).astype(np.uint8)  # (N, 8, 32)

    # Pack scales[12] per GGML get_scale_min_k4:
    # j < 4: scales[j] = sc[j] | ((sc[j+4] >> 4) << 6)
    #        scales[j+4] = mn[j] | ((mn[j+4] >> 4) << 6)
    #        scales[j+8] = (sc[j+4] & 0xF) | ((mn[j+4] & 0xF) << 4)
    sc_packed = np.empty((N, 12), dtype=np.uint8)
    for j in range(4):
        sc_packed[:, j] = (sc_q[:, j] & 63) | ((sc_q[:, j + 4] >> 4) << 6)
        sc_packed[:, j + 4] = (mn_q[:, j] & 63) | ((mn_q[:, j + 4] >> 4) << 6)
        sc_packed[:, j + 8] = (sc_q[:, j + 4] & 15) | ((mn_q[:, j + 4] & 15) << 4)

    # Pack qs[128]: 4 pages of 32 bytes: low nibble = group 2p, high nibble = group 2p+1
    qs = np.empty((N, 4, 32), dtype=np.uint8)
    for p in range(4):
        qs[:, p, :] = (q[:, 2 * p, :] & 15) | ((q[:, 2 * p + 1, :] & 15) << 4)
    qs = qs.reshape(N, 128)

    out = np.empty((N, 144), dtype=np.uint8)
    out[:, 0:2] = d_f16.view(np.uint8).reshape(N, 2)
    out[:, 2:4] = dmin_f16.view(np.uint8).reshape(N, 2)
    out[:, 4:16] = sc_packed
    out[:, 16:144] = qs
    return out.tobytes()


def dequantize_q4_k_check(blob: bytes, orig: np.ndarray) -> float:
    raw = np.frombuffer(blob, dtype=np.uint8).reshape(-1, 144)
    d = raw[:, 0:2].copy().view(np.float16).reshape(-1, 1).astype(np.float32)
    dmin = raw[:, 2:4].copy().view(np.float16).reshape(-1, 1).astype(np.float32)
    sc_p = raw[:, 4:16]
    qs = raw[:, 16:144].reshape(-1, 4, 32)
    N = raw.shape[0]
    sc = np.empty((N, 8), dtype=np.uint8)
    mn = np.empty((N, 8), dtype=np.uint8)
    for j in range(4):
        sc[:, j] = sc_p[:, j] & 63
        mn[:, j] = sc_p[:, j + 4] & 63
        sc[:, j + 4] = (sc_p[:, j + 8] & 15) | ((sc_p[:, j] >> 6) << 4)
        mn[:, j + 4] = (sc_p[:, j + 8] >> 4) | ((sc_p[:, j + 4] >> 6) << 4)
    rec = np.empty((N, 8, 32), dtype=np.float32)
    for p in range(4):
        lo = (qs[:, p, :] & 15).astype(np.float32)
        hi = (qs[:, p, :] >> 4).astype(np.float32)
        rec[:, 2 * p, :] = (d * sc[:, 2 * p : 2 * p + 1]) * lo - (dmin * mn[:, 2 * p : 2 * p + 1])
        rec[:, 2 * p + 1, :] = (d * sc[:, 2 * p + 1 : 2 * p + 2]) * hi - (dmin * mn[:, 2 * p + 1 : 2 * p + 2])
    rec = rec.reshape(orig.shape)
    rmse = float(np.sqrt(np.mean((orig - rec) ** 2)))
    rms = float(np.sqrt(np.mean(orig ** 2))) + 1e-12
    return rmse / rms


def pack_string(s: str) -> bytes:
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    args = ap.parse_args()

    with open(args.input, "rb") as f:
        hlen = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(hlen))
        data_base = 8 + hlen

        tensor_names = sorted(k for k in hdr.keys() if k != "__metadata__")
        assert len(tensor_names) == 81, f"Expected 81 tensors, got {len(tensor_names)}"

        records = []
        blobs = []
        offset = 0
        max_rel_err = 0.0
        for hf_name in tensor_names:
            meta = hdr[hf_name]
            assert meta["dtype"] == "BF16", f"{hf_name} dtype={meta['dtype']}"
            gguf_name, qtype = map_tensor_name(hf_name)
            s, e = meta["data_offsets"]
            f.seek(data_base + s)
            raw = np.frombuffer(f.read(e - s), dtype=np.uint16)
            arr = (raw.astype(np.uint32) << 16).view(np.float32).reshape(meta["shape"])
            gguf_dims = list(reversed(meta["shape"]))
            if qtype == GGML_TYPE_Q4_K:
                blob = quantize_q4_k(arr)
                err = dequantize_q4_k_check(blob, arr)
                max_rel_err = max(max_rel_err, err)
                assert err < 0.15, f"Q4_K dequant error too high on {gguf_name}: {err:.4f}"
            elif qtype == GGML_TYPE_Q8_0:
                blob = quantize_q8_0(arr)
            elif qtype == GGML_TYPE_F32:
                blob = arr.astype("<f4").tobytes()
            else:
                raise ValueError(qtype)
            records.append((gguf_name, gguf_dims, qtype, offset, len(blob)))
            blobs.append(blob)
            offset += len(blob)
            rem = offset % GGUF_ALIGNMENT
            if rem:
                pad = GGUF_ALIGNMENT - rem
                blobs.append(b"\x00" * pad)
                offset += pad

    kvs = [("general.architecture", GGUF_TYPE_STRING, "dflash2")]
    header_parts = [struct.pack("<IIQQ", GGUF_MAGIC, GGUF_VERSION, len(records), len(kvs))]
    for k, vtype, val in kvs:
        header_parts.append(pack_string(k))
        header_parts.append(struct.pack("<I", vtype))
        header_parts.append(pack_string(val))
    for gguf_name, gguf_dims, qtype, off, _ in records:
        header_parts.append(pack_string(gguf_name))
        header_parts.append(struct.pack("<I", len(gguf_dims)))
        for d in gguf_dims:
            header_parts.append(struct.pack("<Q", d))
        header_parts.append(struct.pack("<IQ", qtype, off))

    header_bytes = b"".join(header_parts)
    rem = len(header_bytes) % GGUF_ALIGNMENT
    if rem:
        header_bytes += b"\x00" * (GGUF_ALIGNMENT - rem)

    tmp_out = args.output + ".tmp"
    h = hashlib.sha256()
    with open(tmp_out, "wb") as f:
        f.write(header_bytes)
        h.update(header_bytes)
        for b in blobs:
            f.write(b)
            h.update(b)
    os.rename(tmp_out, args.output)
    sz = os.path.getsize(args.output)
    print(f"Wrote {args.output}: {sz:,} B ({sz/1048576:.2f} MiB), max Q4_K rel RMSE={max_rel_err:.4f}, sha256={h.hexdigest()}")


if __name__ == "__main__":
    main()
