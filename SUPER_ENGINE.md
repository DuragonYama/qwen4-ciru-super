# Qwen4-35B-A3B Ciru Super-Engine (v6)

Fork of the `.loom` program from [`ciruai/Qwen4-35B-A3B-Ciru-MASTERCLASS`](https://huggingface.co/ciruai/Qwen4-35B-A3B-Ciru-MASTERCLASS) v6.1 (`454ca0b3`) for AMD Strix Halo (`gfx1151`), paired with the companion HRX/Loom engine fork [`DuragonYama/hrx-system` (`ciru-v61-main`)](https://github.com/DuragonYama/hrx-system/tree/ciru-v61-main).

Ciru's original model card is kept unchanged in [`README.md`](README.md).

## Benchmarks (`lumi-strixhalo`, AMD Strix Halo `gfx1151` 128 GB)

Stock Ciru MASTERCLASS v6.1 vs Super-Engine v6 (`cc51787`):

| Workload | Stock v6.1 | Super-Engine v6 | Delta |
|---|---:|---:|---:|
| `c=1` | 143.8 tok/s | 159.2 tok/s | +10.7% |
| `c=2` | 169.7 tok/s | 202.4 tok/s | +19.3% |
| `c=4` | 217.9 tok/s | 271.2 tok/s | +24.5% |
| `c=8` | 248.8 tok/s | 320.4 tok/s | +28.8% |
| `c=16` (`vision-dflash-1m-c16`) | — | 362.1 tok/s | new preset |
| 37.3K cached context | — | 244.9 tok/s | — |
| Vision repeat 1080p | 1.00× | 1.85× | 1.85× |
| Vision low-detail (`detail: "low"`) | 1.00× | 2.91× | 2.91× |

## Commit History

- `ciru-v6.1-base` (`635ef2f`) — Stock Ciru MASTERCLASS v6.1 `.loom` program and `model.json`.
- `super-v2` (`fced4be`) — WMMA Q4_K DFlash2 (`M>=16`), multi-span EVICT, cohort widths, 4× PLE cache, GDN commit loop inversion, low-detail vision.
- `super-v3-crown` (`f365409`) — Exact-masked QSA prefill softmax (`@qsa_wp_softmax_blk4_f16`) ported from Ciru-CROWN (author preserved: Ciru AI).
- `super-v4` (`3701983`) — `verify_m32` (`dot_packet=6`, `M=17..32`), 4-level `c=16` cohort catalog, `M<=16` DFlash2 WMMA, parallel warm + `warm_le4`, `c=4` `w=4` fast GDN, `gdn_decode_rows` clamp (`0..32`).
- `super-v5` (`43cdd1e`) — Hot-expert `live>4` i8-WMMA and 1-pass `span_len<=8` GDN fast path.
- `super-v6` (`cc51787`) — `dp=4` `M<=8` fast paths and 8 KiB LDS `@g4_head_m16` / `@g4_head_m16_short`.

## Additional Files

- [`presets/model-c16.json`](presets/model-c16.json) — `model.json` adding `vision-dflash-1m-c16` (`rows=16`, `prefill_capacity=4096`).
- [`scripts/eval_quality_gate.py`](scripts/eval_quality_gate.py) — Stdlib-only functional, vision, NIAH, concurrency, and greedy `--save-ref`/`--compare-ref` check script.
- [`scripts/convert_hybrid_q4k.py`](scripts/convert_hybrid_q4k.py) — Converts `incoai/Qwen4-35B-A3B-DFlash2` `model.safetensors` to Hybrid `Q4_K`/`Q8_0`/`F32` GGUF v3.

## Apply & Run

1. Download Ciru MASTERCLASS v6.1 weights (`454ca0b3`) and clone this repository:

```bash
hf download ciruai/Qwen4-35B-A3B-Ciru-MASTERCLASS --revision 454ca0b3 --local-dir ./ciru-masterclass
git clone https://github.com/DuragonYama/qwen4-ciru-super.git ./qwen4-ciru-super
```

2. Overlay the `.loom` program files (and optionally `presets/model-c16.json`):

```bash
cp -a ./ciru-masterclass/program ./ciru-masterclass/program.stock
rsync -av --include='*/' --include='*.loom' --exclude='*' ./qwen4-ciru-super/ ./ciru-masterclass/program/
cp ./qwen4-ciru-super/presets/model-c16.json ./ciru-masterclass/model.json
```

3. Build and install HRX / Loom from [`DuragonYama/hrx-system` (`ciru-v61-main`)](https://github.com/DuragonYama/hrx-system/tree/ciru-v61-main).

4. Start `loom-serve`:

```bash
loom-serve --model=./ciru-masterclass/model.json \
  --preset=vision-dflash-1m-c8 \
  '--device=amdgpu://?completion_spin_ns=4294967295' \
  --pool_backing=elastic --memory_bytes=110000000000 \
  --listen=127.0.0.1:8080 --heartbeat_ms=1000
```

Use `--preset=vision-dflash-1m-c16` for 16-row serving.

Optional checks and drafter conversion:

```bash
python3 ./qwen4-ciru-super/scripts/eval_quality_gate.py --url http://127.0.0.1:8080
python3 ./qwen4-ciru-super/scripts/convert_hybrid_q4k.py \
  --input /path/to/model.safetensors \
  --output ./ciru-masterclass/parameter/dflash2-qwen4-q4_k.gguf
```

## Sources & Credits

- Base program & weights: Ciru AI — [`ciruai/Qwen4-35B-A3B-Ciru-MASTERCLASS`](https://huggingface.co/ciruai/Qwen4-35B-A3B-Ciru-MASTERCLASS) (`454ca0b3`)
- Ported QSA prefill softmax (`f365409`): Ciru AI — [`ciruai/Ciru-CROWN`](https://huggingface.co/ciruai/Ciru-CROWN)
- DFlash2 drafter weights: [`incoai/Qwen4-35B-A3B-DFlash2`](https://huggingface.co/incoai/Qwen4-35B-A3B-DFlash2)
- Base compiler & runtime: [`ROCm/hrx-system`](https://github.com/ROCm/hrx-system)
- Companion HRX/Loom fork: [`DuragonYama/hrx-system` (`ciru-v61-main`)](https://github.com/DuragonYama/hrx-system/tree/ciru-v61-main)
- HRX/Loom upstream & community fixes: `@jammm`, `@sremes`, `@Geramy`
