# GPU experiment: Mali-G57 MC2 (Vulkan)

The Helio G100-Ultra's Mali-G57 MC2 (2 cores @ ~1 GHz) *might* beat the CPU
for the fp16 swap engine. This is deliberately **not** in v1 because there is
no reliable guarantee (Mali driver quality varies per OEM build), but the app
is structured so it can be added as a third engine behind the same
`Swapper` interface.

## Options, in order of expected effort/reward

1. **NCNN + Vulkan** (`pnnx` conversion of `inswapper_128_fp16.onnx`)
   - Convert: `pnnx inswapper_128_fp16.onnx inputshape=[1,3,128,128],[1,512]`
   - Expected: 2–6 s on Mali-G57 for fp16 — could beat CPU fp16 (3–8 s),
     but memory bandwidth of the G57 class often disappoints.
   - Risk: fused InstanceNorm/Resize conversions; must be re-validated with
     the same identity gate (`cos ≥ 0.30`, no-op `t ≥ 0.02`).
2. **ONNX Runtime + NNAPI EP** (`addNnapi()`) — one line to try, but NNAPI is
   deprecated in Android 15 and MediaTek's driver coverage for 128×128
   generator graphs is unknown. Cheap experiment, do not ship as default.
3. **TFLite GPU delegate** — requires ONNX→TFLite conversion (InstanceNorm
   decomposition); not recommended.

## Phase-0 benchmark plan (on the real phone)

1. Measure CPU fp16: ms/swap, over 5 swaps, airplane mode, 100% battery.
2. If CPU fp16 ≥ 6 s average, build the NCNN path in a branch and compare.
3. Adopt only if it is both faster AND passes the QA harness
   (ID-cos ≥ 0.30, no-op t ≥ 0.02, visual check on 10 golden photos).

The engine router already isolates engine choice, so adding a `gpu` engine
means adding one class and one settings entry — nothing else changes.
