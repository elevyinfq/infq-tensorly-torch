# Optional TensorRT ResNet comparison

`tensorrt_resnet.py` exports a torchvision V1 model, builds an FP16 or BF16 TensorRT
engine, compares paired synchronized request latency, and evaluates the engine against
the stock FP32 model. This is optional research tooling: the ordinary experiment
environment does not install ONNX or TensorRT. Use an isolated environment with the
repository's pinned PyTorch/TorchVision plus ONNX, `ml_dtypes`, and NVIDIA's
`tensorrt-cu12==10.16.1.11`. TensorRT requires a compatible NVIDIA driver/GPU;
plans are specific to their TensorRT version and hardware. Do not assume a plan
will deserialize on another machine.

Supply your own local TorchVision `IMAGENET1K_V1` state dict and output paths. No
checkpoint is downloaded. Examples below use shell variables that you set to existing
files and writable locations; select either `resnet18` or `wide_resnet101_2`.

```bash
python experiments/imagenet-compression/tensorrt_resnet.py export \
  --model "$MODEL" --weights "$WEIGHTS" --onnx "$ONNX"
python experiments/imagenet-compression/tensorrt_resnet.py build \
  --model "$MODEL" --onnx "$ONNX" --plan "$PLAN" --report "$BUILD_REPORT" --precision fp16
python experiments/imagenet-compression/tensorrt_resnet.py benchmark \
  --model "$MODEL" --weights "$WEIGHTS" --plan "$PLAN" --report "$BENCH_REPORT"
python experiments/imagenet-compression/tensorrt_resnet.py evaluate \
  --model "$MODEL" --weights "$WEIGHTS" --plan "$PLAN" --manifest "$MANIFEST" \
  --image-root "$IMAGE_ROOT" --report "$EVALUATION_REPORT"
```

The batch-one benchmark uses two device-resident FP32 NCHW sources, alternates
addresses, copies outside the captured graph, and measures synchronized wall and
CUDA-event durations on separate invocations. Both paths expose an FP32 output,
which is borrowed until the next replay. The PyTorch path uses compiled FP16
channels-last; TensorRT selects tactics during engine build. Reports retain all
samples, graph-versus-direct checks, plan/checkpoint hashes, and p50/p95. The
memory number in the paired report is combined process device use, not isolated
TensorRT residency. The first compiled call includes cache state; use an empty
compiler cache when measuring a cold compile. Build reports include engine size,
wall time, and detailed TensorRT layer inspection. Use the same input contract,
GPU, checkpoint, manifest, and preprocessing for comparisons.

Evaluation uses the manifest's per-image SHA-256, V1 transforms, and deterministic
stock FP32 settings. It records each paired prediction and discordant correct
counts. Building with FP16/BF16 enables those tactics but does not force every
layer to use that precision; inspect the build report. Build time is not included
in warm request latency. A selected candidate still needs independent confirmation
and realistic input/output integration measurements.

All output paths must be new and must differ from inputs. The builder's model
argument labels an ONNX file; it cannot establish which checkpoint produced that
file. Passing `--weights "$WEIGHTS"` to `build` records its hash in the build
report, but does not verify the ONNX/checkpoint relationship. Pass
`--build-report "$BUILD_REPORT"` to `benchmark` and `evaluate` to check the
recorded model, plan hash, and, when present, checkpoint hash. Keep the export,
build, and evaluation reports together to establish provenance.

## Optional explicit INT8 calibration

Install ONNX Runtime as well as the optional packages above. This helper uses V1
preprocessing, verifies each calibration image against its manifest SHA-256, and
samples uniformly across the manifest. Use representative calibration images
disjoint from confirmation and final evaluation data, and keep the source files
unchanged during calibration. The model supplied to the
helper must use the same checkpoint as the deployment ONNX export.

```bash
python experiments/imagenet-compression/quantize_onnx.py \
  --model "$MODEL" --onnx "$ONNX" --manifest "$CALIBRATION_MANIFEST" \
  --data-dir "$IMAGE_ROOT" --samples 128 --output "$INT8_ONNX" --report "$CALIBRATION_REPORT"
python experiments/imagenet-compression/tensorrt_resnet.py build \
  --model "$MODEL" --weights "$WEIGHTS" --onnx "$INT8_ONNX" \
  --plan "$INT8_PLAN" --report "$INT8_BUILD_REPORT" --precision int8
```

The helper writes signed INT8 Q/DQ for Conv and Gemm with symmetric min/max
activation ranges, per-channel weights, and floating-point biases. TensorRT is
allowed to use FP16 fallback. Keep the calibration, build, and evaluation reports
together: hashes identify files but do not prove the checkpoint used to create the
source ONNX. Calibration choices affect accuracy; measure held-out accuracy and
inspect the engine's layer precisions. The builder also accepts `--precision fp8`
for a separately prepared FP8 Q/DQ graph, but this helper generates INT8 only.
