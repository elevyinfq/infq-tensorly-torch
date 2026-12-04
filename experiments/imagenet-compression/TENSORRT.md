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

## Native request benchmark

The standalone C++ runner loads a local TensorRT plan with static, device-resident
linear FP32 `input` and `output` tensors of shapes `[1, 3, 224, 224]` and
`[1, 1000]`. Build a compatible plan using the commands above. This tool builds
independently from the Python package on Linux. Supply a C++17 host compiler
and TensorRT and CUDA headers that match the linked libraries.

```bash
export TRT_INCLUDE=/path/to/tensorrt/include
export TRT_LIBRARY=/path/to/tensorrt/lib/libnvinfer.so.10
export CUDA_INCLUDE=/path/to/cuda/include
export CUDA_RUNTIME=/path/to/cuda/lib64/libcudart.so.12

NATIVE_SOURCE=experiments/imagenet-compression/native_tensorrt
NATIVE_BUILD="$PWD/build/native-tensorrt"
bash "$NATIVE_SOURCE/build.sh" "$NATIVE_BUILD"
sha256sum "$PLAN"
CUDA_VISIBLE_DEVICES="$GPU" "$NATIVE_BUILD/native-trt" "$PLAN" > "$NATIVE_REPORT"
```

`CXX` selects the compiler and defaults to `g++`. If the CUDA runtime and
compiler headers are installed separately, set `CUDA_COMPILER_INCLUDE` to
the directory containing `crt/host_defines.h`. The build uses the local SDK
library directories at runtime. Set `GPU` to a CUDA-visible GPU identifier
for the run. Record the GPU, driver, plan hash and the TensorRT and CUDA
versions with the result.

After warm-up, the standalone reports 600 synchronized wall-time samples per
mode in microseconds.

| Mode | Request |
|---|---|
| `direct` | Replay the graph using its prefilled input |
| `outside_copy` | Submit a device copy followed by graph replay |
| `captured_copy` | Replay one of two graphs with fixed copy source addresses |
| `update_copy_pointer` | Update the copy source address and replay one graph |

The runner checks all modes against uncaptured TensorRT on two distinct inputs
by comparing the FP32 logit bytes. During timing, copied modes alternate source
addresses containing identical values. Each sample includes submission and
stream synchronization. Preprocessing, producer writes, and host transfer of
logits are outside the measurement. The output buffer is reused on the next
request. Set `NATIVE_TRT_WAIT_POLICY` to `auto`, `spin` or `blocking` in fresh
processes to compare CUDA completion policies.

The optional Python host comparison reuses the native graphs through
`ctypes`. It checks logit bytes on both validation inputs before measuring
C++ timing, one Python-to-C++ call, and Python CUDA API calls. To also time
the PyTorch CUDA graph wrapper, add `--compare-torch` using the optional
PyTorch/TensorRT environment described above.

```bash
CUDA_VISIBLE_DEVICES="$GPU" python "$NATIVE_SOURCE/compare_hosts.py" "$PLAN" "$HOST_REPORT" \
  --native-library "$NATIVE_BUILD/libnative-trt.so" --cuda-runtime "$CUDA_RUNTIME"
```

Use a new `HOST_REPORT` path. The report records plan provenance, raw timings,
p50 and p95, and paired deltas with the C++ timer on the same request mode.

## Optional routed JPEG benchmark

`routed_jpeg/bench.py` compares a PIL/native CPU preprocessing baseline
with a conservative nvJPEG route on the same static TensorRT plan. Use
linear device FP32 tensors named `input` and `output` with shapes
`[1, 3, 224, 224]` and `[1, 1000]`. Supply a local plan and a JSON manifest
with an `examples` array.
Each row contains `path` relative to the image root and its `sha256` digest.
The benchmark preloads and verifies the JPEG bytes before timing.

Use the optional PyTorch, torchvision and TensorRT environment above, plus
NumPy and Pillow. Build the two native libraries on Linux with a C++17 host
compiler, CUDA toolkit and matching nvJPEG development library. Choose the
CUDA architecture of the benchmark GPU. Hardware support is queried at
runtime. [NVIDIA nvJPEG documentation](https://docs.nvidia.com/cuda/archive/12.8.1/nvjpeg/index.html)

```bash
export NVCC=/path/to/cuda/bin/nvcc
export CUDA_ARCH=sm_120
export NVJPEG_INCLUDE=/path/to/cuda/include
export NVJPEG_LIBRARY=/path/to/cuda/lib64/libnvjpeg.so
export CUDA_RUNTIME=/path/to/cuda/lib64/libcudart.so.12

JPEG_SOURCE=experiments/imagenet-compression/routed_jpeg
JPEG_BUILD="$PWD/build/routed-jpeg"
bash "$JPEG_SOURCE/build.sh" "$JPEG_BUILD"
CUDA_VISIBLE_DEVICES="$GPU" python "$JPEG_SOURCE/bench.py" \
  --plan "$PLAN" --manifest "$MANIFEST" --image-root "$IMAGE_ROOT" \
  --build-dir "$JPEG_BUILD" --report "$JPEG_REPORT" --check-agreement
```

The hardware route requires RGB 4:4:4 JPEG, EXIF orientation 1, no ICC
profile, both dimensions at most 2048, and a positive hardware support
probe. Ineligible and explicitly unsupported JPEGs use the PIL/native CPU
path. Unexpected decode errors surface. Both the CPU baseline and fallback
preserve stored orientation, including for EXIF-tagged inputs, and follow
torchvision's V1 short-edge resize, center crop, and normalization.

The timed endpoint is a serial request from preloaded JPEG bytes to
synchronized pinned host logits. It includes header and routing checks on
the selected path, decode, crop, normalization, transfers, TensorRT graph
replay, and completion. File I/O, byte preloading and staging, graph setup,
and output consumers are outside timing. The JSON report contains the raw
paired samples, route counts, medians and nearest-rank p95 by arm and route.
For `n` values, p95 uses the sorted sample at zero-based index
`ceil(0.95 × n) − 1`.

`--check-agreement` runs an untimed V1 and logit comparison on the supplied
images. Hardware JPEG decode and resizing can change pixels, logits, and
top-k decisions. The agreement and serial latency report applies to the
supplied inputs and hardware. Held-out accuracy, service throughput, and
production input distributions require separate measurements.

## Optional Q/DQ–ReLU graph rewrite

`commute_qdq_relu.py` is a separate opt-in postprocessing step. It does not change
`quantize_onnx.py` or its output by default, and never overwrites its input or an
existing output. The tool recognizes a single-use Q → DQ → ReLU → Q chain when
the first Q and DQ share a positive scalar FP32 scale and scalar signed INT8
zero point 0, and moves the ReLU immediately before the first Q. For finite
activations, ReLU commutes with that symmetric Q/DQ; all weights and quantization
parameters remain unchanged. Only opset 17 models without nested graphs or local functions are accepted,
and affected activations must infer as FP32. Numeric equality does not promise
bitwise equality (including signed zero). Unsafe or unsupported chains are skipped. Both
original and rewritten graphs are checked by ONNX, and a JSON report records
input/output SHA256 and the transformed node names. Passing expected digests and
an expected count makes reproduction fail closed if the graph is different. The
input must be a self-contained ONNX file; external tensor data is rejected so
the recorded input digest covers the complete model.

```bash
python experiments/imagenet-compression/commute_qdq_relu.py \
  --onnx "$INT8_ONNX" --output "$REWRITTEN_ONNX" --report "$REWRITE_REPORT"
python experiments/imagenet-compression/tensorrt_resnet.py build \
  --model "$MODEL" --weights "$WEIGHTS" --onnx "$REWRITTEN_ONNX" \
  --plan "$REWRITTEN_PLAN" --report "$REWRITTEN_BUILD_REPORT" --precision int8
```

The ONNX algebra does **not** imply identical TensorRT logits: precision,
fusions and tactics can change when an engine is built. Evaluate the resulting
plan independently against both the original INT8 plan and matching stock model,
and benchmark the same input-copy and request boundary. A graph digest alone
does not identify a built plan; tactics and timings may change across rebuilds,
versions and hardware. This is not a change to the default released engine.

### Experimental expanded JPEG policy

The routed JPEG benchmark defaults to `--jpeg-policy conservative`. The optional
Build the separate decoder explicitly with `JPEG_BUILD_EXPANDED=1` when running
`routed_jpeg/build.sh`. `--jpeg-policy expanded` selects that library with a hard 4096-pixel
limit and hardware interpolation for supported baseline RGB 4:2:0 and 4:2:2
JPEGs; 4:4:4 uses the default hardware decoder. It retains the orientation-1,
no-ICC, JPEG support-probe and V1 non-transposing CPU fallback rules. Expanded
preprocessing can change pixels and predictions, so evaluate it on representative
data before choosing it. This option is an experiment, not a guarantee of
accuracy or a replacement for format-specific validation.

Each expanded instance allocates one shared 4096×4096×3 byte RGB buffer and one
4096×224×3 byte intermediate, totaling 53,084,160 explicit device bytes, in
addition to engine, graph I/O, decoder state and opaque CUDA/nvJPEG workspace.
The two decoder streams synchronize before returning; the owning instance must
remain alive through each request and must not be used concurrently or
reentrantly. It releases both decoders before freeing shared scratch. A CUDA
allocation failure during creation selects the existing CPU path for the
instance; unsupported JPEGs fall back per request. Other initialization errors
and failed stream synchronization are reported rather than silently treated as
safe fallback. Memory demand and cold initialization are excluded from the
warm request timings. Report p95 uses nearest-rank `ceil(0.95*n) - 1` in the
sorted samples; raw samples are also retained.
