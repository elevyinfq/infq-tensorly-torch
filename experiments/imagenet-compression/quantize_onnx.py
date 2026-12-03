"""Calibrate a ResNet ONNX model with hash-verified images and export INT8 Q/DQ.

Requires the optional ``onnx``, ``onnxruntime``, ``torchvision``, Pillow and
NumPy packages. The ONNX input must be the batch-one FP32 NCHW export used for
deployment; the manifest must be disjoint from any held-out evaluation set.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import tempfile


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--onnx", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--model", choices=["resnet18", "wide_resnet101_2"], required=True)
    parser.add_argument("--samples", type=int, default=128)
    args = parser.parse_args()
    if args.output.resolve() in {args.onnx.resolve(), args.manifest.resolve(), args.report.resolve()}:
        parser.error("output must be separate from input and report paths")
    if args.report.resolve() in {args.onnx.resolve(), args.manifest.resolve()}:
        parser.error("report must be separate from input paths")
    if os.path.lexists(args.output) or os.path.lexists(args.report):
        parser.error("output and report paths must not already exist")
    import numpy as np
    import onnx
    import onnxruntime as ort
    import torch
    import torchvision
    from onnxruntime.quantization import (
        CalibrationDataReader, CalibrationMethod, QuantFormat, QuantType, quantize_static,
    )
    from PIL import Image
    from torchvision import models

    examples = json.loads(args.manifest.read_text())["examples"]
    if not 1 <= args.samples <= len(examples):
        parser.error("samples must be between 1 and the manifest size")
    selected = [examples[i * len(examples) // args.samples] for i in range(args.samples)]
    data_root = args.data_dir.resolve()
    for row in selected:
        path = (data_root / row["path"]).resolve()
        if not path.is_relative_to(data_root):
            raise ValueError(f"image escapes data directory: {row['path']}")
        if sha256(path) != row["sha256"]:
            raise ValueError(f"image hash mismatch: {row['path']}")
    source = onnx.load(args.onnx)
    initializers = {item.name for item in source.graph.initializer}
    inputs = [item for item in source.graph.input if item.name not in initializers]
    if len(inputs) != 1:
        raise ValueError("expected a single ONNX input")
    tensor_type = inputs[0].type.tensor_type
    dims = tensor_type.shape.dim
    if (tensor_type.elem_type != onnx.TensorProto.FLOAT or
            len(dims) != 4 or any(not dim.HasField("dim_value") for dim in dims) or
            [dim.dim_value for dim in dims] != [1, 3, 224, 224]):
        raise ValueError("expected a static FP32 NCHW input with shape 1x3x224x224")
    input_name = inputs[0].name
    weights = (models.ResNet18_Weights if args.model == "resnet18"
               else models.Wide_ResNet101_2_Weights).IMAGENET1K_V1
    transform = weights.transforms()

    class Reader(CalibrationDataReader):
        def __init__(self):
            self.position = 0

        def get_next(self):
            if self.position >= len(selected):
                return None
            row = selected[self.position]
            self.position += 1
            with Image.open(data_root / row["path"]) as image:
                tensor = transform(image.convert("RGB")).numpy()[None]
            return {input_name: tensor.astype(np.float32)}

    with tempfile.NamedTemporaryFile(prefix=f".{args.output.name}.", suffix=".onnx", dir=args.output.parent) as onnx_tmp, \
            tempfile.NamedTemporaryFile(mode="w", prefix=f".{args.report.name}.", dir=args.report.parent) as report_tmp:
        temporary = Path(onnx_tmp.name)
        quantize_static(
            args.onnx, temporary, Reader(), quant_format=QuantFormat.QDQ,
            op_types_to_quantize=["Conv", "Gemm"], per_channel=True,
            activation_type=QuantType.QInt8, weight_type=QuantType.QInt8,
            calibrate_method=CalibrationMethod.MinMax, calibration_providers=["CPUExecutionProvider"],
            extra_options={"ActivationSymmetric": True, "WeightSymmetric": True, "QuantizeBias": False},
        )
        onnx.checker.check_model(str(temporary))
        report = {
            "model": args.model, "weights_preprocessing": "torchvision IMAGENET1K_V1",
            "script_sha256": sha256(Path(__file__)),
            "source_onnx_sha256": sha256(args.onnx), "output_onnx_sha256": sha256(temporary),
            "manifest_sha256": sha256(args.manifest), "samples": len(selected),
            "selection": "uniformly spaced manifest indices, floor(i * N / samples)",
            "calibration_images": [{"path": row["path"], "sha256": row["sha256"]} for row in selected],
            "quantization": "Q/DQ signed INT8; symmetric per-tensor activation and per-channel weight; floating biases; min/max CPU calibration",
            "onnx_version": onnx.__version__, "onnxruntime_version": ort.__version__,
            "torch_version": torch.__version__, "torchvision_version": torchvision.__version__,
        }
        report_tmp.write(json.dumps(report, indent=2) + "\n")
        report_tmp.flush()
        # Both links fail rather than replace a file created by another process.
        os.link(temporary, args.output)
        try:
            os.link(report_tmp.name, args.report)
        except OSError:
            args.output.unlink()
            raise
    print(json.dumps({k: v for k, v in report.items() if k != "calibration_images"}), flush=True)


if __name__ == "__main__":
    main()
