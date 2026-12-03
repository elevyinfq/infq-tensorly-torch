"""Reproducible, fresh-process, batch-one ResNet inference benchmark.

Pretrained weights must already be in the torch hub cache. No MLflow or download
is used. See README for measurement boundaries and accuracy interpretation.
"""
import argparse
import copy
from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import statistics
import subprocess
import sys
import tempfile
import time


def parse_variant(value):
    fields = value.split(":")
    if (len(fields) not in (4, 5) or not fields[0] or fields[1] not in ("fp32", "fp16", "bf16")
            or fields[2] not in ("nchw", "channels_last")
            or fields[3] not in ("eager", "compile", "graph", "compile_graph")
            or (len(fields) == 5 and fields[4] not in ("plain", "fold"))):
        raise argparse.ArgumentTypeError("variant must be name:precision:layout:execution[:plain|fold]")
    if len(fields) == 4:
        fields.append("plain")
    return dict(zip(("name", "precision", "layout", "execution", "normalization"), fields))


def rotated_order(names, iteration, process_index=0):
    offset = (iteration + process_index) % len(names)
    return names[offset:] + names[:offset]


def summarize(samples):
    q = statistics.quantiles(samples, n=4, method="inclusive")
    p95 = statistics.quantiles(samples, n=100, method="inclusive")[94]
    return {"median_ms": statistics.median(samples), "p25_ms": q[0], "p75_ms": q[2], "p95_ms": p95}


def build_parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", choices=("resnet18", "wide_resnet101_2"), required=True)
    p.add_argument("--variant", type=parse_variant, action="append", required=True,
                   help="Repeat for each name:precision:layout:execution[:plain|fold]")
    p.add_argument("--output", type=Path, required=True, help="New JSON file; existing files are never overwritten")
    p.add_argument("--weights", choices=("v1", "v2", "random"), default="v1")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--warmup", type=int, default=30)
    p.add_argument("--repeats", type=int, default=100)
    p.add_argument("--processes", type=int, default=3)
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--tf32", action="store_true")
    p.add_argument("--cudnn-benchmark", action="store_true")
    p.add_argument("--deterministic", action="store_true")
    p.add_argument("--data-dir", type=Path)
    p.add_argument("--manifest", type=Path)
    p.add_argument("--eval-batch-size", type=int, default=16)
    p.add_argument("--worker-index", type=int, help=argparse.SUPPRESS)
    return p


def validate_args(p, args):
    if args.threads < 1 or args.warmup < 1 or args.repeats < 2 or args.processes < 1 or args.eval_batch_size < 1:
        p.error("threads, warmup, processes and eval-batch-size must be positive; repeats must be at least 2")
    if any(v["name"] == "stock" for v in args.variant):
        p.error("variant name stock is reserved for the accuracy reference")
    if len({v["name"] for v in args.variant}) != len(args.variant):
        p.error("variant names must be unique")
    if bool(args.data_dir) != bool(args.manifest):
        p.error("--data-dir and --manifest must be supplied together")
    if args.weights == "v2" and args.model == "resnet18":
        p.error("ResNet18 has no V2 checkpoint")
    if args.weights == "random" and args.manifest:
        p.error("random weights cannot establish pretrained accuracy")
    if args.output.exists():
        p.error("--output already exists")


def provenance(torch, device):
    packages = {}
    for name in ("torch", "torchvision", "numpy"):
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None
    root = Path(__file__).resolve().parents[2]
    def git(*args):
        try:
            return subprocess.check_output(["git", *args], cwd=root, text=True, stderr=subprocess.DEVNULL).strip()
        except (OSError, subprocess.CalledProcessError):
            return None
    info = {"python": sys.version, "platform": platform.platform(), "packages": packages,
            "torch_cuda": torch.version.cuda, "cudnn": torch.backends.cudnn.version(),
            "device": str(device), "threads": torch.get_num_threads(),
            "interop_threads": torch.get_num_interop_threads(),
            "cpu_affinity": sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None,
            "revision": git("rev-parse", "HEAD"), "working_tree_status": git("status", "--porcelain"),
            "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
            "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG"), "pid": os.getpid(),
            "backend": {"matmul_tf32": torch.backends.cuda.matmul.allow_tf32,
                        "cudnn_tf32": torch.backends.cudnn.allow_tf32,
                        "cudnn_benchmark": torch.backends.cudnn.benchmark,
                        "cudnn_deterministic": torch.backends.cudnn.deterministic,
                        "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
                        "matmul_precision": torch.get_float32_matmul_precision()}}
    if device.type == "cuda":
        props = torch.cuda.get_device_properties(device)
        info["gpu"] = {"name": props.name, "compute_capability": [props.major, props.minor],
                       "total_memory": props.total_memory, "uuid": str(getattr(props, "uuid", None))}
        try:
            info["nvidia_smi"] = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=index,uuid,name,driver_version,power.limit,clocks.current.sm,clocks.current.memory,temperature.gpu", "--format=csv,noheader"],
                text=True, stderr=subprocess.DEVNULL).strip()
        except (OSError, subprocess.CalledProcessError):
            info["nvidia_smi"] = None
    return info


def fold_resnet_batch_norm(torch, model):
    """Fuse eval-mode ResNet convolutions and batch norms, including shortcuts.

    Mutates the supplied model. Call before casting weights to deployment precision.
    """
    if model.training:
        raise ValueError("batch norm folding requires eval mode")
    for module in model.modules():
        for suffix in ("1", "2", "3"):
            conv_name, bn_name = "conv" + suffix, "bn" + suffix
            conv, bn = getattr(module, conv_name, None), getattr(module, bn_name, None)
            if isinstance(conv, torch.nn.Conv2d) and isinstance(bn, torch.nn.BatchNorm2d):
                setattr(module, conv_name, torch.nn.utils.fusion.fuse_conv_bn_eval(conv, bn))
                setattr(module, bn_name, torch.nn.Identity())
        if isinstance(module, torch.nn.Sequential):
            for i in range(len(module) - 1):
                if isinstance(module[i], torch.nn.Conv2d) and isinstance(module[i + 1], torch.nn.BatchNorm2d):
                    module[i] = torch.nn.utils.fusion.fuse_conv_bn_eval(module[i], module[i + 1])
                    module[i + 1] = torch.nn.Identity()
    return model


def prepare_runner(torch, model, variant, base_input, device):
    dtype = {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}[variant["precision"]]
    memory_format = torch.channels_last if variant["layout"] == "channels_last" else torch.contiguous_format
    model = copy.deepcopy(model).eval()
    if variant["normalization"] == "fold":
        model = fold_resnet_batch_norm(torch, model)
    model = model.to(device=device, dtype=dtype, memory_format=memory_format).eval()
    inputs = base_input.to(device=device, dtype=dtype, memory_format=memory_format).clone(memory_format=memory_format)
    execution = variant["execution"]
    if "compile" in execution:
        model = torch.compile(model, options={"triton.cudagraphs": False})
    graph = None
    source = inputs
    if "graph" in execution:
        # Replay consumes a fixed capture buffer; source is a separate request.
        source = inputs.clone(memory_format=memory_format)
        if device.type != "cuda":
            raise ValueError("CUDA graphs require a CUDA device")
        # Compilation and lazy setup must happen before capture, on a side stream.
        stream = torch.cuda.Stream(device=device)
        stream.wait_stream(torch.cuda.current_stream(device))
        with torch.cuda.stream(stream):
            for _ in range(3):
                model(inputs)
        torch.cuda.current_stream(device).wait_stream(stream)
        torch.cuda.synchronize(device)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            output = model(inputs)
        def forward():
            inputs.copy_(source)
            graph.replay()
            return output
    else:
        def forward():
            return model(inputs)
    return {"model": model, "input": inputs, "source": source, "forward": forward, "graph": graph, "dtype": dtype,
            "memory_format": memory_format}


def measure_one(torch, runner, device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    start = time.perf_counter_ns()
    runner["forward"]()
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    wall = (time.perf_counter_ns() - start) / 1e6
    event_ms = None
    if device.type == "cuda":
        # A separate invocation keeps event instrumentation out of wall time.
        begin, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        begin.record()
        runner["forward"]()
        end.record()
        end.synchronize()
        event_ms = begin.elapsed_time(end)
    return wall, event_ms


@contextmanager
def stock_reference_backend(torch):
    """Apply the historical FP32 evaluation settings, then restore candidate flags."""
    saved = {"precision": torch.get_float32_matmul_precision(),
             "matmul_tf32": torch.backends.cuda.matmul.allow_tf32,
             "cudnn_tf32": torch.backends.cudnn.allow_tf32,
             "benchmark": torch.backends.cudnn.benchmark,
             "cudnn_deterministic": torch.backends.cudnn.deterministic,
             "deterministic": torch.are_deterministic_algorithms_enabled(),
             "warn_only": torch.is_deterministic_algorithms_warn_only_enabled()}
    try:
        torch.set_float32_matmul_precision("highest")
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        torch.use_deterministic_algorithms(True)
        yield
    finally:
        # Precision and matmul TF32 interact; restore precision first, then the flag.
        torch.set_float32_matmul_precision(saved["precision"])
        torch.backends.cuda.matmul.allow_tf32 = saved["matmul_tf32"]
        torch.backends.cudnn.allow_tf32 = saved["cudnn_tf32"]
        torch.backends.cudnn.benchmark = saved["benchmark"]
        torch.backends.cudnn.deterministic = saved["cudnn_deterministic"]
        torch.use_deterministic_algorithms(saved["deterministic"], warn_only=saved["warn_only"])


def evaluate_variants(torch, experiment, args, weights, stock, runners, device):
    manifest, raw = experiment.read_manifest(args.data_dir, args.manifest)
    loader = experiment.make_loader(args.data_dir, manifest, weights.transforms(), batch_size=args.eval_batch_size)
    metrics = {name: {"top1_correct": 0, "top5_correct": 0, "examples": 0, "agrees_with_stock": 0}
               for name in ["stock", *runners]}
    paired = {name: {"both_correct": 0, "stock_only_correct": 0,
                     "variant_only_correct": 0, "both_incorrect": 0} for name in runners}
    for images, labels in loader:
        for image, label in zip(images.split(1), labels.split(1)):
            label = label.to(device)
            # Match run_experiment.configure_runtime for the stock reference.
            with stock_reference_backend(torch):
                reference = stock(image.to(device))
            stock_predictions = reference.topk(5, dim=1).indices[:, 0]
            outputs = {"stock": reference}
            for name, runner in runners.items():
                x = image.to(device=device, dtype=runner["dtype"], memory_format=runner["memory_format"])
                if runner["graph"] is None:
                    outputs[name] = runner["model"](x)
                else:
                    runner["source"].copy_(x)
                    outputs[name] = runner["forward"]().clone()
            stock_correct = bool((stock_predictions == label).item())
            for name, logits in outputs.items():
                one, five, count = experiment.prediction_counts(logits, label)
                m = metrics[name]
                m["top1_correct"] += one
                m["top5_correct"] += five
                m["examples"] += count
                m["agrees_with_stock"] += int((logits.topk(5, dim=1).indices[:, 0] == stock_predictions).sum())
                if name != "stock":
                    key = ("both_correct" if one and stock_correct else
                           "stock_only_correct" if stock_correct else
                           "variant_only_correct" if one else "both_incorrect")
                    paired[name][key] += 1
    for m in metrics.values():
        m["top1_percent"] = 100 * m["top1_correct"] / m["examples"]
        m["top5_percent"] = 100 * m["top5_correct"] / m["examples"]
        m["prediction_agreement_percent"] = 100 * m["agrees_with_stock"] / m["examples"]
    return {"manifest": str(args.manifest.resolve()), "manifest_sha256": hashlib.sha256(raw).hexdigest(),
            "dataset_dir": str(args.data_dir.resolve()),
            "stock_backend": {"precision": "highest", "matmul_tf32": False, "cudnn_tf32": False,
                              "cudnn_benchmark": False, "cudnn_deterministic": True,
                              "deterministic_algorithms": True,
                              "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG")},
            "metrics": metrics, "paired_top1": paired}


def worker(args):
    # Set before the first CUDA operation; preserve an explicit caller value.
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    import torch
    import run_experiment as experiment
    from torchvision import models

    device = torch.device(args.device)
    if device.type not in ("cpu", "cuda") or (device.type == "cuda" and not torch.cuda.is_available()):
        raise ValueError(f"Requested device {device} is unavailable or unsupported")
    if device.type == "cuda":
        torch.cuda.set_device(device)
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    torch.manual_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = args.tf32
    torch.backends.cudnn.allow_tf32 = args.tf32
    torch.backends.cudnn.benchmark = args.cudnn_benchmark
    torch.backends.cudnn.deterministic = args.deterministic
    torch.use_deterministic_algorithms(args.deterministic)
    config = {"model": f"torchvision.{args.model}", "weights": experiment.MODEL_SPECS[f"torchvision.{args.model}"]["weights"]}
    if args.weights == "v2":
        config["weights"] = config["weights"].replace("IMAGENET1K_V1", "IMAGENET1K_V2")
    if args.weights == "random":
        stock = getattr(models, args.model)(weights=None).to(device).eval()
        weight_info, weights = {"identifier": "random", "seed": args.seed}, None
    else:
        path, weight_info = experiment.cached_weights(config)
        stock, _ = experiment.load_cached_baseline(path, device, config)
        weights = experiment.selected_weights(config)
    # A CPU generator yields identical input bytes across devices and processes.
    input_cpu = torch.randn((1, 3, 224, 224), generator=torch.Generator().manual_seed(args.seed + 1))
    input_hash = hashlib.sha256(input_cpu.numpy().tobytes()).hexdigest()
    base_input = input_cpu.to(device)
    with torch.inference_mode():
        runners = {v["name"]: prepare_runner(torch, stock, v, base_input, device) for v in args.variant}
        names = list(runners)
        for i in range(args.warmup):
            for name in rotated_order(names, i, args.worker_index):
                runners[name]["forward"]()
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        samples = []
        for i in range(args.repeats):
            for position, name in enumerate(rotated_order(names, i, args.worker_index)):
                wall, event = measure_one(torch, runners[name], device)
                replay_wall = replay_event = None
                if runners[name]["graph"] is not None:
                    replay_wall, replay_event = measure_one(torch, {"forward": runners[name]["graph"].replay}, device)
                samples.append({"iteration": i, "position": position, "variant": name,
                                "wall_ms": wall, "cuda_event_ms": event,
                                "graph_replay_wall_ms": replay_wall, "graph_replay_cuda_event_ms": replay_event})
        summary = {name: {"wall": summarize([s["wall_ms"] for s in samples if s["variant"] == name]),
                          "cuda_event": summarize([s["cuda_event_ms"] for s in samples if s["variant"] == name])
                          if device.type == "cuda" else None,
                          "graph_replay_wall": summarize([s["graph_replay_wall_ms"] for s in samples if s["variant"] == name])
                          if runners[name]["graph"] is not None else None,
                          "graph_replay_cuda_event": summarize([s["graph_replay_cuda_event_ms"] for s in samples if s["variant"] == name])
                          if runners[name]["graph"] is not None else None} for name in names}
        old_matmul, old_cudnn = torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32
        torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
        try:
            reference = stock(base_input).float()
        finally:
            torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = old_matmul, old_cudnn
        agreement = {}
        for name, runner in runners.items():
            output = runner["forward"]()
            difference = (output.float() - reference).abs()
            agreement[name] = {"finite": bool(torch.isfinite(output).all().item()),
                               "max_abs_error": float(difference.max().item()),
                               "mean_abs_error": float(difference.mean().item()),
                               "top1_matches": bool((output.topk(5, dim=1).indices[:, 0] ==
                                                     reference.topk(5, dim=1).indices[:, 0]).all().item())}
        accuracy = evaluate_variants(torch, experiment, args, weights, stock, runners, device) if args.manifest else None
    return {"process_index": args.worker_index, "started_utc": args.started_utc,
            "completed_utc": datetime.now(timezone.utc).isoformat(), "environment": provenance(torch, device),
            "weights": weight_info, "input_sha256": input_hash, "samples": samples,
            "summary": summary, "output_agreement": agreement, "accuracy": accuracy}


def main(argv=None):
    p = build_parser()
    args = p.parse_args(argv)
    validate_args(p, args)
    args.started_utc = datetime.now(timezone.utc).isoformat()
    if args.worker_index is not None:
        record = worker(args)
    else:
        original = list(sys.argv[1:] if argv is None else argv)
        with tempfile.TemporaryDirectory(prefix="resnet-latency-") as directory:
            records = []
            for i in range(args.processes):
                path = Path(directory) / f"worker-{i}.json"
                # Last --output wins when argparse sees the original and worker paths.
                command = [sys.executable, str(Path(__file__).resolve()), *original,
                           "--output", str(path), "--worker-index", str(i)]
                print(f"Starting process {i + 1}/{args.processes}", flush=True)
                subprocess.run(command, check=True)
                records.append(json.loads(path.read_text()))
        record = {"schema_version": 1, "command": [sys.executable, str(Path(__file__).resolve()), *original],
                  "settings": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()
                               if k not in ("worker_index", "started_utc")},
                  "started_utc": args.started_utc, "completed_utc": datetime.now(timezone.utc).isoformat(),
                  "processes": records}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as stream:
        json.dump(record, stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
