"""CPU/offline checks for the standalone latency harness."""
import importlib.util
from pathlib import Path
import subprocess
import sys

import pytest


SCRIPT = Path(__file__).resolve().parents[1] / "resnet_latency.py"
spec = importlib.util.spec_from_file_location("resnet_latency", SCRIPT)
bench = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bench)


def test_parse_and_balanced_rotation():
    assert bench.parse_variant("baseline:fp32:nchw:eager") == {
        "name": "baseline", "precision": "fp32", "layout": "nchw", "execution": "eager", "normalization": "plain"}
    with pytest.raises(Exception):
        bench.parse_variant("bad:fp32:nchw:unknown")
    names = ["a", "b", "c"]
    orders = [bench.rotated_order(names, i) for i in range(3)]
    assert orders == [["a", "b", "c"], ["b", "c", "a"], ["c", "a", "b"]]
    assert bench.rotated_order(names, 0, 1) == orders[1]
    assert bench.summarize([1, 2, 3, 4, 5]) == {
        "median_ms": 3, "p25_ms": 2, "p75_ms": 4, "p95_ms": pytest.approx(4.8)}
    assert bench.summarize([1, 3])["p95_ms"] == pytest.approx(2.9)


def test_invalid_invocations_are_rejected(tmp_path):
    parser = bench.build_parser()
    args = parser.parse_args(["--model", "resnet18", "--output", str(tmp_path / "x"),
                              "--variant", "x:fp32:nchw:eager", "--variant", "x:fp16:nchw:eager"])
    with pytest.raises(SystemExit):
        bench.validate_args(parser, args)
    args = parser.parse_args(["--model", "resnet18", "--output", str(tmp_path / "x"),
                              "--variant", "x:fp32:nchw:eager", "--data-dir", str(tmp_path)])
    with pytest.raises(SystemExit):
        bench.validate_args(parser, args)


def test_fresh_process_cpu_execution(tmp_path):
    pytest.importorskip("torch")
    pytest.importorskip("torchvision")
    output = tmp_path / "results.json"
    command = [sys.executable, str(SCRIPT), "--model", "resnet18", "--weights", "random",
               "--device", "cpu", "--threads", "1", "--warmup", "1", "--repeats", "2",
               "--processes", "2", "--variant", "a:fp32:nchw:eager", "--variant", "b:fp32:channels_last:eager",
               "--output", str(output)]
    subprocess.run(command, check=True, timeout=120)
    import json
    data = json.loads(output.read_text())
    assert len(data["processes"]) == 2
    assert len({item["environment"]["pid"] for item in data["processes"]}) == 2
    assert len({item["input_sha256"] for item in data["processes"]}) == 1
    for process in data["processes"]:
        assert len(process["samples"]) == 4
        assert all(sample["wall_ms"] > 0 and sample["cuda_event_ms"] is None for sample in process["samples"])
        assert all(item["finite"] and item["top1_matches"] for item in process["output_agreement"].values())
    before = output.read_bytes()
    assert subprocess.run(command, capture_output=True, timeout=30).returncode != 0
    assert output.read_bytes() == before


def test_accuracy_and_agreement_use_same_top1_for_fp16_ties(tmp_path, monkeypatch):
    import torch
    import run_experiment as experiment
    from types import SimpleNamespace

    # On CPU topk selects class 1 for this tie while argmax selects class 0.
    tied = torch.tensor([[1, 1, 0, 0, 0, 0]], dtype=torch.float16)
    if tied.argmax(1).item() == tied.topk(5, dim=1).indices[0, 0].item():
        pytest.skip("this CPU backend resolves the test tie identically")
    reference = torch.tensor([[2, 1, 0, 0, 0, 0]], dtype=torch.float32)
    monkeypatch.setattr(experiment, "read_manifest", lambda *_: ({}, b"manifest"))
    monkeypatch.setattr(experiment, "make_loader", lambda *_args, **_kwargs: [
        (torch.zeros((1, 3, 2, 2)), torch.tensor([0]))])
    args = SimpleNamespace(data_dir=tmp_path, manifest=tmp_path / "manifest.json", eval_batch_size=1)
    weights = SimpleNamespace(transforms=lambda: None)
    runner = {"model": lambda _: tied, "graph": None, "dtype": torch.float16,
              "memory_format": torch.contiguous_format}
    result = bench.evaluate_variants(torch, experiment, args, weights, lambda _: reference,
                                     {"candidate": runner}, torch.device("cpu"))
    assert result["metrics"]["stock"]["top1_correct"] == 1
    assert result["metrics"]["candidate"]["top1_correct"] == 0
    assert result["metrics"]["candidate"]["agrees_with_stock"] == 0
    assert result["paired_top1"]["candidate"] == {
        "both_correct": 0, "stock_only_correct": 1, "variant_only_correct": 0, "both_incorrect": 0}


def test_stock_reference_backend_restores_candidate_flags_on_exception():
    import torch

    def flags():
        return (torch.get_float32_matmul_precision(), torch.backends.cuda.matmul.allow_tf32,
                torch.backends.cudnn.allow_tf32, torch.backends.cudnn.benchmark,
                torch.backends.cudnn.deterministic, torch.are_deterministic_algorithms_enabled(),
                torch.is_deterministic_algorithms_warn_only_enabled())

    original = flags()
    try:
        torch.set_float32_matmul_precision("high")
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True
        torch.backends.cudnn.deterministic = False
        torch.use_deterministic_algorithms(False, warn_only=True)
        candidate = flags()
        with pytest.raises(RuntimeError, match="test failure"):
            with bench.stock_reference_backend(torch):
                assert flags() == ("highest", False, False, False, True, True, False)
                raise RuntimeError("test failure")
        assert flags() == candidate
    finally:
        torch.set_float32_matmul_precision(original[0])
        torch.backends.cuda.matmul.allow_tf32 = original[1]
        torch.backends.cudnn.allow_tf32 = original[2]
        torch.backends.cudnn.benchmark = original[3]
        torch.backends.cudnn.deterministic = original[4]
        torch.use_deterministic_algorithms(original[5], warn_only=original[6])


def test_fold_resnet_conv_bn_preserves_output_and_shortcuts():
    import copy
    torch = pytest.importorskip("torch")
    models = pytest.importorskip("torchvision.models")
    torch.manual_seed(91)
    torch.set_num_threads(1)
    model = models.resnet18(weights=None).eval()
    # Nontrivial running statistics and affine parameters make this a real fusion check.
    for module in model.modules():
        if isinstance(module, torch.nn.BatchNorm2d):
            module.running_mean.copy_(torch.randn_like(module.running_mean))
            module.running_var.copy_(torch.rand_like(module.running_var) + 0.5)
            module.weight.data.copy_(torch.rand_like(module.weight) + 0.5)
            module.bias.data.copy_(torch.randn_like(module.bias))
    fused = bench.fold_resnet_batch_norm(torch, copy.deepcopy(model)).to(memory_format=torch.channels_last)
    assert not any(isinstance(m, torch.nn.BatchNorm2d) for m in fused.modules())
    assert isinstance(fused.layer2[0].downsample[1], torch.nn.Identity)
    assert fused.conv1.weight.is_contiguous(memory_format=torch.channels_last)
    x = torch.randn(1, 3, 64, 64)
    with torch.inference_mode():
        torch.testing.assert_close(fused(x), model(x), rtol=1e-4, atol=2e-4)
    with pytest.raises(ValueError):
        bench.fold_resnet_batch_norm(torch, model.train())


def test_bottleneck_conv_bn_fusion():
    import copy
    torch = pytest.importorskip("torch")
    models = pytest.importorskip("torchvision.models.resnet")
    torch.set_num_threads(1)
    shortcut = torch.nn.Sequential(torch.nn.Conv2d(64, 256, 1, bias=False), torch.nn.BatchNorm2d(256))
    block = models.Bottleneck(64, 64, downsample=shortcut).eval()
    folded = bench.fold_resnet_batch_norm(torch, copy.deepcopy(block))
    assert not any(isinstance(m, torch.nn.BatchNorm2d) for m in folded.modules())
    x = torch.randn(1, 64, 8, 8)
    with torch.inference_mode():
        torch.testing.assert_close(folded(x), block(x), rtol=1e-4, atol=1e-5)
