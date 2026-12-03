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
        "name": "baseline", "precision": "fp32", "layout": "nchw", "execution": "eager"}
    with pytest.raises(Exception):
        bench.parse_variant("bad:fp32:nchw:unknown")
    names = ["a", "b", "c"]
    orders = [bench.rotated_order(names, i) for i in range(3)]
    assert orders == [["a", "b", "c"], ["b", "c", "a"], ["c", "a", "b"]]
    assert bench.rotated_order(names, 0, 1) == orders[1]
    assert bench.summarize([1, 2, 3, 4, 5]) == {"median_ms": 3, "p25_ms": 2, "p75_ms": 4}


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
