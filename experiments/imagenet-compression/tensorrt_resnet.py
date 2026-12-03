#!/usr/bin/env python3
"""Optional TensorRT FP16 ResNet experiment. All artifacts and inputs are explicit."""
import argparse
import hashlib
import json
import os
import time
from pathlib import Path


def sha256(path):
    with open(path, 'rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['export', 'build', 'benchmark', 'evaluate'])
    parser.add_argument('--model', choices=['resnet18', 'wide_resnet101_2'], required=True)
    parser.add_argument('--weights', type=Path, help='Local torchvision V1 checkpoint; never downloaded')
    parser.add_argument('--onnx', type=Path)
    parser.add_argument('--plan', type=Path)
    parser.add_argument('--report', type=Path, help='JSON report destination')
    parser.add_argument('--build-report', type=Path, help='Optional build report for provenance checks')
    parser.add_argument('--image-root', type=Path)
    parser.add_argument('--manifest', type=Path)
    parser.add_argument('--precision', choices=['fp16', 'bf16', 'int8', 'fp8'], default='fp16')
    parser.add_argument('--workspace-mib', type=int, default=1024)
    parser.add_argument('--warmup', type=int, default=50)
    parser.add_argument('--repeats', type=int, default=100)
    parser.add_argument('--rounds', type=int, default=5)
    args = parser.parse_args()
    needed = {'export': ['weights', 'onnx'], 'build': ['onnx', 'plan', 'report'],
              'benchmark': ['weights', 'plan', 'report'],
              'evaluate': ['weights', 'plan', 'report', 'image_root', 'manifest']}[args.action]
    for name in needed:
        if getattr(args, name) is None:
            parser.error(f'{args.action} requires --{name.replace("_", "-")}')
    output_names = {'export': ['onnx'], 'build': ['plan', 'report'],
                    'benchmark': ['report'], 'evaluate': ['report']}[args.action]
    outputs = [getattr(args, name) for name in output_names]
    inputs = [getattr(args, name) for name in ['weights', 'onnx', 'plan', 'manifest', 'build_report']
              if name not in output_names and getattr(args, name) is not None]
    resolved = [path.resolve() for path in outputs]
    if len(set(resolved)) != len(resolved) or any(path.resolve() in resolved for path in inputs):
        parser.error('output paths must differ from one another and all input paths')
    if any(path.exists() or path.is_symlink() for path in outputs):
        parser.error('output paths must not already exist')
    if args.warmup < 1 or args.repeats < 1 or args.rounds < 1 or args.workspace_mib < 1:
        parser.error('warmup, repeats, rounds and workspace size must be positive')
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    import torch
    from torchvision import models
    torch.set_num_threads(4)
    weights_enum = (models.ResNet18_Weights.IMAGENET1K_V1 if args.model == 'resnet18'
                    else models.Wide_ResNet101_2_Weights.IMAGENET1K_V1)

    def load_model():
        model = getattr(models, args.model)(weights=None)
        model.load_state_dict(torch.load(args.weights, map_location='cpu', weights_only=True))
        return model.eval()

    if args.action == 'export':
        torch.manual_seed(0)
        with torch.inference_mode():
            torch.onnx.export(load_model(), torch.randn(1, 3, 224, 224), str(args.onnx),
                              opset_version=17, input_names=['input'], output_names=['output'],
                              do_constant_folding=True, dynamo=False)
        print(json.dumps({'onnx': str(args.onnx), 'sha256': sha256(args.onnx)}))
        return

    import tensorrt as trt
    logger = trt.Logger(trt.Logger.WARNING)
    if args.action == 'build':
        builder = trt.Builder(logger)
        network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
        onnx_parser = trt.OnnxParser(network, logger)
        if not onnx_parser.parse_from_file(str(args.onnx)):
            raise RuntimeError('\n'.join(str(onnx_parser.get_error(i)) for i in range(onnx_parser.num_errors)))
        if args.precision in ('int8', 'fp8'):
            layers = [network.get_layer(i) for i in range(network.num_layers)]
            layer_types = {layer.type for layer in layers}
            if trt.LayerType.QUANTIZE not in layer_types or trt.LayerType.DEQUANTIZE not in layer_types:
                raise ValueError('INT8/FP8 builds require explicit Q/DQ nodes in the ONNX graph')
            expected_type = trt.DataType.INT8 if args.precision == 'int8' else trt.DataType.FP8
            for layer in layers:
                if layer.type == trt.LayerType.QUANTIZE:
                    actual_type = layer.get_output(0).dtype
                elif layer.type == trt.LayerType.DEQUANTIZE:
                    actual_type = layer.get_input(0).dtype
                else:
                    continue
                if actual_type != expected_type:
                    raise ValueError(f'{layer.name} uses {actual_type}, expected {expected_type} for {args.precision}')
        config = builder.create_builder_config()
        config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, args.workspace_mib << 20)
        config.profiling_verbosity = trt.ProfilingVerbosity.DETAILED
        if args.precision in ('int8', 'fp8'):
            # Explicit Q/DQ ONNX specifies quantized regions; allow FP16 fallback.
            config.set_flag(trt.BuilderFlag.FP16)
            config.set_flag(trt.BuilderFlag.INT8 if args.precision == 'int8' else trt.BuilderFlag.FP8)
        else:
            config.set_flag(trt.BuilderFlag.FP16 if args.precision == 'fp16' else trt.BuilderFlag.BF16)
        start = time.monotonic()
        plan = builder.build_serialized_network(network, config)
        if plan is None:
            raise RuntimeError('TensorRT did not build an engine')
        args.plan.write_bytes(plan)
        runtime = trt.Runtime(logger)
        engine = runtime.deserialize_cuda_engine(plan)
        if engine is None:
            raise RuntimeError('TensorRT could not deserialize its engine')
        inspector = json.loads(engine.create_engine_inspector().get_engine_information(trt.LayerInformationFormat.JSON))
        result = {'model': args.model, 'precision': args.precision, 'trt_version': trt.__version__,
                  'onnx_sha256': sha256(args.onnx), 'plan_sha256': sha256(args.plan),
                  'plan_bytes': args.plan.stat().st_size, 'build_s': time.monotonic()-start,
                  'workspace_mib': args.workspace_mib, 'weights_sha256': sha256(args.weights) if args.weights else None, 'engine_inspector': inspector}
        args.report.write_text(json.dumps(result, indent=2))
        print(json.dumps({k: v for k, v in result.items() if k != 'engine_inspector'}))
        return

    torch.cuda.set_device(0)
    runtime = trt.Runtime(logger)
    engine = runtime.deserialize_cuda_engine(args.plan.read_bytes())
    if engine is None:
        raise RuntimeError('TensorRT could not deserialize the supplied engine')
    if (tuple(engine.get_tensor_shape('input')) != (1, 3, 224, 224)
            or tuple(engine.get_tensor_shape('output')) != (1, 1000)
            or engine.get_tensor_dtype('input') != trt.DataType.FLOAT
            or engine.get_tensor_dtype('output') != trt.DataType.FLOAT
            or engine.get_tensor_format('input') != trt.TensorFormat.LINEAR
            or engine.get_tensor_format('output') != trt.TensorFormat.LINEAR):
        raise ValueError('Expected linear FP32 [1,3,224,224] input and [1,1000] output')
    if args.build_report:
        provenance = json.loads(args.build_report.read_text())
        if provenance['model'] != args.model or provenance['plan_sha256'] != sha256(args.plan):
            raise ValueError('Build report does not match supplied model and plan')
        if provenance.get('weights_sha256') and provenance['weights_sha256'] != sha256(args.weights):
            raise ValueError('Checkpoint hash does not match build report')
    context = engine.create_execution_context()
    input_buffer = torch.empty((1, 3, 224, 224), device='cuda')
    output_buffer = torch.empty(tuple(engine.get_tensor_shape('output')), device='cuda')
    if not context.set_tensor_address('input', input_buffer.data_ptr()) or not context.set_tensor_address('output', output_buffer.data_ptr()):
        raise RuntimeError('TensorRT tensor address binding failed')
    def trt_forward():
        if not context.execute_async_v3(torch.cuda.current_stream().cuda_stream):
            raise RuntimeError('TensorRT execution failed')
    common = {'model': args.model, 'weights_sha256': sha256(args.weights), 'plan_sha256': sha256(args.plan),
              'plan_bytes': args.plan.stat().st_size, 'trt_version': trt.__version__, 'torch_version': torch.__version__,
              'engine_input_format': engine.get_tensor_format_desc('input')}

    if args.action == 'evaluate':
        from PIL import Image
        from torch.utils.data import Dataset, DataLoader
        torch.set_num_interop_threads(1)
        torch.set_float32_matmul_precision('highest')
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        torch.use_deterministic_algorithms(True)
        model = load_model().cuda()
        rows = json.loads(args.manifest.read_text())['examples']
        class Images(Dataset):
            def __len__(self): return len(rows)
            def __getitem__(self, index):
                row = rows[index]
                path = args.image_root / row['path']
                if sha256(path) != row['sha256']:
                    raise ValueError(f'Image hash mismatch: {path}')
                with Image.open(path) as image:
                    return weights_enum.transforms()(image.convert('RGB')), int(row['label'])
        predictions = []
        with torch.inference_mode():
            for image, label in DataLoader(Images(), batch_size=1, num_workers=4):
                input_buffer.copy_(image)
                reference = model(input_buffer)
                trt_forward()
                if not torch.isfinite(reference).all() or not torch.isfinite(output_buffer).all():
                    raise ValueError('Nonfinite prediction')
                predictions.append({'label': int(label.item()), 'stock': int(reference.topk(5, 1).indices[0, 0]),
                                    'candidate': int(output_buffer.topk(5, 1).indices[0, 0])})
        result = dict(common, manifest_sha256=sha256(args.manifest), predictions=predictions)
        result['counts'] = {'n': len(predictions),
            'stock_correct': sum(r['stock'] == r['label'] for r in predictions),
            'candidate_correct': sum(r['candidate'] == r['label'] for r in predictions),
            'stock_only_correct': sum(r['stock'] == r['label'] and r['candidate'] != r['label'] for r in predictions),
            'candidate_only_correct': sum(r['candidate'] == r['label'] and r['stock'] != r['label'] for r in predictions)}
        args.report.write_text(json.dumps(result, indent=2))
        print(json.dumps(result['counts']))
        return
    import numpy as np
    torch.backends.cudnn.benchmark = True
    torch._inductor.config.triton.cudagraphs = False
    model = load_model().cuda().half().to(memory_format=torch.channels_last)
    compiled = torch.compile(model, mode='default', fullgraph=True)
    torch.manual_seed(0)
    sources = [torch.randn(1, 3, 224, 224, device='cuda') for _ in range(2)]
    torch_input = torch.empty_like(sources[0], dtype=torch.float16, memory_format=torch.channels_last)
    input_buffer.copy_(sources[0])
    torch_input.copy_(sources[0])
    def torch_forward(): return compiled(torch_input).float()
    with torch.inference_mode():
        start = time.monotonic()
        torch_forward()
        torch.cuda.synchronize()
        first_call = time.monotonic() - start
        for _ in range(args.warmup):
            trt_forward()
            torch_forward()
        torch.cuda.synchronize()
        graphs, outputs = {}, {}
        for name, forward in [('trt', trt_forward), ('torch_fp16', torch_forward)]:
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                output = forward()
            graphs[name] = graph
            outputs[name] = output_buffer if name == 'trt' else output
        checks = []
        for source in sources:
            input_buffer.copy_(source)
            torch_input.copy_(source)
            graphs['trt'].replay()
            trt_graph_output = outputs['trt'].clone()
            trt_forward()
            trt_direct_output = output_buffer.clone()
            graphs['torch_fp16'].replay()
            torch_graph_output = outputs['torch_fp16'].clone()
            torch_direct_output = torch_forward()
            torch.cuda.synchronize()
            checks.append({'trt_graph_vs_direct_max_abs': float((trt_graph_output-trt_direct_output).abs().max()),
                           'torch_graph_vs_direct_max_abs': float((torch_graph_output-torch_direct_output).abs().max()),
                           'trt_vs_torch_max_abs': float((trt_graph_output-torch_graph_output).abs().max())})
        def request(name, source):
            (input_buffer if name == 'trt' else torch_input).copy_(source)
            graphs[name].replay()
        for i in range(args.warmup):
            for name in graphs:
                request(name, sources[i % 2])
        torch.cuda.synchronize()
        samples = []
        for round_index in range(args.rounds):
            names = ['trt', 'torch_fp16'] if round_index % 2 == 0 else ['torch_fp16', 'trt']
            for i in range(args.repeats):
                source_index = (round_index + i) % 2
                for name in names:
                    source = sources[source_index]
                    torch.cuda.synchronize()
                    start = time.perf_counter_ns()
                    request(name, source)
                    torch.cuda.synchronize()
                    wall_ms = (time.perf_counter_ns()-start)/1e6
                    a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                    torch.cuda.synchronize()
                    a.record()
                    request(name, source)
                    b.record()
                    torch.cuda.synchronize()
                    samples.append({'round': round_index, 'index': i, 'source': source_index, 'variant': name,
                                    'wall_ms': wall_ms, 'device_ms': a.elapsed_time(b)})
        summary = {}
        for name in graphs:
            summary[name] = {}
            for metric in ['wall_ms', 'device_ms']:
                values = [s[metric] for s in samples if s['variant'] == name]
                summary[name][metric] = {'p50': float(np.percentile(values, 50)), 'p95': float(np.percentile(values, 95))}
        free, total = torch.cuda.mem_get_info()
        result = dict(common, gpu_name=torch.cuda.get_device_name(), gpu_capability=torch.cuda.get_device_capability(),
                      compiled_first_call_s=first_call, device_used_bytes_combined=total-free,
                      torch_peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                      contract='FP32 NCHW device input copied outside captured graph; FP32 borrowed output valid until next replay',
                      output_checks=checks, summary=summary, samples=samples)
        args.report.write_text(json.dumps(result, indent=2))
        print(json.dumps(summary))


if __name__ == '__main__':
    main()
