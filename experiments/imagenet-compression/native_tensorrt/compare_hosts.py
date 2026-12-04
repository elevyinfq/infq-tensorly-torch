"""Compare host request paths for a static ResNet TensorRT plan."""

import argparse
from contextlib import ExitStack
from ctypes import CDLL, c_char_p, c_double, c_int, c_size_t, c_void_p, create_string_buffer
import hashlib
import json
import os
from pathlib import Path
from statistics import median, quantiles
from time import perf_counter_ns


MODES = ('direct', 'outside_copy', 'captured_copy', 'update_copy_pointer')
INPUT_SHAPE = (1, 3, 224, 224)
INPUT_BYTES = 3 * 224 * 224 * 4
OUTPUT_SHAPE = (1, 1000)
OUTPUT_BYTES = 1000 * 4
DEVICE_TO_HOST = 2
DEVICE_TO_DEVICE = 3


def bind(library, name, result, *args):
    function = getattr(library, name)
    function.restype = result
    function.argtypes = args
    return function


def verify_cuda(status, operation):
    if status:
        raise RuntimeError(f'{operation} failed with CUDA status {status}')


class TorchHost:
    def __init__(self, torch, plan, stream, copy, native_sources):
        import tensorrt as trt

        self.stream = stream
        self.logger = trt.Logger(trt.Logger.WARNING)
        self.runtime = trt.Runtime(self.logger)
        self.engine = self.runtime.deserialize_cuda_engine(plan.read_bytes())
        if self.engine is None:
            raise RuntimeError('TensorRT could not deserialize the plan for the PyTorch host')
        self.context = self.engine.create_execution_context()
        if self.context is None:
            raise RuntimeError('PyTorch host could not create a TensorRT execution context')
        self.input = torch.empty(INPUT_SHAPE, dtype=torch.float32, device='cuda')
        self.output = torch.empty(OUTPUT_SHAPE, dtype=torch.float32, device='cuda')
        if not (self.context.set_tensor_address('input', self.input.data_ptr())
                and self.context.set_tensor_address('output', self.output.data_ptr())):
            raise RuntimeError('PyTorch host could not bind TensorRT buffers')
        self.sources = [torch.empty_like(self.input) for _ in native_sources]
        for item, source in zip(self.sources, native_sources, strict=True):
            verify_cuda(copy(item.data_ptr(), source, INPUT_BYTES, DEVICE_TO_DEVICE, stream.cuda_stream),
                        'copy input into PyTorch buffer')

        self.input.copy_(self.sources[0])
        for _ in range(8):
            self.enqueue()
        stream.synchronize()
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph, stream=stream):
            self.enqueue()
        self.versions = {'torch': torch.__version__, 'tensorrt': trt.__version__}

    def enqueue(self):
        if not self.context.execute_async_v3(self.stream.cuda_stream):
            raise RuntimeError('PyTorch host could not enqueue TensorRT execution')

    def execute(self, mode, slot):
        if mode == 1:
            self.input.copy_(self.sources[slot])
        self.graph.replay()
        self.stream.synchronize()

    def validate(self, expected):
        for slot, logits in enumerate(expected):
            self.input.copy_(self.sources[slot])
            for mode in (0, 1):
                self.execute(mode, slot)
                if self.output.cpu().numpy().tobytes() != logits:
                    raise RuntimeError(f'PyTorch host {MODES[mode]} changed logit bytes for input {slot}')

    def prepare_timing(self):
        self.sources[1].copy_(self.sources[0])
        self.input.copy_(self.sources[0])
        self.stream.synchronize()

    def measure(self, mode, slot):
        self.stream.synchronize()
        begin = perf_counter_ns()
        self.execute(mode, slot)
        return (perf_counter_ns() - begin) / 1000


def benchmark(args, native, cuda, runner, error):
    measure = bind(native, 'native_measure', c_double, c_void_p, c_int, c_int)
    execute = bind(native, 'native_run', c_int, c_void_p, c_int, c_int)
    prepare = bind(native, 'native_prepare_timing', c_int, c_void_p)
    source_pointer = bind(native, 'native_source', c_void_p, c_void_p, c_int)
    graphs = bind(native, 'native_graph', c_void_p, c_void_p, c_int, c_int)
    stream, model_input, output, copy_node = (
        bind(native, name, c_void_p, c_void_p)(runner)
        for name in ('native_stream', 'native_input', 'native_output', 'native_copy_node')
    )
    sources = [source_pointer(runner, slot) for slot in (0, 1)]
    executions = [[graphs(runner, mode, slot) for slot in (0, 1)] for mode in range(len(MODES))]
    copy = bind(cuda, 'cudaMemcpyAsync', c_int, c_void_p, c_void_p, c_size_t, c_int, c_void_p)
    launch = bind(cuda, 'cudaGraphLaunch', c_int, c_void_p, c_void_p)
    synchronize = bind(cuda, 'cudaStreamSynchronize', c_int, c_void_p)
    update = bind(cuda, 'cudaGraphExecMemcpyNodeSetParams1D', c_int, c_void_p, c_void_p, c_void_p,
                  c_void_p, c_size_t, c_int)
    host_buffer = create_string_buffer(OUTPUT_BYTES)

    def sync():
        verify_cuda(synchronize(stream), 'synchronize stream')

    def prefill(slot):
        verify_cuda(copy(model_input, sources[slot], INPUT_BYTES, DEVICE_TO_DEVICE, stream), 'copy input')

    def read_output():
        verify_cuda(copy(host_buffer, output, OUTPUT_BYTES, DEVICE_TO_HOST, stream), 'read output')
        sync()
        return host_buffer.raw

    def cpp_internal(mode, slot):
        observed = measure(runner, mode, slot)
        if observed < 0:
            raise RuntimeError(error().decode())
        return observed

    def one_call(mode, slot):
        sync()
        begin = perf_counter_ns()
        if execute(runner, mode, slot):
            raise RuntimeError(error().decode())
        return (perf_counter_ns() - begin) / 1000

    def raw_python(mode, slot):
        execution = executions[mode][slot]
        sync()
        begin = perf_counter_ns()
        if mode == 1:
            prefill(slot)
        if mode == 3:
            verify_cuda(update(execution, copy_node, model_input, sources[slot], INPUT_BYTES, DEVICE_TO_DEVICE),
                        'update copy source')
        verify_cuda(launch(execution, stream), 'launch graph')
        sync()
        return (perf_counter_ns() - begin) / 1000

    hosts = {'cpp_internal': cpp_internal, 'python_one_native_call': one_call, 'python_cuda_calls': raw_python}
    conditions = [(name, mode) for name in hosts for mode in range(len(MODES))]
    expected = []
    for slot in (0, 1):
        one_call(1, slot)
        expected.append(read_output())
    for name, mode in conditions:
        for slot, logits in enumerate(expected):
            if mode == 0:
                prefill(slot)
            hosts[name](mode, slot)
            if read_output() != logits:
                raise RuntimeError(f'{name}/{MODES[mode]} changed logit bytes for input {slot}')

    torch_versions = None
    with ExitStack() as stack:
        if args.compare_torch:
            import torch

            torch_stream = torch.cuda.Stream()
            stack.enter_context(torch.cuda.stream(torch_stream))
            stack.enter_context(torch.inference_mode())
            torch_host = TorchHost(torch, args.plan, torch_stream, copy, sources)
            torch_host.validate(expected)
            torch_host.prepare_timing()
            torch_versions = torch_host.versions
            hosts['python_torch'] = torch_host.measure
            conditions.extend([('python_torch', 0), ('python_torch', 1)])
        if prepare(runner):
            raise RuntimeError(error().decode())
        samples = {f'{host}/{MODES[mode]}': [] for host, mode in conditions}
        for index in range(80):
            for host, mode in conditions:
                hosts[host](mode, index % 2)
        for index in range(args.requests):
            rotation = index % len(conditions)
            order = conditions[rotation:] + conditions[:rotation]
            if (index // len(conditions)) % 2:
                order.reverse()
            for host, mode in order:
                samples[f'{host}/{MODES[mode]}'].append(hosts[host](mode, (index // 2) % 2))

    summary = {
        name: {'p50_us': median(values), 'p95_us': quantiles(values, n=100, method='inclusive')[94]}
        for name, values in samples.items()
    }
    comparisons = {}
    for mode in MODES:
        base = samples[f'cpp_internal/{mode}']
        comparisons[mode] = {
            host: median(value - reference for value, reference in zip(samples[f'{host}/{mode}'], base, strict=True))
            for host in hosts if host != 'cpp_internal' and f'{host}/{mode}' in samples
        }
    return {
        'requests': args.requests,
        'bitwise_output_match': True,
        'validation_inputs': len(expected),
        'torch_wrapper': torch_versions,
        'summary': summary,
        'paired_delta_from_cpp_p50_us': comparisons,
        'samples_us': samples,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('plan', type=Path)
    parser.add_argument('report', type=Path)
    parser.add_argument('--native-library', type=Path, required=True)
    parser.add_argument('--cuda-runtime', type=Path, required=True)
    parser.add_argument('--compare-torch', action='store_true', help='include the PyTorch CUDA graph wrapper')
    parser.add_argument('--requests', type=int, default=600)
    args = parser.parse_args()
    if args.requests < 10:
        parser.error('--requests must be at least 10')
    if args.report.exists() or args.report.is_symlink():
        parser.error('report path must be new')

    native = CDLL(str(args.native_library.resolve()))
    cuda = CDLL(str(args.cuda_runtime.resolve()))
    create = bind(native, 'native_create', c_void_p, c_char_p)
    destroy = bind(native, 'native_destroy', None, c_void_p)
    error = bind(native, 'native_last_error', c_char_p)
    with args.plan.open('rb') as plan:
        digest = hashlib.file_digest(plan, 'sha256').hexdigest()
    runner = create(os.fsencode(args.plan))
    if not runner:
        raise RuntimeError(error().decode())
    try:
        result = benchmark(args, native, cuda, runner, error)
    finally:
        destroy(runner)
    result.update(plan=args.plan.name, plan_sha256=digest, cuda_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'))
    with args.report.open('x') as report:
        json.dump(result, report, indent=2)
        report.write('\n')


if __name__ == '__main__':
    main()
