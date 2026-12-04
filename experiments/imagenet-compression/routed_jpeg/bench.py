"""Measure serial in-memory JPEG to synchronized pinned TensorRT logits."""

import argparse
from collections import Counter
from contextlib import contextmanager
from ctypes import CDLL, POINTER, byref, c_char_p, c_int, c_size_t, c_void_p, create_string_buffer
from hashlib import sha256
from io import BytesIO
import json
from math import ceil
import os
from pathlib import Path
from statistics import median
from time import perf_counter_ns


CROP = 224
MAX_HARDWARE_DIMENSION = 2048
INPUT_SHAPE = (1, 3, CROP, CROP)
OUTPUT_SHAPE = (1, 1000)


def fallback_reason(image, policy='conservative'):
    from PIL import JpegImagePlugin

    if image.format != 'JPEG':
        raise ValueError('Expected a JPEG image')
    orientation = image.getexif().get(274, 1)
    if orientation not in range(1, 9):
        raise ValueError('Invalid EXIF orientation')
    if orientation != 1:
        return 'orientation'
    if image.mode != 'RGB':
        return 'colorspace'
    if image.info.get('icc_profile'):
        return 'icc_profile'
    if policy not in ('conservative', 'expanded'):
        raise ValueError('Unknown JPEG policy')
    sampling = JpegImagePlugin.get_sampling(image)
    if sampling != 0 and (policy == 'conservative' or sampling not in (1, 2)
                          or image.info.get('progressive') or image.info.get('progression')):
        return 'subsampling'
    if max(image.size) > (MAX_HARDWARE_DIMENSION if policy == 'conservative' else 4096):
        return 'size'
    return None


def v1_crop(image):
    import numpy as np
    from torchvision.transforms import InterpolationMode, functional

    # Pillow RGB conversion preserves the stored orientation used by the V1 reference.
    rgb = image.convert('RGB')
    resized = functional.resize(rgb, [256], interpolation=InterpolationMode.BILINEAR, antialias=True)
    return np.array(functional.center_crop(resized, [CROP, CROP]), dtype=np.uint8, copy=True)


def load_images(manifest_bytes, root):
    root = root.resolve(strict=True)
    images = []
    for row in json.loads(manifest_bytes)['examples']:
        path = root / row['path']
        if not path.resolve().is_relative_to(root):
            raise ValueError(f'Image path escapes image root: {row["path"]}')
        data = path.read_bytes()
        if sha256(data).hexdigest() != row['sha256']:
            raise ValueError(f'Image hash mismatch: {row["path"]}')
        images.append((data, create_string_buffer(data)))
    if not images:
        raise ValueError('Provide at least one image in the manifest')
    return images


def bind(library, name, result, *args):
    function = getattr(library, name)
    function.restype = result
    function.argtypes = args
    return function


class Decoder:
    policy = 'conservative'

    def __init__(self, library):
        native = CDLL(str(library.resolve(strict=True)))
        self.error = bind(native, 'jpeg_error', c_char_p)
        self.create = bind(native, 'jpeg_create', c_void_p)
        self.destroy = bind(native, 'jpeg_destroy', None, c_void_p)
        self.probe = bind(native, 'jpeg_supported', c_int, c_void_p, c_void_p, c_size_t)
        self.run = bind(native, 'jpeg_run_into', c_int, c_void_p, c_void_p, c_size_t, c_void_p)

    @contextmanager
    def open(self):
        self.handle = self.create()
        if not self.handle:
            raise RuntimeError(self.error().decode())
        try:
            yield self
        finally:
            self.destroy(self.handle)

    def supports(self, buffer, size):
        result = self.probe(self.handle, buffer, size)
        if result < 0:
            raise RuntimeError(self.error().decode())
        return bool(result)

    def decode(self, buffer, size, target):
        result = self.run(self.handle, buffer, size, target)
        if result == -2:
            return False
        if result < 0:
            raise RuntimeError(self.error().decode())
        return True


class ExpandedDecoder:
    policy = 'expanded'

    def __init__(self, library):
        native = CDLL(str(library.resolve(strict=True)))
        self.error = bind(native, 'jpeg_expanded_error', c_char_p)
        self.create = bind(native, 'jpeg_expanded_create', c_void_p, POINTER(c_int))
        self.destroy = bind(native, 'jpeg_expanded_destroy', c_int, c_void_p)
        self.probe = bind(native, 'jpeg_expanded_supported', c_int, c_void_p, c_int, c_void_p, c_size_t)
        self.run = bind(native, 'jpeg_expanded_run_into', c_int, c_void_p, c_int, c_void_p, c_size_t, c_void_p)
        self.handle = None
        self.allocation_failed = False

    @contextmanager
    def open(self):
        status = c_int()
        self.handle = self.create(byref(status))
        self.allocation_failed = not self.handle and status.value == 1
        if not self.handle and not self.allocation_failed:
            raise RuntimeError(self.error().decode())
        try:
            yield self
        finally:
            if self.handle:
                result = self.destroy(self.handle)
                self.handle = None
                if result < 0:
                    raise RuntimeError(self.error().decode())

    def for_sampling(self, sampling):
        return ExpandedRoute(self, sampling)


class ExpandedRoute:
    def __init__(self, owner, sampling):
        self.owner, self.sampling = owner, sampling

    def supports(self, buffer, size):
        result = self.owner.probe(self.owner.handle, self.sampling, buffer, size)
        if result < 0:
            raise RuntimeError(self.owner.error().decode())
        return bool(result)

    def decode(self, buffer, size, target):
        result = self.owner.run(self.owner.handle, self.sampling, buffer, size, target)
        if result == -2:
            return False
        if result < 0:
            raise RuntimeError(self.owner.error().decode())
        return True


def routed(image, buffer, size, decoder, target, prepare_cpu):
    policy = getattr(decoder, 'policy', 'conservative')
    reason = fallback_reason(image, policy)
    if reason is None and getattr(decoder, 'allocation_failed', False):
        reason = 'allocation_failure'
    if reason is None:
        if policy == 'expanded':
            from PIL import JpegImagePlugin
            decoder = decoder.for_sampling(JpegImagePlugin.get_sampling(image))
        if not decoder.supports(buffer, size):
            reason = 'unsupported'
        elif not decoder.decode(buffer, size, target):
            reason = 'decode_unsupported'
        else:
            return 'hardware', None
    prepare_cpu(image)
    return 'fallback', reason


class Inference:
    def __init__(self, torch, trt, plan, normalizer):
        self.torch = torch
        self.logger = trt.Logger(trt.Logger.ERROR)
        self.runtime = trt.Runtime(self.logger)
        self.engine = self.runtime.deserialize_cuda_engine(plan)
        if self.engine is None:
            raise RuntimeError('TensorRT could not deserialize the plan')
        if self.engine.num_io_tensors != 2:
            raise ValueError('Expected two TensorRT I/O tensors')
        for name, shape, direction in (('input', INPUT_SHAPE, trt.TensorIOMode.INPUT),
                                       ('output', OUTPUT_SHAPE, trt.TensorIOMode.OUTPUT)):
            if (self.engine.get_tensor_mode(name) != direction
                    or tuple(self.engine.get_tensor_shape(name)) != shape
                    or self.engine.get_tensor_dtype(name) != trt.DataType.FLOAT
                    or self.engine.get_tensor_format(name) != trt.TensorFormat.LINEAR
                    or self.engine.get_tensor_location(name) != trt.TensorLocation.DEVICE):
                raise ValueError(f'Unexpected TensorRT {name} tensor contract')
        self.context = self.engine.create_execution_context()
        if self.context is None:
            raise RuntimeError('TensorRT could not create an execution context')
        self.host_input = torch.zeros(INPUT_SHAPE, dtype=torch.float32, pin_memory=True)
        self.host_output = torch.empty(OUTPUT_SHAPE, dtype=torch.float32, pin_memory=True)
        self.device_input = torch.zeros(INPUT_SHAPE, device='cuda', dtype=torch.float32)
        self.rgb = torch.zeros((CROP, CROP, 3), device='cuda', dtype=torch.uint8)
        self.output = torch.empty(OUTPUT_SHAPE, device='cuda', dtype=torch.float32)
        self.mean = torch.tensor([0.485, 0.456, 0.406], device='cuda').view(3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225], device='cuda').view(3, 1, 1)
        if not (self.context.set_tensor_address('input', self.device_input.data_ptr())
                and self.context.set_tensor_address('output', self.output.data_ptr())):
            raise RuntimeError('TensorRT could not bind FP32 inputs and outputs')
        self.normalize = bind(CDLL(str(normalizer.resolve(strict=True))), 'normalize_rgb', None, c_void_p, c_void_p)
        for _ in range(10):
            self.enqueue()
        torch.cuda.synchronize()
        self.graphs = {}
        for route in ('cpu', 'hardware'):
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                if route == 'cpu':
                    self.device_input.copy_(self.host_input, non_blocking=True)
                else:
                    self.device_input[0].copy_((self.rgb.permute(2, 0, 1).float().div(255.) - self.mean) / self.std)
                self.enqueue()
                self.host_output.copy_(self.output, non_blocking=True)
            self.graphs[route] = graph

    def enqueue(self):
        if not self.context.execute_async_v3(self.torch.cuda.current_stream().cuda_stream):
            raise RuntimeError('TensorRT execution failed')

    def prepare_cpu(self, image):
        crop = v1_crop(image)
        self.normalize(crop.ctypes.data, self.host_input.data_ptr())

    def request(self, data, buffer, decoder, use_route):
        from PIL import Image

        start = perf_counter_ns()
        with Image.open(BytesIO(data)) as image:
            if use_route:
                route, reason = routed(image, buffer, len(data), decoder, self.rgb.data_ptr(), self.prepare_cpu)
            else:
                if image.format != 'JPEG':
                    raise ValueError('Expected a JPEG image')
                self.prepare_cpu(image)
                route, reason = 'pil', None
        self.graphs['hardware' if route == 'hardware' else 'cpu'].replay()
        self.torch.cuda.synchronize()
        return route, reason, (perf_counter_ns() - start) / 1000


def timing_summary(values):
    values = sorted(values)
    if values:
        return {'requests': len(values), 'p50_us': median(values), 'p95_us': values[ceil(.95 * len(values)) - 1]}
    return {'requests': 0}


def benchmark(inference, decoder, images, warmup):
    warmup = min(warmup, len(images))
    for index in range(warmup):
        data, buffer = images[index * len(images) // warmup]
        for use_route in (False, True):
            inference.request(data, buffer, decoder, use_route)
    samples = []
    for index, (data, buffer) in enumerate(images):
        for use_route in ((False, True) if index % 2 == 0 else (True, False)):
            route, reason, us = inference.request(data, buffer, decoder, use_route)
            samples.append({'image_index': index, 'mode': 'routed' if use_route else 'pil_native',
                            'route': route, 'reason': reason, 'us': us})
    return {
        'warmup_pairs': warmup,
        'samples': samples,
        'summary': {
            'pil_native': timing_summary(sample['us'] for sample in samples if sample['mode'] == 'pil_native'),
            'routed': timing_summary(sample['us'] for sample in samples if sample['mode'] == 'routed'),
            'hardware': timing_summary(sample['us'] for sample in samples if sample['route'] == 'hardware'),
            'fallback': timing_summary(sample['us'] for sample in samples if sample['route'] == 'fallback'),
        },
        'fallback_reasons': dict(Counter(sample['reason'] for sample in samples if sample['reason'])),
    }


def agreement(inference, decoder, images):
    from PIL import Image
    from torchvision.models import ResNet18_Weights

    torch = inference.torch
    transform = ResNet18_Weights.IMAGENET1K_V1.transforms()
    top1 = top5 = 0
    maximum = 0.
    for data, buffer in images:
        inference.request(data, buffer, decoder, False)
        with Image.open(BytesIO(data)) as image:
            reference = transform(image.convert('RGB'))
        if not torch.allclose(inference.host_input[0], reference, rtol=0, atol=1e-6):
            raise RuntimeError('CPU preprocessing differs from the V1 reference')
        baseline = inference.host_output.clone()
        baseline_top = inference.output.topk(5, dim=1).indices.cpu()
        route, _, _ = inference.request(data, buffer, decoder, True)
        routed_top = inference.output.topk(5, dim=1).indices.cpu()
        if not torch.isfinite(baseline).all() or not torch.isfinite(inference.host_output).all():
            raise RuntimeError('TensorRT produced non-finite logits')
        if route == 'fallback' and not torch.equal(baseline, inference.host_output):
            raise RuntimeError('Fallback logits differ from the CPU reference')
        maximum = max(maximum, (baseline - inference.host_output).abs().max().item())
        top1 += int(torch.equal(baseline_top[:, 0], routed_top[:, 0]))
        top5 += int(torch.equal(baseline_top, routed_top))
    return {'images': len(images), 'top1_matches': top1, 'ordered_top5_matches': top5, 'max_abs_logit_delta': maximum}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('plan', 'manifest', 'image-root', 'build-dir', 'report'):
        parser.add_argument(f'--{name}', type=Path, required=True)
    parser.add_argument('--warmup', type=int, default=25)
    parser.add_argument('--jpeg-policy', choices=('conservative', 'expanded'), default='conservative',
                        help='expanded opts into 4096 shared scratch and interpolated subsampled decode')
    parser.add_argument('--check-agreement', action='store_true', help='run an untimed V1 and logit agreement pass')
    args = parser.parse_args()
    if args.warmup < 0:
        parser.error('--warmup must be nonnegative')
    if args.report.exists() or args.report.is_symlink():
        parser.error('--report must name a new file')

    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    import tensorrt as trt
    import torch
    from PIL import __version__ as pillow_version

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.cuda.set_device(0)
    torch.set_float32_matmul_precision('highest')
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True)
    plan = args.plan.read_bytes()
    manifest = args.manifest.read_bytes()
    images = load_images(manifest, args.image_root)
    decoder = (Decoder(args.build_dir / 'libjpeg_decode.so') if args.jpeg_policy == 'conservative'
               else ExpandedDecoder(args.build_dir / 'libjpeg_expanded_decode.so'))
    with decoder.open(), torch.inference_mode():
        inference = Inference(torch, trt, plan, args.build_dir / 'libjpeg_normalize.so')
        report = benchmark(inference, decoder, images, args.warmup)
        if args.check_agreement:
            report['agreement'] = agreement(inference, decoder, images)
    report.update(gpu=torch.cuda.get_device_name(), torch=torch.__version__, cuda=torch.version.cuda,
                  tensorrt=trt.__version__, pillow=pillow_version, plan_sha256=sha256(plan).hexdigest(),
                  manifest_sha256=sha256(manifest).hexdigest(), policy=args.jpeg_policy)
    with args.report.open('x') as output:
        json.dump(report, output, indent=2)
        output.write('\n')


if __name__ == '__main__':
    main()
