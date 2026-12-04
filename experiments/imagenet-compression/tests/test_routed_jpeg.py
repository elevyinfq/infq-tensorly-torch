from hashlib import sha256
from io import BytesIO
import json

import pytest

Image = pytest.importorskip('PIL.Image')

from routed_jpeg.bench import fallback_reason, load_images, routed, timing_summary, v1_crop


def jpeg(size=(320, 243), mode='RGB', **options):
    buffer = BytesIO()
    Image.new(mode, size).save(buffer, format='JPEG', **options)
    return Image.open(buffer)


def test_conservative_metadata_routing():
    with jpeg(subsampling=0) as image:
        assert fallback_reason(image) is None
    with jpeg(size=(2048, 250), subsampling=0) as image:
        assert fallback_reason(image) is None
    with jpeg(subsampling=2) as image:
        assert fallback_reason(image) == 'subsampling'
    with jpeg(mode='CMYK') as image:
        assert fallback_reason(image) == 'colorspace'
    with jpeg(icc_profile=b'profile', subsampling=0) as image:
        assert fallback_reason(image) == 'icc_profile'
    with jpeg(size=(2050, 250), subsampling=0) as image:
        assert fallback_reason(image) == 'size'
    with jpeg(size=(2050, 250), subsampling=2) as image:
        assert fallback_reason(image) == 'subsampling'
    exif = Image.Exif()
    exif[274] = 6
    with jpeg(exif=exif, subsampling=0) as image:
        assert fallback_reason(image) == 'orientation'
    exif[274] = 0
    with jpeg(exif=exif, subsampling=0) as image, pytest.raises(ValueError, match='Invalid EXIF'):
        fallback_reason(image)


def test_cpu_crop_preserves_stored_orientation():
    np = pytest.importorskip('numpy')
    pytest.importorskip('torchvision')
    from PIL import ImageOps

    values = np.zeros((237, 320, 3), dtype=np.uint8)
    values[:92, :158, 0] = 215
    values[110:, 82:, 1] = 190
    exif = Image.Exif()
    exif[274] = 6
    encoded = BytesIO()
    Image.fromarray(values).save(encoded, format='JPEG', exif=exif, subsampling=0)
    with Image.open(encoded) as image:
        actual = v1_crop(image)
        stored = Image.fromarray(np.asarray(image))
        transposed = ImageOps.exif_transpose(image)
        assert np.array_equal(actual, v1_crop(stored))
        assert not np.array_equal(actual, v1_crop(transposed))


@pytest.mark.parametrize(('support', 'decode', 'result'), [
    (False, False, ('fallback', 'unsupported')),
    (True, False, ('fallback', 'decode_unsupported')),
    (True, True, ('hardware', None)),
])
def test_native_fallback_and_output_selection(support, decode, result):
    calls = []

    class Decoder:
        def supports(self, buffer, size):
            calls.append(('probe', buffer, size))
            return support

        def decode(self, buffer, size, target):
            calls.append(('decode', buffer, size, target))
            return decode

    with jpeg(subsampling=0) as image:
        assert routed(image, b'jpeg', 4, Decoder(), 1234, lambda source: calls.append(('cpu', source))) == result
    assert ('probe', b'jpeg', 4) in calls
    assert (('decode', b'jpeg', 4, 1234) in calls) == support
    assert (any(call[0] == 'cpu' for call in calls)) == (result[0] == 'fallback')


def test_explicit_input_hash_and_timing_convention(tmp_path):
    root = tmp_path / 'images'
    root.mkdir()
    (root / 'sample.jpg').write_bytes(b'example')
    row = {'path': 'sample.jpg', 'sha256': sha256(b'example').hexdigest()}
    assert load_images(json.dumps({'examples': [row]}), root)[0][0] == b'example'
    row['sha256'] = '0' * 64
    with pytest.raises(ValueError, match='hash mismatch'):
        load_images(json.dumps({'examples': [row]}), root)
    row['path'] = '../sample.jpg'
    with pytest.raises(ValueError, match='escapes image root'):
        load_images(json.dumps({'examples': [row]}), root)
    assert timing_summary([3, 1, 4, 2]) == {'requests': 4, 'p50_us': 2.5, 'p95_us': 4}
    assert timing_summary([8, 2]) == {'requests': 2, 'p50_us': 5, 'p95_us': 8}


def test_expanded_metadata_guards_preserve_conservative_default():
    for sampling in (1, 2):
        with jpeg(size=(4096, 250), subsampling=sampling) as image:
            assert fallback_reason(image) == 'subsampling'
            assert fallback_reason(image, 'expanded') is None
        with jpeg(size=(4097, 250), subsampling=sampling) as image:
            assert fallback_reason(image, 'expanded') == 'size'
        with jpeg(subsampling=sampling, progressive=True) as image:
            assert fallback_reason(image, 'expanded') == 'subsampling'
    with jpeg(size=(4096, 250), subsampling=0) as image:
        assert fallback_reason(image) == 'size'
        assert fallback_reason(image, 'expanded') is None
    with jpeg(icc_profile=b'profile', subsampling=2) as image:
        assert fallback_reason(image, 'expanded') == 'icc_profile'
    exif = Image.Exif()
    exif[274] = 6
    with jpeg(exif=exif, subsampling=2) as image:
        assert fallback_reason(image, 'expanded') == 'orientation'


@pytest.mark.parametrize(('sampling', 'available', 'support', 'decode', 'expected'), [
    (0, False, True, True, ('fallback', 'allocation_failure')),
    (2, True, False, True, ('fallback', 'unsupported')),
    (1, True, True, False, ('fallback', 'decode_unsupported')),
    (2, True, True, True, ('hardware', None)),
])
def test_expanded_fallback_and_decoder_selection(sampling, available, support, decode, expected):
    calls = []

    class Expanded:
        policy = 'expanded'
        allocation_failed = not available

        def for_sampling(self, actual):
            calls.append(('sampling', actual))
            return self

        def supports(self, buffer, size):
            calls.append(('probe', buffer, size))
            return support

        def decode(self, buffer, size, target):
            calls.append(('decode', buffer, size, target))
            return decode

    with jpeg(subsampling=sampling) as image:
        assert routed(image, b'jpeg', 4, Expanded(), 1234,
                      lambda source: calls.append(('cpu', source))) == expected
    if available:
        assert ('sampling', sampling) in calls
    else:
        assert not any(call[0] in ('sampling', 'probe', 'decode') for call in calls)
    assert any(call[0] == 'cpu' for call in calls) == (expected[0] == 'fallback')


def test_nearest_rank_p95_for_small_and_large_sets():
    assert timing_summary(range(1, 123))['p95_us'] == 116  # ceil(.95 * 122), 1-based
    assert timing_summary(range(1, 1001))['p95_us'] == 950


def test_expanded_partial_initialization_releases_resources():
    import ctypes
    import os

    library = os.environ.get('ROUTED_JPEG_TEST_LIBRARY')
    if not library:
        pytest.skip('Set ROUTED_JPEG_TEST_LIBRARY to the test-hook CUDA library on a leased GPU')
    native = ctypes.CDLL(library)
    native.jpeg_expanded_create_for_test.argtypes = [ctypes.c_int, ctypes.POINTER(ctypes.c_int)]
    native.jpeg_expanded_create_for_test.restype = ctypes.c_void_p
    native.jpeg_expanded_test_live_resources.restype = ctypes.c_int
    native.jpeg_expanded_destroy.argtypes = [ctypes.c_void_p]
    native.jpeg_expanded_destroy.restype = ctypes.c_int
    for step in range(1, 19):
        status = ctypes.c_int()
        handle = native.jpeg_expanded_create_for_test(step, ctypes.byref(status))
        if handle:
            native.jpeg_expanded_destroy(handle)
            pytest.skip('Hardware decoder unavailable; cannot exercise all acquisition sites')
        assert status.value == 1
        assert native.jpeg_expanded_test_live_resources() == 0
    status = ctypes.c_int()
    handle = native.jpeg_expanded_create_for_test(0, ctypes.byref(status))
    assert handle and status.value == 0
    assert native.jpeg_expanded_test_live_resources() > 0
    assert native.jpeg_expanded_destroy(handle) == 0
    assert native.jpeg_expanded_test_live_resources() == 0


def test_expanded_context_allocation_failure_and_cleanup():
    from ctypes import POINTER, c_int, cast
    from routed_jpeg.bench import ExpandedDecoder

    decoder = ExpandedDecoder.__new__(ExpandedDecoder)
    destroyed = []
    decoder.error = lambda: b'failed'
    decoder.destroy = lambda handle: destroyed.append(handle) or 0

    def fail(status):
        cast(status, POINTER(c_int))[0] = 1
        return None

    decoder.create = fail
    with decoder.open():
        assert decoder.handle is None
        assert decoder.allocation_failed
    assert not destroyed

    def create(status):
        cast(status, POINTER(c_int))[0] = 0
        return 123

    decoder.create = create
    with pytest.raises(ValueError, match='request failed'):
        with decoder.open():
            assert decoder.handle == 123
            assert not decoder.allocation_failed
            raise ValueError('request failed')
    assert destroyed == [123]
    assert decoder.handle is None


def test_expanded_context_surfaces_shutdown_failure():
    from ctypes import POINTER, c_int, cast
    from routed_jpeg.bench import ExpandedDecoder

    decoder = ExpandedDecoder.__new__(ExpandedDecoder)
    decoder.error = lambda: b'synchronization failed'
    def create(status):
        cast(status, POINTER(c_int))[0] = 0
        return 123
    decoder.create = create
    decoder.destroy = lambda handle: -1
    with pytest.raises(RuntimeError, match='synchronization failed'):
        with decoder.open():
            pass
    assert decoder.handle is None


def test_expanded_missing_library_is_explicit(tmp_path):
    from routed_jpeg.bench import ExpandedDecoder

    with pytest.raises(FileNotFoundError):
        ExpandedDecoder(tmp_path / 'missing-expanded-library.so')


def test_expanded_unexpected_initialization_failure_is_not_silenced():
    from ctypes import POINTER, c_int, cast
    from routed_jpeg.bench import ExpandedDecoder

    decoder = ExpandedDecoder.__new__(ExpandedDecoder)
    decoder.error = lambda: b'no CUDA device'
    decoder.destroy = lambda handle: pytest.fail('No handle was acquired')

    def fail(status):
        cast(status, POINTER(c_int))[0] = -1
        return None

    decoder.create = fail
    with pytest.raises(RuntimeError, match='no CUDA device'):
        with decoder.open():
            pass


def test_expanded_unexpected_native_errors_are_not_silenced():
    from routed_jpeg.bench import ExpandedRoute

    class Owner:
        handle = 123
        error = staticmethod(lambda: b'native synchronization failed')
        probe = staticmethod(lambda *args: -1)
        run = staticmethod(lambda *args: -1)

    route = ExpandedRoute(Owner(), 2)
    with pytest.raises(RuntimeError, match='synchronization failed'):
        route.supports(b'bytes', 5)
    with pytest.raises(RuntimeError, match='synchronization failed'):
        route.decode(b'bytes', 5, 456)


def test_expanded_no_hardware_and_post_transfer_failure():
    import ctypes
    import os

    library = os.environ.get('ROUTED_JPEG_TEST_LIBRARY')
    if not library:
        pytest.skip('Set ROUTED_JPEG_TEST_LIBRARY to the test-hook CUDA library on a leased GPU')
    torch = pytest.importorskip('torch')
    native = ctypes.CDLL(library)
    native.jpeg_expanded_create_no_hardware_for_test.argtypes = [ctypes.POINTER(ctypes.c_int)]
    native.jpeg_expanded_create_no_hardware_for_test.restype = ctypes.c_void_p
    native.jpeg_expanded_create.argtypes = [ctypes.POINTER(ctypes.c_int)]
    native.jpeg_expanded_create.restype = ctypes.c_void_p
    native.jpeg_expanded_supported.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_size_t]
    native.jpeg_expanded_supported.restype = ctypes.c_int
    native.jpeg_expanded_run_into.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p]
    native.jpeg_expanded_run_into.restype = ctypes.c_int
    native.jpeg_expanded_destroy.argtypes = [ctypes.c_void_p]
    native.jpeg_expanded_destroy.restype = ctypes.c_int
    native.jpeg_expanded_test_live_resources.restype = ctypes.c_int
    native.jpeg_expanded_test_set_decode_injection.argtypes = [ctypes.c_int]
    status = ctypes.c_int()
    disabled = native.jpeg_expanded_create_no_hardware_for_test(ctypes.byref(status))
    assert disabled and status.value == 0
    assert native.jpeg_expanded_supported(disabled, 0, None, 0) == 0
    assert native.jpeg_expanded_supported(disabled, 2, None, 0) == 0
    assert native.jpeg_expanded_destroy(disabled) == 0
    assert native.jpeg_expanded_test_live_resources() == 0

    encoded = BytesIO()
    Image.new('RGB', (320, 243), (28, 109, 230)).save(encoded, format='JPEG', subsampling=0)
    data = encoded.getvalue()
    buffer = ctypes.create_string_buffer(data)
    target = torch.empty((224, 224, 3), dtype=torch.uint8, device='cuda')
    decoder = native.jpeg_expanded_create(ctypes.byref(status))
    assert decoder and status.value == 0
    try:
        if not native.jpeg_expanded_supported(decoder, 0, buffer, len(data)):
            pytest.skip('The worker has no support for the baseline test JPEG')
        assert native.jpeg_expanded_run_into(decoder, 0, buffer, len(data), target.data_ptr()) == 0
        expected = target.clone()
        torch.cuda.synchronize()
        for injection, expected_status in ((1, -2), (2, -1)):
            native.jpeg_expanded_test_set_decode_injection(injection)
            assert native.jpeg_expanded_run_into(decoder, 0, buffer, len(data), target.data_ptr()) == expected_status
            native.jpeg_expanded_test_set_decode_injection(0)
            assert native.jpeg_expanded_run_into(decoder, 0, buffer, len(data), target.data_ptr()) == 0
            assert torch.equal(target, expected)
    finally:
        native.jpeg_expanded_test_set_decode_injection(0)
        assert native.jpeg_expanded_destroy(decoder) == 0
    assert native.jpeg_expanded_test_live_resources() == 0
