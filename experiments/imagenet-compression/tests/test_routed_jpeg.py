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
