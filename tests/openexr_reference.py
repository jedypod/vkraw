"""Independent interoperability check, using the reference OpenEXR bindings."""
import sys
import numpy as np
import OpenEXR
path, expected_path, compression = sys.argv[1:]
f = OpenEXR.File(path, separate_channels=True)
header = f.header()
assert header['vkraw/output-transfer'] == 'linear'
assert header['pixelAspectRatio'] == 2.0
expected = np.fromfile(expected_path, dtype='<f2').reshape(33, 40, 3)
actual = np.stack([f.channels()[c].pixels for c in 'RGB'], axis=-1)
assert actual.dtype == np.float16
assert np.isfinite(actual).all()
if compression not in ('dwaa', 'dwab', 'lj2k'):
    assert np.array_equal(expected.view(np.uint16), actual.view(np.uint16))
else:
    assert np.max(np.abs(expected.astype(float) - actual.astype(float))) < 0.15
assert header['compression'] == getattr(OpenEXR, {
    'dwaa': 'DWAA_COMPRESSION',
    'dwab': 'DWAB_COMPRESSION',
    'piz': 'PIZ_COMPRESSION',
    'zip': 'ZIP_COMPRESSION',
    'zips': 'ZIPS_COMPRESSION',
    'htj2k32': 'HTJ2K32_COMPRESSION',
    'htj2k256': 'HTJ2K256_COMPRESSION',
    'lj2k': 'LJ2K_COMPRESSION',
}[compression])
