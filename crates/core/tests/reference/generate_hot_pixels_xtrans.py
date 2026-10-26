"""Regenerate crates/core/tests/data/hot-pixels-xtrans.csv from the Python X-Trans hot-pixel
reference (variant v9 of the port study, demosaic-research/demosaic-dev/xtrans/hotpix.py).

Run from the repository root with the demosaic-py virtual environment, the study folder on the
path:

    PYTHONPATH=../../demosaic-research/demosaic-dev/xtrans ../../demosaic-research/demosaic-py/.venv/bin/python crates/core/tests/reference/generate_hot_pixels_xtrans.py > crates/core/tests/data/hot-pixels-xtrans.csv

The input is exact in float32: (64 + (3x + 5y) % 32 + (3x² + 5y² + 7xy) % 13) / 256, a bright
column 0.75 at x = w / 2 and a dark row 0.05 at y = h / 3, then hot defects (1.0) where
(7x + 11y) % 23 == 0 and cold defects (0.0) where (5x + 3y) % 29 == 0. Threshold 0.02.
Only the sites the filter changes are listed; every other site must be left exactly as it was.
"""
import numpy as np

import hotpix as hp

SHIFTS = ((0, 0), (1, 0), (0, 2), (4, 5), (2, 1))
SIZES = ((6, 6), (7, 13), (37, 31), (64, 50))


def mosaic(w, h):
    y, x = np.mgrid[0:h, 0:w]
    m = (64 + (3 * x + 5 * y) % 32 + (3 * x * x + 5 * y * y + 7 * x * y) % 13) / 256.0
    m[:, w // 2] = 0.75
    m[h // 3, :] = 0.05
    m[(5 * x + 3 * y) % 29 == 0] = 0.0
    m[(7 * x + 11 * y) % 23 == 0] = 1.0
    return m.astype(np.float32)


print("# hotpix.py v9 (line_reach=3, guide_matched=True, guide_affine=False), threshold 0.02, float32")
print("# layout,width,height,x,y,value (changed sites only)")
for sx, sy in SHIFTS:
    tile = hp.tile_of(hp.XTRANS)[np.ix_((np.arange(6) + sy) % 6, (np.arange(6) + sx) % 6)]
    layout = "".join("RGB"[c] for c in tile.ravel())
    tables = hp.xtrans_tables(layout, line_reach=3, guide_matched=True, guide_affine=False)
    for w, h in SIZES:
        m = mosaic(w, h)
        out, _ = hp.filter(m, tables, 0.02)
        for j, i in zip(*np.nonzero(out != m)):
            print(f"{layout},{w},{h},{i},{j},{out[j, i]:.9g}")
