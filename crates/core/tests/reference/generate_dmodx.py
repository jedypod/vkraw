"""Regenerate crates/core/tests/data/dmodx-linear.csv from the Python DMOD-X reference.

Run from the repository root with the demosaic-py virtual environment that has the
demosaic_xtrans plugin installed (demosaic-dev/XTRANS_v1):

    ../../demosaic-research/demosaic-py/.venv/bin/python -I crates/core/tests/reference/generate_dmodx.py > crates/core/tests/data/dmodx-linear.csv

Input is a synthetic mosaic in float64 with the linear (identity) transfer:
((3x² + 5y² + 7xy + 17x + 31y) % 97)/63 − 0.3, so that every candidate has a real
roughness. Two variants (the registry applies no post-filter): `hq`, DMOD-X with its
defaults, and `fast`, without the multi-carrier candidate (vkraw's `hq` = 0). Each on
Fujifilm's layout and four other phases of it, at the smallest size the reference accepts
(6x6), an odd size and one larger than the 21-pixel reach.
"""
import numpy as np
import demosaic_xtrans as dx

VARIANTS = {
    "hq": "dmodx",
    "fast": "dmodx:fdc=0",
}
SHIFTS = ((0, 0), (1, 0), (0, 2), (4, 5), (2, 1))   # (3, 3) is the tile itself
print("# demosaic_xtrans dmodx reference (float64); input=((3x^2+5y^2+7xy+17x+31y)%97)/63-0.3; linear transfer")
print("# variant,layout,width,height,x,y,r,g,b")
for variant, spec in VARIANTS.items():
    for sx, sy in SHIFTS:
        layout = dx.shifted(dx.XTRANS, sx, sy)
        for w, h in ((6, 6), (7, 13), (37, 31)):
            y, x = np.mgrid[0:h, 0:w]
            m = ((3 * x * x + 5 * y * y + 7 * x * y + x * 17 + y * 31) % 97) / 63.0 - 0.3
            out = dx.run(spec, m, layout)
            for j in range(h):
                for i in range(w):
                    r, g, b = out[j, i]
                    print(f"{variant},{layout},{w},{h},{i},{j},{r:.9f},{g:.9f},{b:.9f}")
