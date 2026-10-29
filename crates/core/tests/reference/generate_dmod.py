"""Regenerate crates/core/tests/data/dmod-linear.csv from the Python DMOD reference.

Run with the demosaic-py virtual environment that has the demosaic_dmod plugin
installed (demosaic-dev/DMOD_v1):

    ../demosaic-py/.venv/bin/python crates/core/tests/reference/generate_dmod.py > crates/core/tests/data/dmod-linear.csv

Input is a synthetic mosaic in float64 with the linear (identity) transfer:
((3x² + 5y² + 7xy + 17x + 31y) % 97)/63 − 0.3. The other fixtures' linear ramp has
exactly zero roughness along the diagonals, so its diagonal blend is decided by ε
and float32 rounding; the quadratic terms give every candidate a real roughness. Three variants: the unfiltered
reconstruction with and without the diagonal candidates, and the default
(diag on, lowpass on, the default sharpen), which also freezes the post-filter.
"""
import numpy as np
import demosaic as dm
from demosaic.post import SHARPEN, post_taps

VARIANTS = {
    "diag": "dmod:lowpass=0",
    "nodiag": "dmod:lowpass=0,diag=0",
    "default": "dmod",
}
print("# demosaic_dmod reference (float64); input=((3x^2+5y^2+7xy+17x+31y)%97)/63-0.3; linear transfer")
print("# variant,pattern,width,height,x,y,r,g,b")
print(f"# post_taps({SHARPEN})=" + ",".join(f"{t:.10g}" for t in post_taps(SHARPEN)))
for variant, spec in VARIANTS.items():
    for pattern in ("RGGB", "GRBG", "GBRG", "BGGR"):
        for w, h in ((5, 5), (33, 31)):
            y, x = np.mgrid[0:h, 0:w]
            m = ((3 * x * x + 5 * y * y + 7 * x * y + x * 17 + y * 31) % 97) / 63.0 - 0.3
            out = dm.run(spec, m, pattern)
            for j in range(h):
                for i in range(w):
                    r, g, b = out[j, i]
                    print(f"{variant},{pattern},{w},{h},{i},{j},{r:.9f},{g:.9f},{b:.9f}")
