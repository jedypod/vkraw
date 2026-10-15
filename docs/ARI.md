# Adaptive residual interpolation

`--algorithm ari` selects the extended Sensors 2017 implementation formerly
named ARI2: Monno et al., Sensors 17(12), 2787. Chroma follows Jin, Guo & Morel,
IPOL 2021 Algorithms 9/10. It is implemented from the papers and checked
against the authors' MATLAB implementation. The earlier
standalone 2015 algorithm and its cubic chroma path have been removed.

The retained shared green reconstruction uses eleven growing-window RI/MLRI
iterations in each axis, Gaussian-smoothed iteration selection and inverse
criterion blending. Chroma follows with two diagonal refinements and two axial
refinements. There are no whole-image selection reductions. The halo is 320 pixels.

Floating-RAW adaptations preserve Bayer geometry and measured photosites: corrected
vertical red-mask selection, epsilon `1e-4 / 255²`, scaled criterion floors,
signed/headroom samples and Bayer-preserving reflected boundaries. Linear transfer
is required to compare interpolation equations directly with the reference.

CPU guided-filter models and reductions use f64 where cancellation requires it;
image planes remain f32. GPU stages use fixed float32 and compensated pairs for
moments, fitted coefficients and cancellation-sensitive reductions. Explicit
rounding barriers preserve low components against driver reassociation.

There is one upload/readback per full frame or tile. Scratch and uniform arenas
are retained across compatible frames; changed shapes and memory pressure safely
release them. Device storage/readback is conservatively charged at 236 bytes per
pixel plus fixed allocations and padded rows. CPU declared scratch is 384 bytes
per pixel. See [tiling](TILING.md) for complete host/device accounting.

Committed independent fixtures in `crates/core/tests/data/ari-linear.csv` and
`crates/core/tests/reference/ari.py` preserve the extended implementation's
provenance. Fine-line and flat-guide hardware regressions catch errors hidden by
broad image RMS gates. [TESTING.md](../TESTING.md) describes those checks.
