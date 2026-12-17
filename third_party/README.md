# Patched dependencies

## wgpu-hal

wgpu-hal 27.0.4 from crates.io (MIT or Apache-2.0, notices in
`wgpu-hal/LICENSE.*`), without its examples and development dependencies.

One change, in `wgpu-hal/src/metal/device.rs`: shaders compile with Metal's fast
math off. Fast math reorders float arithmetic, which cancels the compensated sums
that RI, MLRI and axial CA correction depend on. wgpu has no option for it. Drop
the copy when wgpu offers one, and update it together with the pinned wgpu.
