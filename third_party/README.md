# Patched dependencies

## wgpu-hal

wgpu-hal 27.0.4 from crates.io (MIT or Apache-2.0, notices in
`wgpu-hal/LICENSE.*`), without its examples and development dependencies.

Two changes, both in `wgpu-hal/src/metal/device.rs`:

- Shaders compile with Metal's fast math off. Fast math reorders float
  arithmetic, which cancels the compensated sums that RI, MLRI and axial CA
  correction depend on. wgpu has no option for it.
- Shader loops run without wgpu's iteration counter, which made MLRI take about
  20% and RI 40% longer. The counter exists for untrusted shaders: an endless
  loop is undefined behaviour in Metal. Every shader in the binaries is vkraw's
  or a pinned dependency's, so **every loop in them must terminate for any
  input**, corrupt files included. Check new loops, and updated dependencies,
  for this. wgpu's safe API always adds the counter; buffer bounds checks stay
  on.

  Most loops are `for` loops up to a limit. The ProRes RAW bitstream loop
  (`while win_hi != 0u` in proresraw_rs's `decode.wgsl`) ends because every pass
  after the first drops bits of a finite input: no code in `LN_CB` gives a
  length that is a multiple of 64. Its scan position can wrap backwards, so the
  position alone proves nothing.
  `corrupt_streams_terminate_and_match_the_host_decode` tests it.

Drop the copy when wgpu offers both as options, and update it together with the
pinned wgpu.
