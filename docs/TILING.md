# Native demosaic tiling

The scheduler automatically tiles demosaic work when a complete frame cannot
fit its remaining memory reservation, a Vulkan binding/dispatch limit, or the
optional `--gpu-memory-limit`. Small frames that fit continue using the complete
frame path. Processing precision, transfer curves, colour processing and output
sample type are unchanged.

```sh
vkraw --backend gpu --algorithm ri --gamut egamut2 \
  --memory-limit 4GiB --gpu-memory-limit 1GiB \
  -o renders /path/to/raw-dataset
```

Both budgets default to `auto`. Host sizing leaves 20% of available memory as
headroom and observes Linux cgroup v1/v2 limits, including ancestor limits.
Admissions recheck pressure before committing another frame. NVIDIA VRAM sizing
uses optional, safely loaded NVML telemetry for the matching adapter and leaves
10% of total VRAM as headroom. On Metal the GPU shares system memory, so its limit
is 80% of the available memory, at most 65% of the total. When telemetry is
unavailable the conservative 4 GiB fallback applies. Explicit numeric limits remain hard caps; estimates cannot
account for every allocation made by drivers or other programs.

The GPU cap covers device buffers, readback and fixed allocations. CPU-only builds
reject it. `--backend auto` preserves CPU fallback when the GPU or minimum useful
halo is unavailable. Runtime allocation failures release retained storage and re-plan
tiles from a fresh device memory sample before CPU fallback; an allocation
failure costs only that frame the GPU, while other device errors disable it for
the run. GPU processing remains serialized.

wgpu's native 90% allocation guard is enabled for integrated/software adapters.
The pinned Vulkan implementation checks every eligible heap: on this RTX 3060,
its small PCI BAR heap rejected allocations despite ample device-local VRAM.
Discrete adapters therefore use telemetry admission and bounded allocation retries
instead of that guard.

## Halo geometry and support

Full frames are preferred. When constrained, candidate column counts and strip
heights are evaluated against the limits, selecting the geometry with the least
cost: repeated halo work plus 65,536 pixels per tile for its fixed allocation,
copy and device dispatch/readback overhead (measured at 28k–56k pixels per tile
on an RTX 3060 and 8k–82k on 16 host threads). Layouts costing more than eight
full frames are refused (or 4 MiP of extra work for small frames): below that, a frame waits for memory or fails
admission rather than running hundreds of times slower. There is no fixed
2048-pixel ceiling. Each backend declares its own per-tile overhead and
ceiling in `vkraw_core::tiling::TileCost`; the CPU and GPU currently use the same
values, so automatic CPU fallback re-plans to the same layouts. Allocation retries strictly shrink the padded source area
within the same bound. The source rectangle is
clipped only at the true image boundary. Each tile uses the Bayer pattern shifted
to its source origin, including odd offsets. Algorithms apply their existing
reflections at true borders; internal tile borders are outside the dependency
radius of every copied interior pixel. Only interiors are stitched into RGB.

| Algorithm | Halo on each side | CPU scratch B/px | GPU B/px | Bound |
| --- | ---: | ---: | ---: | --- |
| DMOD | 9 | 12 | 36 | Demodulation reach 3 + one-sided runs 5, chroma 1 |
| DWI | 6 | 8 | 36 | Directional interpolation chain |
| GDWI | 7 | 8 | 36 | Green, chroma and median chain |
| MHC | 2 | 0 | 36 | Fixed 5×5 stencil |
| MLRI | 27 | 224 | 140 | Guided filters, residuals and GBTF/chroma reconstruction |
| RI | 28 | 224 | 132 | Guided filters, residuals and GBTF/chroma reconstruction |
| HALF | — | 0 | 28 | Half-size output from whole 2×2 blocks, Bayer or X-Trans; Bayer runs on the GPU, X-Trans on the CPU; never tiled |
| HALFCD | — | 0 | — | Half-size Bayer output, red and blue centred as colour differences; CPU only, never tiled |
| DMOD (X-Trans) | 11 | 60 | 40 | X-Trans frames: one-sided runs 3 + 5, chroma fill 2 and 3×3 smoothing; CPU: eleven float32 planes of the padded domain; GPU: the mosaic and readback per pixel plus six padded float32 planes |

Each algorithm declares these figures once, in its `Descriptor`
(`vkraw_core::backend`): the halo, host scratch beyond the 16 B/px mosaic and RGB,
and its device layout (storage per pixel including the readback, fixed bytes,
padded buffers and shader set). Admission, tile planning and GPU workspace are
derived from it, and a test checks this table against the descriptors. The
lowpass/sharpen post-filter (on by default) wraps the algorithm and adds 4 to its
halo and 4 B/px to both working sets. The Vulkan backend adds 4 B/px to the
GPU figure for the staging block its input plane is uploaded through. DMOD's
X-Trans form also pads its
24 B/px of planes by 12. An algorithm without
a proven halo declares none and remains untiled. Selections and blending are
per-pixel rather than whole-image reductions. Do not assume a single-pass window
radius covers chained filters.

## Reservation and limitations

A frame reserves its largest sequential phase rather than the sum of every
allowance: decoding (decoder samples, the new f32 mosaic and twice the source
file), Bayer highlights (the mosaic and the measured RHI graph), demosaic
(the mosaic and its output), the full-frame colour pass, and encoding (the
output and codec blocks). The demosaic workspace beyond those frame buffers is
charged once across frames, because demosaic is serialized on the processing
thread: tile input/output, device buffers, readback and fixed allocations.

Whole frames and f32 tiles hold the mosaic and three f32 RGB planes
(`16 * pixels` bytes). When the RGB highlight stage is pointwise (every built-in
method), colour is a fixed epilogue of development: every tile finishes white
balance and gamut as it completes, on the device where it can and on the host
otherwise, so tiled frames have no full-frame colour pass. When the EXR stores
half samples, tiles are also rounded to binary16 into a half-float image:
`10 * pixels` bytes and a 6-byte-per-pixel encode phase. Host tiles are
identical to whole-frame development; device colour may differ from the host
by FMA contraction, within the existing CPU/GPU tolerance.

On the device route, tiles are sized by that route's own working set, which may
be smaller than the automatic backend's host fallback. They are admitted only
when efficient host tiles also fit the same allowance, so a device failure
always re-plans host tiles within the frame's reservation; a failure mid-frame
in half tiles re-plans once. When nothing fits, admission reports the smallest
workable requirement, e.g. `frame needs at least 251.26M of memory; memory limit
is 128M`; setting the limit to that figure admits the frame.

Host storage for each queued frame is charged separately; the single processing
workspace is charged once at the maximum admitted requirement, and once more
while a second GPU frame develops beside the first. Idle retained
storage stays charged after output completion, or is released rather than
charged past the hard limit. Compatible GPU frames reuse scratch, upload,
uniform, bind-group and readback allocations. A larger or incompatible workspace
releases the old cache before replacement. Accumulators and estimates are
explicitly initialized; pressure can evict idle storage. Admission rechecks
idle-cache eviction after waiting for active frames to finish. Unknown-size
frames release the previous idle cache before reserving the current budget
exclusively for decoding. Automatic admission refreshes this allowance after
waiting or cache eviction. After decode, encoder concurrency and tile geometry
are planned within the granted allowance. The lease is atomically reduced to
the resolved host/codec bytes and shared workspace, allowing following
known-size frames to overlap processing and encoding. Its frame count remains
charged until output completes. Another unknown-size decode still waits for all
active frames, since its allocation cannot be predicted safely.
Padded-plane compatibility (DMOD's X-Trans form) checks both image-pixel and
padded-pixel capacities. Changing from a square frame to a wider, shorter frame
can increase the padded area even when pixel count and total reserved bytes
decrease. Such a change releases the old workspace before allocating the larger
buffers.

The processing worker uses the allowance left by its own lease, including its
resolved encoder block count. It never expands a tile beyond that reservation.
Allocation retries strictly reduce the maximum padded source pixel count and
stop when the halo cannot shrink. Failed attempts are discarded before retrying;
the final EXR still uses the existing atomic publication path.

Tiling does not stream raw decode or EXR output: the full mosaic and output
image remain resident. Decoding alone needs about 5–7 bytes per photosite plus
the source file across the supported formats, so streamed output would lower a
24 MP floor only modestly (≈263 MB to ≈230 MB). For 24.5 MP frames the floor is
about 246–251M for every algorithm; RHI
adds its measured graph, which raises the floor only for frames with extensive
clipping. DNG/CR3/CR2/NEF/ARW/RW2/ORF/RAF sensor dimensions are probed from
metadata, including decoder row-layout corrections, without dummy decoding or
preview estimates. Sources stored demosaiced (Canon sRAW/mRAW, linear DNG) are
probed as RGB and reserve about 24 bytes per pixel plus the source file, with no
demosaic workspace. Legacy/unhandled raw layouts still reserve the entire budget
exclusively during decode. Larger adaptive halos repeat more work; small tile
budgets cost throughput (MLRI at its floor demosaics in about 2 s against 1.2 s
whole).

Reservations bound pipeline storage, not process RSS. RSS also includes the
process and driver baseline (about 160–190 MiB with Vulkan pipelines loaded) and
memory the allocator keeps after frames free it. Over a batch, glibc retains
roughly 200–330 MiB of such freed storage for reuse. Returning it eagerly keeps
RSS near the budget plus baseline, but measured 12–30% slower, so it is not
done; constrained containers should allow for this headroom.

## Validation

`crates/core/tests/tiling.rs` compares full versus tiled CPU results for every
algorithm and Bayer pattern, linear/log transfer, odd tile phases, true borders,
near-flat windows, signed/HDR input and diagonal detail. Encoded photosites must be exact;
scene-linear RGB must agree within `1e-5 * max(1, abs(reference))`.

Simulated-device tests cover binding limits, workspace limits, allocation retries,
and exhaustion at the minimum halo. A CLI integration test compares complete
float/PIZ EXRs for a 201×199 RI DNG under 4 GiB and 16 MiB budgets, including
orientation. It also verifies that an impossible host budget creates no output.
Vulkan arithmetic tests admit a 46 MP frame under 4 GiB for all algorithms with
and without CPU fallback. Required-device tests compare full/tiled Vulkan results,
force the GPU cap, verify automatic mode stays on GPU, and cover minimum-halo CPU
fallback. See [TESTING.md](../TESTING.md) for commands and hardware requirements.
