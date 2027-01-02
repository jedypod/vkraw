# Memory budgets and tiling

Before starting a frame, vkraw estimates how much system memory and GPU
memory it needs. If the whole frame does not fit, vkraw can split
demosaicing into overlapping tiles. The overlap gives pixels near a tile
boundary the same neighbours they would have in the full image.

## Resource budgets

Use these options or their equivalents in the desktop application to
control memory use and the number of frames processed at once.

| Option | Default | Effect |
| --- | --- | --- |
| `-p` / `--parallel` | `4` | Maximum number of frames being decoded, processed or encoded at once |
| `--threads` | All logical cores | Number of CPU threads shared by the processing stages |
| `--memory-limit` | `auto` | Host memory budget (`auto` leaves 20% free and respects Linux cgroup v1/v2 limits) |
| `--gpu-memory-limit` | `auto` | GPU buffer and readback budget (`auto` reserves 10% VRAM on NVIDIA via NVML, 80% of available RAM capped at 65% of total on Metal, or `4 GiB` fallback) |

Size limits accept integer bytes, binary suffixes (`K`, `M`, `G`, `T` or `KiB`,
`MiB`, `GiB`, `TiB`), or decimal suffixes (`KB`, `MB`, `GB`, `TB`).

```sh
vkraw --backend gpu --algorithm ri --gamut egamut2 \
  --memory-limit 4GiB --gpu-memory-limit 1GiB \
  -o renders /path/to/raw-dataset
```

## How vkraw reserves memory

The scheduler reads the image dimensions from the file or clip header.
For each frame it reserves enough memory for the stage with the highest
demand. It also reserves a shared workspace for demosaicing, or two
workspaces when the GPU processes overlapping frames.

- After decoding, vkraw counts samples above `--rhi-threshold` and adjusts
  the reservation to fit the graph of clipped regions. Frames without
  clipped samples need no temporary storage for RHI.
- Unused buffers count towards the budget until vkraw releases them to
  make room for a new frame.
- If even the smallest usable tile layout exceeds the budget, vkraw reports
  the minimum memory required.

> **Note:** The budget covers processing buffers and caches. The application
> and Vulkan driver can use another 160 to 190 MiB. The system allocator can
> also hold on to 200 to 330 MiB of freed memory during a batch. In a container,
> allow roughly 500 MiB above the processing budget.

## Tile size and overlap

If the frame exceeds the memory budget or a GPU buffer size limit, vkraw
compares several tile widths and heights. Each tile has a border of extra
samples called a *halo*. Wider halos let filters reach farther across an
edge, but neighbouring tiles repeat some work.

The planner adds a fixed cost equivalent to 65,536 pixels per tile. It
rejects layouts that cost more than processing eight full frames, with
an allowance of 4,194,304 extra pixels for small images.

Each tile uses the Bayer or X-Trans pattern at its position in the source.
Only the interior pixels go into the output. vkraw applies white balance,
gamut conversion and any rounding to half precision before storing each
tile. For half-precision EXR output, this reduces storage from 16 to 10
bytes per pixel.

## Memory per algorithm

The table gives the halo width on each side of a tile and the working
memory per input pixel. Tests compare tiled results with the full-frame
reference using a tolerance of `1e-5 * max(1, |ref|)`.

| Algorithm | Halo on each side | CPU workspace (bytes/pixel) | GPU memory (bytes/pixel) | What determines the halo |
| --- | ---: | ---: | ---: | --- |
| DMOD | 9 | 12 | 36 | 3 pixels for demodulation, 5 for directional estimates and 1 for chroma |
| DWI | 6 | 8 | 36 | Directional interpolation chain |
| GDWI | 7 | 8 | 36 | Green, chroma and median chain |
| MHC | 2 | 0 | 36 | Fixed 5×5 stencil |
| MLRI | 27 | 224 | 140 | Guided filters, residuals and GBTF/chroma reconstruction |
| RI | 28 | 224 | 132 | Guided filters, residuals and GBTF/chroma reconstruction |
| HALF | — | 0 | 28 | Half-size output from whole 2×2 blocks (Bayer runs on GPU, X-Trans on CPU, never tiled) |
| HALFCD | — | 0 | 28 | Half-size output with red and blue aligned to the block centre (Bayer runs on GPU, X-Trans on CPU, never tiled) |
| DMOD (X-Trans) | 11 | 60 | 40 | X-Trans frames: one-sided runs 3 + 5, chroma fill 2, and 3×3 smoothing (eleven padded CPU planes, six padded GPU planes plus mosaic and readback) |

The default post-filter adds four pixels on each side of a tile and four
bytes per pixel on both CPU and GPU. Vulkan needs another four bytes per
pixel to prepare the input for upload. The tests in
`crates/core/tests/descriptor_docs.rs` check the table against the code.

## Tiling limits

Tiling reduces the memory needed for demosaicing and colour conversion.
Decoding, highlight reconstruction and EXR output still need storage for
the full mosaic or output image. A typical 24.5 MP Bayer frame exported
as a half-precision EXR needs at least 250 MiB of system memory.
