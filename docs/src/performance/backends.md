# CPU, Vulkan, and Metal

vkraw can use the GPU for demosaicing, transfer curves, filtering, axial
chromatic aberration correction, highlight reconstruction and decoding
some clip formats. It uses Vulkan on Linux and Windows and Metal on macOS.

## Backend selection

Use `--backend` to choose where vkraw processes each frame and whether it
can switch to the CPU if GPU processing fails.

| `--backend` value | Behaviour |
| --- | --- |
| `auto` (default) | Uses the GPU when available. If necessary, vkraw tries smaller tiles or switches to the CPU. |
| `gpu` | Requires the GPU and fails the frame or run if no GPU adapter initializes or a device error occurs |
| `cpu` | Runs every stage on the CPU without initializing any GPU driver |

```sh
vkraw 'shoot/*.DNG' -o renders --backend auto
vkraw 'shoot/*.DNG' -o renders --backend gpu --trace
vkraw 'shoot/*.DNG' -o renders --backend cpu --threads 16
```

Use `--trace` to see how long each stage took and where it ran. The trace
labels each stage `GPU`, `GPU tiles`, `CPU` or `cached`. It also reports
time spent transferring data and waiting for the GPU, along with the
reason for any fallback.

## Automatic fallback rules

With `--backend auto`, vkraw tries to process a whole frame on the GPU
first. If the frame is too large, it tries GPU tiles, then the CPU.

```mermaid
flowchart TD
    S([Develop frame]) --> V{GPU available and<br/>supports method?}
    V -- no --> CPU[Run on CPU]
    V -- yes --> G[Whole frame on GPU]
    G --> OK1{Succeeded?}
    OK1 -- yes --> Done([Done])
    OK1 -- "out of GPU memory" --> TL[Evict idle arena blocks,<br/>re-plan GPU tiles]
    TL --> OK2{Succeeded?}
    OK2 -- yes --> Done
    OK2 -- "out of memory again" --> CPU
    OK1 -- "frame data fault" --> CPU
    OK1 -- "device or driver error" --> DIS[Disable GPU for<br/>rest of batch]
    OK2 -- "device or driver error" --> DIS
    DIS --> CPU
    CPU --> Done
```

*How vkraw chooses where to retry a frame after a GPU error.*

- If GPU memory runs out, vkraw releases unused buffers and retries with
  tiles. If the tiles still do not fit, it processes that frame on the CPU.
- If a single frame exceeds a hardware limit, vkraw retries it on the CPU.
  For example, a highlight reconstruction buffer can exceed the maximum size
  the GPU can access in one operation. Three consecutive frame failures
  disable GPU processing for the rest of the batch.
- If the device or driver fails, vkraw disables the GPU for the rest of the
  batch and processes the current frame again from the saved linear mosaic.
- If a value exceeds the output format’s range, changing processors cannot
  fix it. For example, a value above `65504` requires a
  [32-bit EXR](../usage/exr.md#sample-precision).

Small rounding differences between CPU and GPU results depend on the
algorithm and image content. The [performance records](../internals/benchmarks.md)
describe the hardware and footage used for comparisons.

## When GPU processing helps most

The first frame includes the time needed to initialize the GPU and compile
shaders. Process a folder in one command to spread that cost across frames.

The guided filters in `ri` and `mlri` benefit most from parallel GPU
processing. In one test, an RTX 3060 ran roughly 15 times as fast as a
32-thread CPU. For faster methods such as `dmod`, `dwi` and `gdwi`, copying
data can take a large share of the total time. In a batch, vkraw can
process one frame while copying the previous result back to system memory.
