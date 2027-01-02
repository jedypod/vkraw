# Architecture

The `vkraw` executable dispatches command-line jobs and launches the
`vkraw-gui` library for desktop use. The Windows console launcher
(`vkraw-win-stub`) forwards arguments to that executable. Both interfaces
use `vkraw-app` for scheduling and validation, `vkraw-core` for image
processing and `vkraw-vulkan` for GPU compute on Vulkan and Metal.

## Frame sources and clip cache

A `FrameSource` identifies a file and, for a clip, a frame number.
The queue, project files, viewer and scheduler all use this representation,
so they can handle stills and individual clip frames in the same way.

Opening a clip reads only its headers (`MLVI`/`RAWI` for MLV, `moov` and first
frame header for ProRes RAW and Blackmagic RAW). MLV files index lazily on the
first requested frame. A process-wide cache holds up to `128` open clips shared
across import, previews, and batch exports, evicting oldest entries first and
reopening a file only when its size or modification time changes. Positional
reads (`source::read_at`) let multiple decoder threads read concurrently from
one open clip without locks.

## Overlapping batch pipeline

Each stage runs on a dedicated thread and passes frames through a queue
with a fixed capacity. The stages share a pool of CPU workers. Use
`--threads` to set the size of this pool.

```mermaid
flowchart LR
    Q[(Input list)] --> D["Decoder threads<br/>admit, decode, analyse"]
    D -- "queue (<= --parallel)" --> P["Processing thread 1<br/>highlights, demosaicing, colour"]
    D -- "queue (<= --parallel)" --> P2["Processing thread 2<br/>(GPU overlap)"]
    P -- "queue (<= --parallel)" --> E["Encoder threads (--parallel)<br/>EXR, ProRes, or JPEG"]
    P2 --> E
    E -- "queue (2)" --> F["Finalizer thread<br/>fsync, atomic rename"]
    F --> R[(Outputs)]

    POOL{{"Shared Rayon pool (--threads)"}}
    D -.uses.-> POOL
    P -.uses.-> POOL
    P2 -.uses.-> POOL
    E -.uses.-> POOL
```

*Processing stages share CPU workers and can run two GPU jobs at once.*

```mermaid
gantt
    title Three frames flowing through the overlapping pipeline
    dateFormat X
    axisFormat %s
    section Frame 1
    Decode      :a1, 0, 2
    Develop     :a2, 2, 5
    Encode      :a3, 5, 7
    Finalize    :a4, 7, 8
    section Frame 2
    Decode      :b1, 2, 4
    Develop     :b2, 5, 8
    Encode      :b3, 8, 10
    Finalize    :b4, 10, 11
    section Frame 3
    Decode      :c1, 4, 6
    Develop     :c2, 8, 11
    Encode      :c3, 11, 13
    Finalize    :c4, 13, 14
```

*Decoding, processing, encoding and saving three frames in parallel.*

- Multiple decoder threads claim frames in order because several single-frame
  decoders (such as MLV LJ92 and older still formats) are single-threaded.
- Bounded queues capped by `--parallel` (default `4`) apply back-pressure when
  encoding lags behind decoding.
- Each admitted frame has its own encoder thread on the shared pool so block
  compression overlaps across frames.
- The finalizer runs `fsync` and atomic rename after the encoder releases pixel
  memory so slow storage never stalls the next frame's compression.

## CPU execution path

The Rayon thread pool divides images into rows or bands. In a single pass
over RGB, vkraw applies the inverse transfer, white balance, clip exposure
and gamut conversion, then checks for nonfinite values. On a 24.5 MP
frame, combining these operations reduced processing time from about
`110 ms` to `24 ms` with identical output.

The guided filters in `ri` and `mlri` accumulate sums in `f64` to limit
precision loss when subtracting nearly equal numbers. Pixel values stay
in `f32`.

## GPU execution path and overlap

The GPU backend runs WGSL compute shaders through `wgpu`. For a full
mosaic, vkraw can upload the samples once and submit the transfer curve,
demosaicing, post-filter, inverse transfer and colour conversion together.
The same submission can convert the result to half precision or prepare
video channels before copying the result back to system memory.

```mermaid
sequenceDiagram
    autonumber
    participant A as Frame N (host)
    participant B as Frame N+1 (host)
    participant GPU as GPU (device)
    A->>GPU: Lock device: upload mosaic (4 B/px) into lease 1, record, submit
    Note over A: Release lock while keeping lease 1
    Note over GPU: Single submission: transfer, demosaic, post-filter,<br/>inverse transfer, white balance, gamut conversion, output conversion and readback
    B->>GPU: Lock device: upload, record, submit into lease 2
    GPU-->>A: Readback 1 mapped (6 bytes/pixel at 16 bits per channel, 12 at 32 bits)
    Note over A: Parallel host copy and encode, then return lease 1 to arena
    GPU-->>B: Readback 2 mapped
```

*The GPU starts processing the next frame while the CPU reads the previous result.*

If both memory budgets allow two workspaces, frame $N+1$ can upload data
and run GPU commands while the CPU copies the result of frame $N$ outside
the device lock. For `dwi` on 8 MP frames, this increased processing
throughput by roughly 70%.

### Keeping clip frames on the GPU

The decoder and later stages can share GPU buffers. The amount of data
that needs to cross the bus depends on the clip and the enabled corrections.

- For full-resolution ProRes RAW, the GPU decodes the mosaic and converts it
  to linear light. The buffer pool keeps the mosaic under its frame identifier.
  If a CPU stage such as RHI changes only a few samples, vkraw uploads just
  those changes before demosaicing.
- For Blackmagic RAW and reduced-resolution ProRes RAW, vkraw can submit
  decoding, normalization, filtering, colour conversion, orientation and
  output conversion together. Only the final half-precision RGB or ProRes
  Y′CbCr data returns to the CPU. This requires `--highlight off`, axial CA
  disabled and any lateral CA correction already measured.
- When RHI needs CPU access to a GPU-decoded ProRes RAW frame or a Blackmagic
  RAW frame with known clipping levels, the GPU marks 32-pixel tiles containing
  clipped samples. It expands the selection to include neighbouring samples.
  The CPU reads those tiles and returns the repaired values. Processing
  then continues on the GPU.

### Single GPU arena

A single pool (`crates/vulkan/src/arena.rs`) manages reusable GPU buffers.
Each operation requests a byte budget for the duration of its work. This
reservation is called a lease. The pool reuses a compatible block up to
twice the requested size or allocates a new one. When it needs space, it
releases the blocks that have been idle longest.

For full image planes, CPU threads write different regions of a mapped
staging buffer in parallel. Reusing the buffer avoids allocating storage
on each call to `queue.write_buffer`. In tests on 24 MP planes, this made
uploads roughly six times faster.

## Memory admission and tiling

The scheduler reads frame dimensions from the headers and reserves memory
for the most demanding stage. After decoding, it adjusts the reservation
to match the size of the RHI graph.

```mermaid
flowchart TD
    A[Next input] --> P["Probe sensor dimensions from header"]
    P --> K{Dimensions known?}
    K -- yes --> E["Reserve largest sequential phase"]
    K -- no --> X["Reserve full budget exclusively for decode"]
    E --> W{Fits remaining budget?}
    W -- no --> Wait["Wait for active frames or evict idle cache"] --> W
    W -- yes --> Dec[Decode]
    X --> Dec
    Dec --> R["Scan clipping and resize lease for RHI"]
    R --> Dev[Develop and encode]
    Dev --> Rel["Release lease after encode"]
```

*Memory admission and post-decode lease resizing.*

When a whole frame cannot fit host memory, GPU memory, or a Vulkan binding
limit, the tile planner splits demosaicing into tiles with per-algorithm halos:

| Algorithm | Halo per side | Why |
| --- | ---: | --- |
| `dmod` | 9 px | Demodulation, one-sided runs, and chroma |
| `dwi` | 6 px | Short directional chain |
| `gdwi` | 7 px | Green, chroma, and median chain |
| `mhc` | 2 px | Fixed 5×5 stencil |
| `mlri` | 27 px | Guided filters stacked over several passes |
| `ri` | 28 px | Guided filters stacked over several passes |
| `half` | — | Half-size output, never tiled |
| `halfcd` | — | Half-size output with colour-difference centring, never tiled |
| `dmod (X-Trans)` | 11 px | One-sided runs, chroma fill, and smoothing (X-Trans frames) |

## Caching and reuse tiers

`vkraw` separates long-lived process state, reusable GPU buffers, and per-frame
allocations across three lifetimes.

```mermaid
flowchart TB
    subgraph Life["Process lifetime"]
        CLIPS["Open clips and frame indexes (up to 128)"]
        DEV["GPU adapter, device, and queue"]
        PIPE["Compiled WGSL pipelines (on demand)"]
        POOL["Shared Rayon worker pool"]
    end
    subgraph Frames["Compatible frames"]
        WS["GPU arena free blocks and parked mosaics"]
    end
    subgraph Never["Rebuilt per frame"]
        PIX["Decoded pixels and codec blocks"]
    end
```

*State retention across process lifetime, reusable GPU arena blocks, and per-frame data.*

## Numeric precision and rounding

`vkraw` fixes its internal precision so CPU and GPU outputs stay directly
comparable.

- Image planes stay `f32` on both CPU and GPU with no selectable precision mode.
- Colour matrices build in `f64` and convert once to `f32`.
- Precision-sensitive GPU reductions (`ri`, `mlri`, and axial CA variance sums)
  use compensated float-pair arithmetic to match CPU `f64` sums.
- GPU half-float conversion performs explicit IEEE round-to-nearest-even in WGSL
  so the GPU and CPU round the same input value identically.

## Output encoders

Each encoder writes a temporary file in the destination directory. Once
the file is complete, vkraw renames it atomically.

- **OpenEXR** workers compress groups of 32 scanlines in parallel. While one
  group goes to disk, the next can compress.
- **ProRes** stores packets in the QuickTime `mdat` section as frames finish.
  The encoder writes the sample table in playback order at the end. GPU
  conversion to Y′CbCr and CPU conversion for resized frames agree to
  within one code value.
- **JPEG** workers split baseline images into horizontal strips of minimum
  coded units (MCUs) when Huffman optimization is off. Standard restart
  markers (`DRI` and `RSTn`) join the strips. With 32 threads, this ran
  about ten times faster than a single encoder and produced identical bytes
  at the same restart interval.

## Preview caching

Previews and batch exports share the memory budget and take turns using
the processing backend. The viewer caches intermediate results after decoding,
hot-pixel repair and highlight reconstruction. On the CPU it also caches the
image just before the post-filter. After an edit, processing resumes from
the latest stage whose inputs are unchanged.

When you change white balance, clip exposure or gamut, a shader updates the
display immediately while vkraw processes the frame in the background.
When idle, the viewer uses spare memory to prepare adjacent frames. It
discards cached previews when an export needs the space.

## Internal terminology

The scheduler distinguishes the estimated cost of a frame from the memory
it currently reserves for that frame.

| Term | Meaning |
| --- | --- |
| Frame | One sensor image processed and encoded as one output image |
| Frame resource plan | Estimated memory and encoder concurrency based on dimensions, settings and limits |
| Admission reservation | Memory charged to a frame from the time it starts until it finishes or fails, including its share of the processing workspace |
| Shared processing workspace | Storage that successive frames reuse for demosaicing. The scheduler accounts for the larger of the active requirement and the idle buffers it keeps. |
| Processing allowance | Part of a frame’s reservation available for demosaicing after other processing costs |
| Encoder blocks | Groups of EXR scanlines compressed concurrently within the available memory and worker limits |
| Decoder demosaic | Interpolation performed by the clip decoder. If supported, the decoder supplies linear camera RGB and vkraw skips its own demosaicing step. |
| Reduced decode | Decoding a smaller RGB image directly from the bitstream. The available sizes depend on the clip format. |
