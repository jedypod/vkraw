# How vkraw processes an image

This guide explains what happens between a camera RAW file and the finished
EXR, on the CPU and on the GPU. It is written for people who use vkraw, not for
people who change its code. It covers why vkraw is built this way and what that
means for speed and memory. The specialist documents linked throughout go into
more depth.

- [The big picture](#the-big-picture)
- [Stage by stage](#stage-by-stage)
- [Processing many frames at once](#processing-many-frames-at-once)
- [The CPU path](#the-cpu-path)
- [The GPU path](#the-gpu-path)
- [Automatic backend and fallback](#automatic-backend-and-fallback)
- [Memory: budgets and admission](#memory-budgets-and-admission)
- [Tiling: when a frame does not fit](#tiling-when-a-frame-does-not-fit)
- [Caching and reuse](#caching-and-reuse)
- [Numeric precision](#numeric-precision)
- [Writing the EXR](#writing-the-exr)
- [The GUI viewer](#the-gui-viewer)
- [Practical advice](#practical-advice)
- [Glossary](#glossary)

---

## The big picture

A camera sensor does not record full-colour pixels. Each photosite sits under a
red, green or blue filter arranged in a 2×2 **Bayer** pattern, so it measures
only one colour. vkraw turns that single-colour mosaic into a full-colour,
**scene-linear** image. Scene-linear means the pixel values stay proportional to
the light in the scene, with no "look", tone curve or clipping added. vkraw then
saves the result as an OpenEXR file.

```mermaid
flowchart LR
    A["RAW file<br/>(DNG, CR3, NEF, ARW…)"] --> B["Decode, normalize<br/>& orient"]
    B --> C["Pre-demosaic<br/>(optional hot pixels, lateral and axial CA)"]
    C --> D["Highlight<br/>reconstruction"]
    D --> E["Demosaic<br/>(mosaic → RGB)"]
    E --> F["White balance<br/>& output gamut"]
    F --> G["Crop"]
    G --> H["EXR encode<br/>& atomic save"]

    classDef cpu fill:#dbeafe,stroke:#2563eb,color:#000
    classDef either fill:#dcfce7,stroke:#16a34a,color:#000
    class A,B,G,H cpu
    class C,D,E,F either
```

Blue stages always run on the CPU. Green stages can run on the GPU when one is
available and selected. Reading files, decoding camera formats and compressing
EXRs are branch-heavy, sequential tasks that CPUs handle well. Demosaicing and
the other per-pixel arithmetic apply the same small calculation to millions of
pixels, which is what GPUs are built for.

Command-line `vkraw` and `vkraw-gui` share the same library, so a given setting
produces the same pixels in either.

---

## Stage by stage

| # | Stage | What it does | Where it runs |
|---|---|---|---|
| 1 | **Decode** | Reads a still RAW file with the `rawler` decoder, or one frame of a clip (MLV through `mlvio`, ProRes RAW through `proresraw_rs`, Blackmagic RAW through `braw_rs`, which only gives RGB), and unpacks sensor values. A ProRes RAW or Blackmagic RAW clip can be asked for a decoder downscale level instead: the decoder's reduced RGB, at a size that depends on the clip (`Levels`); stages 3 to 8 then run as for a source stored demosaiced. A full-size Blackmagic RAW frame is decoded on the GPU when the backend takes it (`try_develop_braw`); so is a full-size ProRes RAW mosaic (`try_decode_mosaic`), which stays parked on the GPU for the demosaic | CPU; full-size Blackmagic RAW and ProRes RAW GPU |
| 2 | **Normalize + orient** | Subtracts the black level and scales so the white level is 1.0, writing the mosaic already turned to the recorded EXIF orientation (or as stored, with `--ignore-orientation`). Signed values (below black) and values above white are kept. Every later step works in output orientation | CPU |
| 3 | **Hot-pixel repair** *(off by default)* | Replaces isolated stuck-bright or stuck-dark photosites with a bound from their neighbours | CPU |
| 3b | **Lateral CA measurement** *(off by default)* | Solves the radial shift of red and blue against green on the repaired mosaic; the solve is applied before reconstruction (4b) | CPU |
| 4 | **Clipping analysis** | Finds the level where each colour actually saturates, from flat plateaus in the image | CPU |
| 4b | **Lateral CA correction** *(off by default)* | Resamples red and blue photosites by the solve of 3b. X-Trans frames and sources that arrive as RGB are measured and corrected after the demosaic (or reconstruction) instead. Ahead of a highlight method the clipped set moves as a set, so the reconstruction reads aligned donors and no smeared clip edges | CPU; GPU with the demosaic when no highlight method or axial pass reads the mosaic |
| 4c | **Axial CA correction** *(off by default)* | Rewrites red and blue photosites near edges as locally affine functions of green at their sites and removes one-sided colour spill, on the lateral-corrected mosaic, so the reconstruction fills clips from defringed donors ([details](AXIAL_CA.md)). X-Trans frames run it after the demosaic, between the lowpass and the sharpen term; RGB sources after their post-filter | CPU |
| 5 | **Highlight reconstruction** | Fills clipped photosites with plausible colour (default `rhi`) | CPU builds the problem; GPU or CPU solves it |
| 6 | **Forward transfer** | Bends values onto a signed log curve so interpolation behaves better | GPU or CPU |
| 7 | **Demosaic** | Estimates the two missing colours at every photosite (default `dmod`) | GPU or CPU |
| 7b | **Post-filter** *(on by default)* | Separable lowpass/sharpen on every channel: removes the Bayer-grid frequency, gives the mid band back. RGB sources get it after highlight reconstruction, in the interpolation transfer | GPU or CPU, with the demosaic (RGB: with the GPU decode, or on the host) |
| 8 | **Inverse transfer** | Undoes step 6, back to linear | GPU or CPU |
| 9 | **White balance + clip exposure + gamut** | Applies the camera's (or your) white balance, then converts camera RGB to the output colour space; the clip exposure's `2^EV` gain is folded into that matrix, so it is the last linear step, after highlights and demosaic (CFA exports skip it) | CPU, or fused into the GPU readback (see below) |
| 10 | **Crop** | Selects the active area or default crop, already in output orientation | CPU, during encoding |
| 11 | **Encode + publish** | Compresses to EXR in parallel, writes a temporary file, then renames it into place | CPU |

Some details that affect the result:

- **Highlights are repaired before demosaicing.** Clipped areas often have one
  channel saturated and the others not. If the demosaicer interpolates across
  that inconsistent data it produces coloured fringes, so vkraw repairs the
  mosaic first. See [HIGHLIGHTS.md](HIGHLIGHTS.md).
- **The transfer curve is only for interpolation.** Demosaicing on perceptually
  spaced values gives fewer artefacts on high-contrast edges. The curve is
  removed straight afterwards, so the EXR is still scene-linear. See
  [DEMOSAIC_TRANSFER.md](DEMOSAIC_TRANSFER.md).
- **Crop is applied after demosaicing.** Edge pixels outside the crop still feed
  the interpolation, so the borders of the output are as good as the centre.
- **Measured photosites are preserved.** Every demosaic algorithm keeps the
  values the sensor actually measured and only invents the missing ones.

```mermaid
flowchart TD
    subgraph Bayer["Single-channel mosaic (one value per photosite)"]
        N[Normalized mosaic] --> HP{Hot pixels on?}
        HP -- yes --> HPR[Repair defects] --> LM
        HP -- no --> LM[Measure lateral CA]
        LM --> CL[Estimate clip levels]
        CL --> LA[Lateral CA warp] --> AX[Axial CA correction]
        AX --> HL[Highlight reconstruction]
        HL --> FT[Forward transfer]
    end
    subgraph RGB["Three-channel image"]
        FT --> DM[Demosaic] --> IT[Inverse transfer]
        IT --> WB[White balance] --> GM[Gamut matrix]
    end
    GM --> OUT[Crop, orient, encode]
```

The `--cfa` export mode skips the RGB half entirely and writes the mosaic
itself, so you can inspect or demosaic it elsewhere.

---

## Stills and clips

A **frame source** is a file path plus, for a clip, a frame index. Everything
after discovery (the queue, sessions, the viewer, the scheduler) handles frame
sources, so a frame of a clip travels exactly like a still.

A clip container is read through one small interface: its frame count, frame
rate and size, a frame's decode, its shot information and its stored size.
Each container format (MLV, ProRes RAW and Blackmagic RAW) is one module and one entry in a
table of formats with its file extensions, companion files (MLV's `.M00`
chunks) and a content check for an extension other files share: a `.mov` is a
ProRes RAW clip only when its video track is `aprn` or `aprh`. Only discovery's
`supported` runs that check, so folder walks and globs skip other movies (such
as vkraw's own ProRes 422 renders) like any unsupported file, while a movie
named explicitly fails to open with its codec in the message; the per-frame
paths stay extension-only and do no extra I/O. ProRes RAW frames are found
through proresraw_rs's QuickTime sample-table reader (`proresraw_rs::mov`,
shared with the crate's prr2dng tool; vkraw's ProRes writer tests read their
output back with it), which honours the first edit of an edit list, takes the
most common sample duration as the frame rate and reads the track's display
matrix as the clip's recorded EXIF orientation, and decode on the
CPU with tile rows in parallel on the shared pool, except a full-size decoder
demosaic on a GPU backend (see [the GPU path](#the-gpu-path)). A clip's decode
is given the develop's backend and a `Route` (`source::decode_on`); stills,
MLV, reduced decodes and the mosaic ignore it, and callers without a GPU
(presolve, the CLI's lateral CA solve, preview prefetch) use
`source::decode`, the host-only form.
Blackmagic RAW (`.braw`, an extension of its own, so no content check) is
opened once with braw_rs's `Clip` for its sample table, frame durations and
clip metadata, which is then dropped (it owns a reader and is not `Sync`);
frames are read by position from one file through `source::read_at`, vkraw's
own positional read on Unix and Windows, which ProRes RAW uses too. The first
sample's prefix (frame metadata and picture header, not the tiles) gives the
codec layout and coded size every frame must share, and the clip metadata the
camera: one braw_rs has no sensor parameters or colour calibration for fails
to open, naming it. Frames decode, interpolate and convert into three planes of
the clip's crop, at full size on the GPU when the backend takes the frame
(below) and otherwise on the CPU, braw_rs running tiles and rows on the shared
pool.
Decoders that produce a mosaic hand it, with its levels, CFA and geometry, to
the same normalize-and-orient code the stills use. A decode is a request: the
normalization, the orientation and which samples to hand over, the mosaic or
the decoder's own RGB at full or reduced size. Each clip says which layouts it
can deliver (MLV only its mosaic; ProRes RAW either, with half, quarter and
eighth reductions; Blackmagic RAW, whose decoder only produces RGB, only RGB,
with the reductions its codec layout decodes at those sizes), and the probe reports the layout and size a request yields, so
planning sizes the decode that will run. A request a clip cannot honour is not
an error: it answers with what it has, and CFA exports always ask for the
mosaic (an RGB-only clip's answer is exported as RGB with a warning). Decoder RGB goes through the RGB counterpart of the mosaic seam, which
deinterleaves, normalizes and orients it and carries the decoder's clip levels
(ProRes RAW's clip at exactly 1; Blackmagic RAW's, on the sensors that clamp
codes before linearising, the companding curve's top) so highlight
reconstruction need not estimate them. A Blackmagic RAW frame's colour is
braw_rs's calibration in DNG form: its colour matrices and illuminants, and
forward matrices rebuilt to map a neutral to D50 so that vkraw's conversion to
Blackmagic Wide Gamut equals braw_rs's (Resolve's) camera-to-gamut matrix.

Opening a clip reads only its headers (MLV: each chunk's `MLVI` frame count and
the `RAWI` before the first frame; ProRes RAW and Blackmagic RAW: the `moov`
atom and the first frame's header), so import and output planning stay fast on slow disks. For
MLV, the first frame requested indexes the whole container, one pass over the
block headers, and that index is then kept; a ProRes RAW or Blackmagic RAW
sample table is already the index. A clip whose headers
cannot give its count, such as an interrupted recording, is indexed when
opened; a count the index contradicts adds a warning to every developed frame.
A process-wide cache shares clips between import, the viewer and every batch
frame, reopening one only when its file's size or modification time changes,
and holds at most 128 files open: indexed clips are evicted oldest first.
Frames are read with positional reads, so several threads decode from one open
clip without locks.

A clip is always a sequence. Its frames are named by the sequence name
template and its movie keeps the clip's frame rate (see the README).

## Processing many frames at once

A single frame passes through the stages in order. A batch of frames is
**pipelined**: while frame 2 is demosaicing, frame 3 can be decoding and frame 1
can be compressing. vkraw uses dedicated worker threads for each stage, joined
by small bounded queues, all sharing a single pool of CPU workers:

```mermaid
flowchart LR
    Q[(Input list)] --> D["Decoder threads (up to 3)<br/>admit · decode · analyse"]
    D -- "queue<br/>(≤ --parallel)" --> P["Developer thread<br/>highlights · demosaic · colour"]
    D -- "queue<br/>(≤ --parallel)" --> P2["Second developer thread<br/>(GPU overlap)"]
    P -- "queue<br/>(≤ --parallel)" --> E["Encoder threads, one per frame in flight<br/>(--parallel) · compress EXR blocks"]
    P2 --> E
    E -- "queue (2)" --> F["Finalizer thread<br/>fsync · atomic rename"]
    F --> R[(Finished EXRs)]

    POOL{{"Shared CPU worker pool (--threads)"}}
    D -.uses.-> POOL
    P -.uses.-> POOL
    P2 -.uses.-> POOL
    E -.uses.-> POOL
```

The result is a staggered timeline:

```mermaid
gantt
    title Three frames flowing through the pipeline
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

Why it is built this way:

- **Several frames decode at once.** One decoder thread per frame in flight
  (`--parallel`) claims frames in order. A frame's decode and highlight
  preparation run on one decoder, and many decoders use a single core (MLV's
  lossless JPEG frames, several RAW formats), so one decoder would serialize
  the batch. Admission still bounds their memory.
- **Overlap hides waiting.** Disk reads, decoding and compression keep the
  machine busy while the demosaicer works. One measured eight-frame batch
  finished 22.5% faster with overlap, and a lossless float batch finished 38.8%
  faster ([PIPELINE_PERFORMANCE.md](PIPELINE_PERFORMANCE.md)).
- **Usually one frame develops at a time.** The develop stage passes through a
  single gate, so frames share one processing workspace (see
  [Caching](#caching-and-reuse)) instead of each holding its own copy. The
  exception is the GPU: while one frame copies its result out of GPU memory,
  a second frame may enter, upload and start computing (see
  [The GPU path](#the-gpu-path)). It enters only when the memory budget can
  charge it a second workspace; otherwise frames stay one at a time. Two
  developer threads take frames in the order they finish decoding.
- **Bounded queues provide back-pressure.** `--parallel` (default 4) caps how
  many frames are in flight. If encoding is slow, the queues fill and decoding
  pauses, so memory cannot grow without limit.
- **One shared thread pool.** Every stage borrows workers from the same pool
  (`--threads`, default all cores) instead of creating its own. This avoids
  oversubscribing the CPU when stages overlap.
- **Each frame in flight can encode at once.** There is one encoder thread per
  frame that `--parallel` admits. A frame's encode spends most of its time
  waiting for pool workers busy with other stages, so several frames compress
  side by side on the same pool. Each frame's memory reservation already
  covers its encoding, so this needs no more memory than `--parallel` allows.
  Frames may finish in a different order than they were decoded.
- **The finalizer runs separately.** Flushing a file to disk (`fsync`) can be
  slow. The encoder releases the frame's pixels and memory before handing the
  file to the finalizer, so the next frame can start while the disk catches up.

When the overlapping pipeline helps most: fast algorithms (`dwi`, `gdwi`,
`dmod`) are often limited by decode and encode time, so overlap gives large
gains. Slow algorithms (`mlri` and `ri` on the CPU) spend most of their time
demosaicing, so overlap helps less.

---

## The CPU path

On the CPU, each algorithm runs as ordinary Rust code parallelised over rows or
bands of the image with the Rayon work-stealing pool.

```mermaid
flowchart LR
    M[Linear mosaic] --> T1["encode_bayer<br/>(forward transfer)"]
    T1 --> A["Algorithm on CPU<br/>rows split across workers"]
    A --> C["Fused colour pass<br/>inverse transfer × WB × matrix × finite check"]
    C --> RGB[Linear RGB f32]
```

Design choices on the CPU side:

- **One fused colour pass.** The inverse transfer, white balance, the gamut
  matrix and the check for invalid values (NaN/∞) run in a single sweep over
  the image instead of five. On the CPU the `color` timer covers all four.
  Each separate pass reads and writes three large planes, so fusing them cut
  the colour stage from about 106–114 ms to about 23–25 ms on a 24.5 MP frame,
  with byte-identical output ([COLOR_PERFORMANCE.md](COLOR_PERFORMANCE.md)).
- **Wider maths where it matters.** Guided-filter statistics in `ri` and `mlri`
  subtract nearly equal numbers, which loses precision in 32-bit floats.
  The CPU keeps those sums in 64-bit; the image itself stays 32-bit.
- **Memory per pixel.** A CPU frame needs 16 bytes per pixel for the mosaic plus
  three RGB planes, plus each algorithm's declared scratch: small for `dwi`
  (8 bytes) and large for `ri` and `mlri` (224 bytes).
- **Always available.** The CPU path needs no driver and supports every
  algorithm, every highlight method and every option. It is also the fallback
  whenever the GPU cannot finish a job.

---

## The GPU path

The GPU backend uses **Vulkan** on Linux and Windows and **Metal** on macOS, both
through the `wgpu` library, so the same code runs on all three. The algorithms are written as
WGSL compute shaders that mirror the CPU code.

The main idea is to cross the CPU–GPU boundary as rarely as possible. Copying a
large image to or from the GPU often costs more than the computation itself. For
each frame (or tile) vkraw does **one upload, one batch of GPU work, and one
download**.

In a batch, the download of one frame overlaps the next frame's upload and GPU
work. Each frame records into its own lease of GPU buffers (see
[GPU memory](#gpu-memory-one-arena) below):

```mermaid
sequenceDiagram
    autonumber
    participant A as Frame N (host)
    participant B as Frame N+1 (host)
    participant GPU as GPU (device)
    Note over A: Frame is decoded, highlight-repaired, linear mosaic
    A->>GPU: Under the device lock: upload mosaic (4 bytes/pixel)<br/>+ tiny parameter block into lease 1, record, submit
    Note over A: Release the lock; frame N keeps lease 1
    Note over GPU: Frame N, all in ONE submission:<br/>forward transfer → demosaic passes → inverse transfer<br/>(+ WB, gamut, half-float rounding for half EXRs)<br/>→ copy into readback 1
    B->>GPU: Under the device lock: upload, record and<br/>submit into lease 2
    GPU-->>A: Readback 1 mapped: RGB<br/>12 bytes/pixel (float) or 6 bytes/pixel (half)
    Note over GPU: Frame N+1's submission runs
    Note over A: Parallel copy out of mapped memory, then encode EXR;<br/>lease 1's buffers return to the arena
    GPU-->>B: Readback 2 mapped
    Note over B: Copy out, encode
```

Design choices on the GPU side:

- **Transfer curves run on the device.** The forward and inverse transfers are
  recorded in the same command submission as the demosaic, so the GPU never
  hands an intermediate image back to the CPU. The curve formulas are written
  once in Rust and generated into both the CPU code and the shader, so the two
  paths cannot disagree.
- **Colour is the last step of every GPU develop.** With a Bayer highlight
  method or none, the GPU applies white balance and the gamut matrix as it
  finishes, whole frame or tile. For half-float EXRs (the default) it also
  rounds to 16-bit half exactly as the EXR writer would, so the download halves
  from 12 to 6 bytes per pixel. Float EXRs are coloured in place and still
  download 12. Either way the CPU colour pass disappears and the `color` timer
  reads zero.
- **Why colour is not a separate GPU step.** It was measured. A separate GPU
  colour pass would need a second upload and download of the RGB image: about
  530 ms for 24.5 MP, against about 23 ms for the fused CPU pass. Colour moves to
  the GPU only where it can ride along with the existing readback.
- **Highlight solve on the GPU.** The default `rhi` highlight method builds a
  compact graph of only the clipped photosites on the CPU, which is cheap and
  irregular work. It then solves that system on the GPU with a multigrid
  conjugate-gradient solver: every iteration in one submission, one download of
  the result per colour field. Preparing one colour field overlaps solving the
  previous one.
- **One frame records at a time; the next overlaps the last download.** A
  single device lock serialises uploading, recording and submitting. The GPU
  runs submissions in order, so two frames never split it. A frame waits for
  its download and copies it out *without* the lock, from buffers its lease
  still holds, while the next frame takes the lock and records into a lease
  of its own. For
  `dwi` on 8 MP this raises the develop stage's throughput about 1.7×
  ([PERFORMANCE.md](PERFORMANCE.md)). Two frames only overlap when two
  workspaces fit the GPU memory limit and the memory budget. A frame's
  tiles run one after another.
- **Why this cannot deadlock.** There is one device lock and no other lock is
  taken under it. It is never held while waiting for another frame or while
  using the CPU worker pool; the only waits under it are for the GPU itself.
  A frame copying its download holds no lock, and returns its lease with one
  brief lock. A frame never waits for another frame's buffers: what the arena
  has free it reuses, and what it lacks it allocates, which the scheduler only
  allows after checking that both frames fit.
- **Faults belong to the frame that sees them.** Error scopes are device-wide,
  so they open and close under the lock: allocation and validation errors are
  the recording frame's. Mapping failures and device loss arrive through each
  frame's own map and wait, so a fault while frame N+1 is in flight and frame N
  is being read back is reported to the frame that observed it. Each develop
  keeps its own linear mosaic until it returns, so automatic fallback replays
  the right frame on the CPU. A frame being read back when another frame fails
  still returns its GPU result.
- **Blackmagic RAW decode on the GPU.** A full-size Blackmagic RAW frame
  asks the backend (`try_develop_braw`, `crates/vulkan/src/braw.rs`) with
  its parameters for its as-shot white balance and the clip's crop. braw_rs
  entropy-decodes the coefficients on the calling thread before the GPU
  lock (each tile is one serial stream); one submission then records its
  inverse transforms and deblocking, the reconstruction of the crop to
  linear camera RGB and the copy of the three planes to one readback, in
  one lease of arena blocks. The reconstruction runs in row bands (the
  crate's default: the whole crop when its scratch fits the binding
  limits); while the frame does not fit the GPU memory limit the band
  halves, down to 64 rows, and a frame that still does not fit, or exceeds
  a device limit, is decoded on the host. The values are the host's bit for
  bit. The planes then develop on the host like any RGB source. Decoder
  downscale levels take this readback route only when deferred (below);
  otherwise they decode on the host.
- **Deferred clip frames, decoded and developed on the GPU in one go.** When
  no host stage reads a frame's whole RGB (no CFA export, a highlight method
  that reads no clip levels or repairs gathered tiles (below), no axial CA,
  lateral CA off or with a known solve: `develop::defers`) and the backend
  takes such frames
  (`develops_deferred`), a batch asks the clip for a deferred frame
  (`source::decode_deferred`, `Clip::deferred`): `Decoded::Deferred
  (DeferredFrame)` carries a `backend::DecodeJob` (the decoder's input,
  parameters and normalization levels), the frame's geometry in output
  orientation, its metadata, and the source and request that decode it on
  the host. Blackmagic RAW frames defer at full size and at every decoder
  downscale level (braw_rs's scaled GPU decode); ProRes RAW frames at a
  level (proresraw_rs's `record_decode_reduced`); a full-size ProRes RAW
  frame is its mosaic, which the host stages need. The develop
  (`develop::develop_deferred`) builds the colour step and the metadata as
  the host RGB develop does and passes the job to `try_develop_deferred`.
  On the Vulkan backend (`crates/vulkan/src/decoded.rs`) the decoder's
  adapter records its decode into the frame's lease through one runner
  (`run_deferred`): Blackmagic RAW's `record_braw` (shared with the
  readback route) then a kernel that normalizes the planes in place;
  ProRes RAW's reduced decode then a lookup of each code in a host-built
  table of the curve and the normalization (`levels.wgsl`), so its samples
  are the host's bit for bit. `read_rgb`'s tail follows: the lateral CA warp with
  the known solve, the colour epilogue unfused, the orientation and binary16
  rounding (or, for a movie frame, the video epilogue: see *Writing a ProRes
  movie*). One submission; only the output is read back. The host
  normalizes Blackmagic RAW with an f32 division that GPUs do not round
  correctly, so that output equals the host develop within a few f32 ulps
  (half output within one binary16 step); ProRes RAW levels equal it bit
  for bit but for a skipped tile's pixels (the GPU looks code 0 up, the
  host leaves 0). The post-filter, on by default, runs in the log transfer,
  whose device log2 and exp2 round a few ulps off the host's, so with it
  f32 output agrees within 1e-5 of the larger of the value and 1 and half
  output within one binary16 step. A turned frame with lateral CA, a
  backend that declines (memory or device limits) or an auto backend's
  failure decodes the frame on the host from its source and develops it
  with `develop_rgb`, with exactly that result. Previews keep decoding to
  pixels; the planner reserves a deferred frame's host route.
- **Highlights repaired from gathered tiles; the frame stays on the GPU.**
  RHI reads only the 32-pixel tiles holding samples above its thresholds,
  grown by one tile, and at most three pixels beyond them (its dome reach),
  so it runs on a host frame holding just the tiles grown by two, zeros
  elsewhere, and writes what it writes on the whole frame
  (`HighlightReconstruction::sparse_rgb_fraction`, tested against the whole
  frame repair). Full-size ProRes RAW mosaics (`develop::develop_sparse`,
  `defers_sparse`) and deferred RGB (`develop::develop_parked_rgb`) use it the
  same way: decode on the device and park the result (RGB turned to the
  output orientation, one block under an `arena::Stage::SparseRgb` tag), mark
  the tiles above the thresholds and read back the mask, grow it on the host
  (`backend::grown_tiles`), read back only those tiles (`sparse.rs`,
  `tiles.wgsl`, the three planes of a tile at once for RGB:
  `RgbHotTiles::gather` is the host reference), repair them on the host
  recording each sample written (`apply_rgb_recorded`, as `Resident::record`
  sites), then claim the parked copy, scatter the repaired samples into it
  (`patch.wgsl`) and develop it: for RGB the deferred tail with the stored
  orientation (the planes are turned; the post-filter commutes with turns).
  Deferred RGB needs the decoder's clip levels (ProRes RAW levels, Blackmagic
  RAW luma-guided and ratio frames); a frame without them, an evicted copy or
  any decline decodes on the host instead, with that route's result. The
  highlight metadata is the host route's, and the trace shows
  `decode (sparse)`, `highlights` and `develop`. The output equals the host
  route's on the same backend as the deferred develop does: bit for bit for
  ProRes RAW levels without the post-filter.
- **Hot-pixel repair stays on the CPU in auto mode.** The next stage (clipping
  analysis) needs the repaired mosaic on the CPU anyway, so a GPU round trip
  would cost more than it saves. With `--backend gpu` it runs on the device.
- **Shaders are compiled on demand.** The quick algorithms' shaders compile at
  start-up. The large `ri` shader set compiles only when first used, so
  `dwi` users do not pay for them.

### GPU memory: one arena

Every GPU buffer kept between operations lives in one arena
(`crates/vulkan/src/arena.rs`). A buffer is a *block*, either free (kept,
and evictable) or leased (held by an operation in flight). Each GPU
operation — a frame's demosaic and its epilogue, the axial CA pass, a
highlight solve, a Blackmagic RAW decode — opens a *lease* that declares the bytes it will use, the
same number planning reserved for it, and takes its buffers through the
lease on demand. A request reuses the smallest free block of the same usage
that is at least the request and at most twice it, or allocates a new one.

- **Admission** happens when a lease opens: the leased and free blocks plus
  the declared bytes must fit the GPU memory limit, and free blocks are
  evicted, the longest released first, until they do. An open lease counts
  as its declared bytes from the start (or its buffers, once larger), so a
  second lease, and planning, see the memory the first is about to take. Only a declaration
  larger than the limit by itself is declined. Within a frame the stages
  release and lease in turn, so they reuse each other's blocks; under
  pressure the stage released longest ago is rebuilt.
- **Release.** After a complete run, or a failure of the frame's own data
  (such as a nonfinite result, which leaves every buffer unmapped), the
  lease returns its blocks to the free list and drops the blocks of its own
  kind it outgrew. After any other failure the lease is dropped with its
  blocks, so a buffer left mapped by a failed download is never handed out
  again. Discarding the arena (a memory
  retry, `release_workspace`) frees every free block, and a lease opened
  before then is dropped when it returns. Before each develop the
  scheduler trims the arena to the frame's allowance by evicting free
  blocks, the longest released first, so the latest workspace and a
  parked mosaic stay.
- **Staging.** A whole plane — the demosaic input, the axial CA mosaic,
  the arrays of a highlight solve — reaches the GPU through a staging
  block of the uploading operation's own lease, declared with its other
  buffers: mapped for writing, filled by a parallel chunked copy, unmapped
  and copied on the GPU. The lease returns only after its last submission,
  so a reused block is idle. `queue.write_buffer`, which wgpu backs with a
  fresh staging buffer per call, is about six times slower for a 24 MP
  plane (`examples/bus.rs`); small uniforms keep it.
- **Residency.** A ProRes RAW mosaic decoded on the GPU
  (`crates/vulkan/src/prores_raw.rs`: proresraw_rs's `record_decode`, then
  one pass that gathers each output sensel in the frame's orientation and
  looks its code up in a host-built table of the curve and the
  normalization, so the samples are the host's bit for bit) and the axial
  CA pass both *park* their lease: its blocks return to the free list, and
  the one holding the mosaic keeps a tag naming the frame. The host frame
  carries a matching token (`RawFrame::gpu_resident`) next to its copy of
  the mosaic, read back for the host stages. Every host write to the
  mosaic after the park reaches the token: the highlight method's repairs
  and the mirrored border record their sites, and any other write (hot
  pixel repair, the host lateral CA warp, another CFA stage) bumps its
  revision. The
  demosaic then *claims* the tagged block into its own lease instead of
  uploading the plane, copies it into a working plane (the demosaic
  transforms its input in place) and scatters the recorded sites' current
  values into the copy (one small staged upload and one dispatch). The
  claimed block still holds the parked mosaic, so it is parked again
  under the same tag when the frame's lease returns: every develop of the
  same frame, such as a preview edit resumed from the cache, claims it and
  sends its own patch, which a white balance edit changes through RHI's
  finish. The patch's bytes are added to the frame's lease when it opens;
  the working plane takes the place of the upload's staging block. A parked block is free
  memory like any other: when reuse or eviction takes it, or the token's
  revision moved, or the patch would cost more than a quarter of the
  plane's sites, the demosaic uploads the plane as before. Reuse takes an
  untagged block before a tagged one. Either way the
  output is the same, bit for bit.
- **Declared versus used.** On return the arena records what each owner
  declared and requested. Requesting more than declared fails the Vulkan
  crate's GPU tests; using less than half is reported in them, so
  declarations stay honest as operations change. The profile of the last
  demosaic that asked for GPU timing (`last_benchmark_profile`, printed by
  the `benchmark` example with `--profile`) carries the free and leased
  bytes, these marks per owner and the frame's allocation and reuse counts.

### How much faster is the GPU?

It depends on the algorithm. Measured on an 8 MP frame with an RTX 3060 and a
32-thread CPU (2026-10-05 benchmark, Sigma fp DNG):

| Algorithm | CPU demosaic | GPU demosaic | Notes |
|---|---:|---:|---|
| `dwi` | 578 ms | 304 ms | Simple local maths; the transfer to and from the GPU is a large share of the GPU time |
| `gdwi` | 779 ms | 323 ms | |
| `mlri` | 6.8 s | 0.45 s | Heavy guided filtering; the GPU is about 15× faster |

Two things follow:

1. The heavier the algorithm, the more the GPU helps. `ri` and `mlri` gain the
   most.
2. The GPU has a one-off start-up cost: finding the device, creating buffers and
   compiling shaders. For a single small frame with `dwi`, the whole process can
   finish sooner on the CPU. Over a batch the cost is paid once.

---

## Automatic backend and fallback

`--backend auto` (the default) tries the GPU and falls back safely. A GPU
problem should never cost you a frame. Each frame walks a short list of plans,
cheapest first: the whole frame on the GPU, then GPU tiles, then the CPU. One
set of rules decides how to move down the list, whether the frame is being
developed, transferred or demosaiced.

```mermaid
flowchart TD
    S([Develop frame]) --> V{GPU enabled and<br/>implements the method?}
    V -- no --> CPU[Run on CPU]
    V -- yes --> G[Plan 1: whole frame on GPU]
    G --> OK1{Succeeded?}
    OK1 -- yes --> Done([Done])
    OK1 -- "out of GPU memory" --> TL[Release cached buffers, measure free<br/>memory, plan 2: GPU tiles that fit]
    TL --> OK2{Succeeded?}
    OK2 -- yes --> Done
    OK2 -- "out of memory again" --> CPU
    OK1 -- "frame error" --> CPU
    OK1 -- "other device error" --> DIS[Disable GPU for the<br/>rest of the batch]
    OK2 -- "other device error" --> DIS
    DIS --> CPU
    CPU --> Done
```

- Out-of-memory errors are recoverable. vkraw re-plans tiles from a fresh
  measurement of free GPU memory (tiles also shrink further if an allocation
  still fails). If nothing fits, only that frame runs on the CPU; the GPU stays
  on for the next one.
- A failure of the frame's own data (a nonfinite GPU result, a highlight
  system too large for one GPU binding) sends that frame to the CPU and keeps
  the GPU on, with its cached buffers. Three such failures in a row with no
  GPU success between turn the GPU off for the rest of the run.
- Any other device error (driver fault, unsupported limit, a lost device or
  a download that timed out) turns the GPU off for the rest of the run, so it
  does not fail again on every frame.
- One classification decides between these three for every GPU route
  (develop, transfer, demosaic, axial CA, highlight solve, Blackmagic RAW
  decode), by the error's type, never its message.
- A frame error, such as a value too bright for half-float output, is reported
  on every route rather than retried.
- A method with no GPU implementation (such as half-size extraction on X-Trans) simply runs on the CPU.
- Fallback reuses the original linear mosaic, which vkraw keeps until the GPU
  finishes, so a CPU retry gives the same result as if the CPU had been used
  from the start.
- `--backend gpu` makes the GPU mandatory: errors are reported instead of
  falling back. `--backend cpu` never touches the GPU.
- CPU and GPU outputs match closely but not bit-for-bit. Measured differences
  are around one part in a million of the pixel value, far below anything
  visible. The decoders are the exception: the ProRes RAW decoder
  demosaic's GPU decode and conversion, its whole-frame develop without
  lateral CA, and the Blackmagic RAW GPU decode give the CPU's output
  exactly.

### The processing trace

Every developed frame carries a trace (`vkraw_core::trace`): each step that
ran (decode, hot pixels, lateral CA measure and warp, clip estimate, axial CA,
the highlight method's solve and finish, demosaic, colour, encode), where it
ran (GPU, GPU tiles, CPU, or cached) and its wall time. A step that did not
run is absent. The trace travels with the frame as its warnings do, through
`DevelopedFrame`, `scheduling::Timings` and the app's `FrameTimings`; it is
never kept on the shared backend, because frames overlap on the GPU.
`vkraw --trace` prints it per frame.

- The backend methods that may run on the GPU or fall back from it
  (`try_axial_ca_mosaic`, `solve_laplacian`, the `try_develop*` family,
  `try_demosaic_with_transfer`, `demosaic_routed`, `try_develop_braw`) report where they
  ran in a `Route`
  out-parameter the caller passes, starting from the CPU. The decode step
  carries the route of the clip's decode (`source::decode_on`), so a
  Blackmagic RAW frame decoded on the GPU shows as a GPU decode. The
  automatic backend's fallback puts its printed reason (out of memory,
  declined for this frame, GPU disabled) in the route's note; tiles after a
  whole frame ran out of memory say so too.
- A highlight method solves from inside its own stage, so it takes a
  `highlight::Solver` rather than the backend: one per stage call, which
  runs its Laplacian solves on the develop's backend and joins where they
  ran into the highlight step.
- The GPU's fused route is one step, "demosaic + colour". A lateral CA warp
  it applies inside that submit is recorded at zero time, "in the demosaic".
- A preview resumed from a cached boundary keeps the cached frame's steps,
  marked cached with the time they took then; cached steps leave the sum,
  which stays within the frame's total.
- A step the GPU ran carries a `GpuDetail`, which the GPU backend puts in
  the route: bytes uploaded or claimed (a parked copy) and the upload's
  time, the wait for the GPU, the host copy of the results, and the step's
  own waits for the GPU lock, measured by each acquisition and handed to
  the call that made it. Parts of one step (tiles, solves) add up.
  `vkraw --trace` prints it in a column.

#### Detailed GPU timing

The GPU's own execution time of a step needs timestamp queries, which cost
query sets, a resolve and a readback per call. It is off by default and
asked per frame, never per backend:

- `DevelopOptions::gpu_timing` asks for it; the develop puts it in each
  route it passes (`Route::timing`, `Solver::timed`), and the wrapping
  backends (automatic, memory-limited tiles) pass it to each attempt or
  tile (`Route::part`). Only a preview sets it: the app's `PreviewRequest`
  carries it for the viewed frame, not its prefetched neighbours, and the
  scheduler's batch path clears it, so a batch export is never timed. The
  CLI's runs are batches.
- The Vulkan backend enables `TIMESTAMP_QUERY` (and inside-encoder
  timestamps) whenever the adapter has them; that allocates nothing. Each
  GPU call keeps its own record (`profile::Frame`), created when it takes
  the lock and moved with the call through its unlocked wait and copy: a
  timed preview overlapping an untimed export frame keeps its own record,
  and only a timed call creates a query set. The demosaic times its whole
  submission and its stages; the axial CA pass and the Laplacian solve time
  their compute passes, summed over the pass's submissions.
- The timestamp buffers are created outside the arena and are not declared
  in any lease, so a timed frame takes the route an untimed one would. A
  failed or late timestamp read loses only the execution time, with a
  warning; the call's results stand. A timed demosaic publishes its full
  profile (per-stage times, host intervals, the arena's
  ledger) for the `benchmark` example's `--profile`.

---

## Memory: budgets and admission

RAW development needs a lot of memory. A 24 MP frame in 32-bit float RGB is
about 300 MB before scratch buffers, and the heavier algorithms need several
times that. vkraw does not start frames and hope they fit; it **admits** a frame
only when its estimated memory fits a budget.

```mermaid
flowchart TD
    A[Next file] --> P["Probe sensor size<br/>from metadata (no full decode)"]
    P --> K{Size known?}
    K -- yes --> E["Estimate the frame's<br/>largest phase"]
    K -- no --> X["Reserve the whole budget<br/>exclusively for decode"]
    E --> W{Fits remaining<br/>budget?}
    W -- no --> Wait["Wait for earlier frames<br/>to finish (or evict idle cache)"] --> W
    W -- yes --> Dec[Decode]
    X --> Dec
    Dec --> R["Re-measure now that pixels are known<br/>(e.g. RHI graph size from actual clipping)"]
    R --> Resize["Shrink or grow the reservation"]
    Resize --> Dev[Develop → Encode]
    Dev --> Rel["Release the reservation as soon<br/>as the EXR is written"]
```

How the estimate is built:

- **Largest phase, not the sum.** A frame moves through decode, highlights,
  demosaic, colour and encode one after another, so it reserves the biggest of
  these, not their total.
- **The shared workspace is counted once per develop turn.** Usually one frame
  develops at a time, so its demosaic scratch (and GPU buffers) is charged
  once across the batch, not once per queued frame. While two GPU frames
  overlap, it is charged twice; the second frame enters only if that fits,
  and otherwise waits its turn.
- **Retained GPU memory is the arena's.** Its free and leased blocks are
  the cached bytes the budget charges. Each GPU operation's lease declares
  the bytes planning reserved for it, so the two numbers come from one
  function per operation.
- **Sizes come from metadata.** For DNG, CR3, CR2, NEF, ARW, RW2, ORF and RAF,
  vkraw reads the sensor dimensions from the file header before decoding, so
  several frames can queue together safely. Unrecognised layouts take the whole budget
  while decoding, then shrink their reservation once the size is known.
- **Sources stored demosaiced are sized as RGB.** Canon sRAW/mRAW and linear
  DNGs hold the file, the decoder's samples and three f32 planes, and need no
  demosaic workspace. Their headers say so; a frame that turns out to be RGB
  after decode grows its reservation to the RGB plan.
- **Highlight memory is measured after decoding.** The `rhi` graph only covers
  clipped photosites. vkraw counts them after decoding and sizes the
  reservation to fit; an unclipped frame needs nothing extra.

The budgets you control:

| Option | Default | Meaning |
|---|---|---|
| `--memory-limit` | `auto`: 80% of available RAM, respecting container (cgroup) limits | Host memory for all frames in flight |
| `--gpu-memory-limit` | `auto`: 90% of VRAM (NVIDIA), 80% of available RAM capped at 65% of total (Metal unified memory), or 4 GiB if unknown | GPU buffers and readback |
| `--parallel` | 4 | Maximum frames in flight |
| `--threads` | all cores | Size of the shared CPU pool |

If a frame cannot fit even at its smallest, vkraw reports the exact figure, for
example `frame needs at least 251.26M of memory; memory limit is 128M`. Setting
the limit to that figure admits the frame.

The budget covers vkraw's own pixel storage. It does not cover the program's
fixed footprint (about 160–190 MiB with Vulkan loaded) or memory the system
allocator keeps for reuse (roughly 200–330 MiB over a batch). Handing that
memory back eagerly was measured to be 12–30% slower, so vkraw does not do it.
Leave this headroom when running in a tight container.

---

## Tiling: when a frame does not fit

When a whole frame's demosaic does not fit the memory budget, a GPU limit or
`--gpu-memory-limit`, vkraw splits the work into **tiles**. You get the same
image; the result is checked against whole-frame output in the test suite.

Each tile is processed with a **halo**, an extra border of input pixels around
the area it outputs. Demosaicing a pixel needs its neighbours, and the halo
provides them. Only the tile's interior is kept; the halo is discarded, so there
are no seams.

```mermaid
flowchart LR
    subgraph Frame["Full frame"]
        direction TB
        subgraph T1["Tile 1 input"]
            I1["interior 1"]
        end
        subgraph T2["Tile 2 input"]
            I2["interior 2"]
        end
    end
    T1 -- "demosaic tile<br/>(halo included)" --> O1["keep interior 1"]
    T2 -- "demosaic tile<br/>(halo included)" --> O2["keep interior 2"]
    O1 --> S[Stitched RGB frame]
    O2 --> S
```

Each algorithm declares how far its influence reaches:

| Algorithm | Halo per side | Why |
|---|---:|---|
| `dmod` | 9 px | Demodulation, one-sided runs and chroma |
| `dwi` | 6 px | Short directional chain |
| `gdwi` | 7 px | Green, chroma and median chain |
| `mhc` | 2 px | Fixed 5×5 stencil |
| `mlri` | 27 px | Guided filters stacked over several passes |
| `ri` | 28 px | Guided filters stacked over several passes |
| `half` | — | Half-size output; never tiled |
| `halfcd` | — | Half-size output, colours centred via colour differences; never tiled |
| `dmod (X-Trans)` | 11 px | One-sided runs, chroma fill and smoothing (X-Trans frames) |

How vkraw picks tile sizes:

- **Whole frames first.** Tiling only happens when necessary.
- **Cost model.** The halo is recomputed for every tile, so small tiles repeat
  work. Each tile also has a fixed overhead (allocation, copying, GPU dispatch),
  measured at the equivalent of roughly 30,000–80,000 pixels. vkraw prices each
  candidate layout as *repeated halo work + 65,536 pixels per tile* and picks
  the cheapest. The CPU and the GPU each have their own figure, currently the
  same.
- **A ceiling on waste.** A layout that would cost more than about eight whole
  frames of work is refused. The frame waits for memory or fails with its real
  requirement rather than running hundreds of times slower.
- **Bayer phase is preserved.** Tiles can start on odd rows or columns; each
  tile is told its Bayer offset so colours never shift.
- **Tiles finish their own colour.** Each tile is coloured as it completes,
  on the GPU or the CPU, so a tiled frame never needs a separate full-frame
  colour pass. For half-float output each tile is also rounded to half
  precision, so the whole frame needs about 10 bytes per pixel instead of 16.

What tiling does **not** do: decoding and EXR writing still hold the whole frame
in memory. In practice a 24 MP frame needs about 250 MB minimum with half-float
output.
Highlight reconstruction always works on the whole frame, because a clipped
region can be any size.

See [TILING.md](TILING.md) for the full accounting.

---

## Caching and reuse

Repeated setup work is a quiet cost in batch processing. vkraw keeps three kinds
of state between frames:

```mermaid
flowchart TB
    subgraph Life["Kept for the whole run"]
        CLIPS["Open clips and their frame indexes<br/>(at most 128 files open, process-wide)"]
        DEV["GPU device & queue"]
        PIPE["Compiled shader pipelines<br/>(compiled once, on first use)"]
        POOL["CPU worker pool"]
    end
    subgraph Frames["Kept between compatible frames"]
        WS["GPU arena: free buffers of every<br/>GPU operation (demosaic, axial CA,<br/>highlight solve)"]
    end
    subgraph Never["Rebuilt per frame"]
        PIX["Pixel data, EXR blocks"]
    end
```

- **Compiled pipelines** are built once per run. Shader compilation is one of
  the larger start-up costs, which is why one long batch beats many separate
  `vkraw` invocations.
- **GPU buffers** are kept in the arena after an operation finishes. A frame
  like the last one reuses every buffer and only updates its small parameter
  blocks; a larger one allocates what no free block serves and drops the
  smaller blocks it outgrew. Overlapping frames hold a lease each, so two
  sets of buffers are retained and charged.
- **Cached memory is charged to the budget.** Retained buffers count against
  the memory limit even when idle. If a new frame needs the space, the idle
  cache is evicted first. When the limit is tight, the cache yields to the
  frame.
- **Under pressure the longest released buffers go first.** The highlight
  solve, the axial CA pass and the demosaic release and lease in turn, so
  each evicts only what the others released longest ago, and only as much
  as it needs to fit.

---

## Numeric precision

- **Images are 32-bit float throughout,** on both CPU and GPU. There is no
  precision setting to choose, which keeps the two backends comparable.
- **Colour matrices are built in 64-bit,** including calibration
  interpolation, inversion and chromatic adaptation, and converted to 32-bit once
  for the per-pixel step.
- **The GPU uses compensated arithmetic.** GPUs have no fast 64-bit maths, so
  precision-sensitive sums in `ri` and `mlri` carry the rounding error
  alongside each value in a second float ("paired" or compensated arithmetic).
  This keeps them close to the CPU's 64-bit results.
- **Half-float rounding is exact.** WGSL lets the GPU round to half precision in
  either direction. vkraw does the rounding itself in the shader
  (round-to-nearest-even), so a fused GPU half output is bit-identical to the
  CPU writer's.
- **Out-of-range values are never clamped.** Negative values and values above
  1.0 pass through the whole pipeline. Only values that half-float cannot store
  (above 65504) or invalid NaN/∞ values stop a frame with an error.

---

## Writing the EXR

- **Half-float, ZIPS by default.** Half-float halves file size and is enough
  for scene-linear images. ZIPS is lossless. `--sample-type float`, `piz`/`zip`,
  or lossy `dwaa` are available.
- **Parallel compression.** An EXR is made of independent scanline blocks. vkraw
  compresses many blocks at once on the shared pool, in 32-scanline groups, and
  writes one batch while the next compresses. This took single-frame encode from
  about 0.76 s to 0.16 s in one measurement (2026-10-05 benchmark).
  The scheduler chooses how many blocks run at once from the number of workers
  and the memory budget. In a batch, every frame in flight has its own encoder,
  all on the same pool ([PERFORMANCE.md](PERFORMANCE.md#encoder-lanes-2026-10-26)).
- **Safe publication.** Each EXR is written to a temporary file next to the
  destination, flushed to disk, then renamed into place. You never see a
  half-written EXR, even after a crash or Ctrl-C.
- **Skip existing.** Existing outputs are skipped unless you pass `-O`, so an
  interrupted batch can be restarted cheaply.
- **Metadata.** Processing settings (`vkraw/…`, including the encoder's
  `encoder-blocks` and `encoder-lanes`) and decoded camera EXIF (`exif/…`) are
  stored in the file, so you can tell later exactly how a frame was made.

## Writing a ProRes movie

- **One scheduler, another encoder.** The scheduler takes any encoder output and
  a finalize step on its publishing thread. EXR output encodes a pending file
  and finalizes by publishing it; a movie run encodes each developed frame to
  a ProRes packet on the encoder lanes (curve table, optional `.cube` LUT,
  video-range YCbCr) and finalizes by appending it to the movie.
- **Streaming QuickTime.** Packets are appended to a 64-bit `mdat` in the order
  frames finish; each frame is its own chunk, so the sample table written at
  the end lists them in frame order wherever they landed. Only offsets and
  sizes stay in memory. Gaps and failed frames get black packets before the
  table is written, and the movie is published atomically like an EXR.
- **Y'CbCr on the device.** A movie asks each develop for
  `Output::Video`, carrying the movie's `prores::encode::VideoTarget` (curve
  table, cube, matrix rows, limits, bits, 4:2:2 or 4:4:4) and the frame's
  output crop. The Vulkan backend ends both of its output routes, the fused
  demosaic and the deferred develop, in the video epilogue
  (`crates/vulkan/src/video.rs`): one kernel colours each sample as the half
  pack does, rounds it to binary16 as `exr`'s f16 does, then applies the curve
  and LUT (WGSL shared with the viewer through `color::CURVE_LUT_WGSL`), the
  matrix and the pair average with every product and sum rounded as on the
  host. Only the cropped codes are read back (`Developed::Video`), and the
  encoder codes them as they are. Everything else (the CPU backend, tiled
  develops, codes beyond a binding) returns RGB, which `encode::convert`
  converts on the encoder lane. The two routes agree to within one code, so
  one movie may mix them. A trace step (`develop::VIDEO_STEP`) records the
  frames the backend converted.
- **Memory.** Planning reserves the YCbCr planes and packet per pixel
  (`codec_bytes_per_pixel`) on top of the developed frame.

## Writing a JPEG

- **Display-referred, like a movie.** ProRes and JPEG share
  `color::output::Transform` (the colorspace's curve table, then the optional
  `.cube` LUT); vkraw adds no display transform. The app keeps the colorspace
  and LUT in its own `display` settings, used by whichever display-referred
  format is chosen.
- **Per frame, like an EXR.** `jpeg::run` is a scheduler batch through the same
  encoder hook as a movie: each frame develops to half-float host RGB, is
  converted to 8-bit codes on the encoder lane (rows in parallel on the shared
  pool) and coded by jpeg-encoder, then published through the same pending
  temporary file as an EXR. Names, skipping and overwriting follow EXR output;
  the format only supplies the `.jpg` extension.
- **CPU only.** There is no device conversion yet: the codes are computed on
  the host from the half-float frame.
- **Strips in parallel.** A baseline file is cut into horizontal strips of
  whole MCU rows (8 or 16 pixels), as many as the encoder lane's share of the
  pool, each coded by its own jpeg-encoder with a restart interval equal to
  its MCU count. jpeg-encoder writes a restart marker only before an MCU, so
  each strip ends exactly where one goes: `splice` keeps the first strip's
  headers (height patched), then every strip's scan data with RSTn between.
  The result is byte for byte the file one encoder writes with that interval,
  which a test checks. About 10x on 24 MP with 32 threads (514 → 52 ms).
  Progressive scans and optimized Huffman tables span the image, so those
  stay on one thread. The interval is 16-bit, which caps a strip's height on
  very wide frames.
- **Pixel aspect** goes in the JFIF density as a unitless ratio, the same
  fraction a movie's `pasp` uses. Files carry no colour profile or metadata.
- **Memory.** Planning reserves the 8-bit codes, the coded strips and the
  spliced file per pixel on top of the developed frame.

## Crop and size

- **After the develop, per format.** `framing::Framing` (crop aspect, square
  pixels, resize, filter) lives in each format's settings beside its pixel
  aspect ratio. The encoder resolves the frame's ratio, plans the crop and
  size (`Framing::plan`), then frames the frame: an EXR (`scheduling`'s
  `encode_frame`) replaces its pixels by the resampled scene-linear RGB; ProRes
  and JPEG read a `color::output::Source`, the developed crop or the log
  codes resampled after the curve and before the LUT (`Transform::finish`).
- **A crop alone is free**: it only narrows the frame's crop rectangle.
- **Separable resampler** on the host, on the encoder lane: each output pixel
  centre maps to `(i + 0.5) / scale - 0.5`, the filter widens by `1 / scale`
  when shrinking, weights are normalised and edges repeat, as in
  OpenImageIO's `resize` (Blackman-Harris matches it to float precision).
  Rows run in parallel, across then down.
- **No GPU route.** A framed movie asks the develop for host half RGB instead
  of device Y'CbCr. A GPU resampler is possible later.
- **Memory.** Planning reserves the larger of the frame and its framed bound
  for the codec, plus the resampled f32 planes and the pass between the two
  axes. The bound assumes a square-pixel stretch of at most 2x.

---

## The GUI viewer

`vkraw-gui` runs the same pipeline. Its viewer develops the frame in memory to
32-bit float and draws it with its own shader, so the display shows the
processed numbers with only exposure and a simple gamma applied.

- **Previews share the batch's resources.** A preview goes through the same
  memory admission and the same development slot as batch frames. When both
  are waiting, they take turns, so a long batch cannot starve the viewer and
  the viewer cannot push memory past your limit. A turn owns the shared
  workspace and the GPU for its whole development; inside, the GPU has a single
  lock, so there is no lock order that could deadlock.
- **Superseded previews are dropped.** If you change a setting while a preview
  is pending, the older request is replaced instead of queuing behind it.
- **Edits restart from cached frames.** The viewed image keeps a frame at
  each stage it passes: decoded, after hot pixel repair, after highlight
  reconstruction, and, on the CPU backend, after interpolation and before the
  lowpass/sharpen filter. RHI also keeps its solve apart from neutralize, so
  neutralize runs alone. A frame is reused only while the file and every
  setting of the stages before it are unchanged; the result is bit-identical
  either way. White balance counts as a colour edit, unless the highlight
  method reads it (RHI with neutralize on, or gainmatch), when it reruns that
  method's use of it. Frames share storage until a stage writes one. The image
  shown before the current one stays finished, so toggling a setting back is
  immediate. After a preview the worker, once idle, decodes the previous and
  next images in the queue; after a step to another image it also develops
  them, and the image left behind stays finished, so stepping shows a finished
  image. Editing settings keeps this to the decode, because a develop cannot be
  stopped during highlight reconstruction and the next edit would wait behind
  it. Prefetching uses free memory only and never runs during an export. Cached
  frames are charged to the shared memory budget and evicted, finished images
  first, whenever a preview or export needs their room.
- **Colour edits show at once.** White balance, clip exposure and gamut are one matrix, the
  last linear step of a develop, and the viewer's pyramid is filtered in linear
  light. So while such an edit develops, the viewer's shader applies the matrix
  from the shown colour to the new one, and the develop replaces it when it
  finishes. Without a highlight method that reads white balance, the two match
  up to rounding. This is display only: exports never see it.
- **Display is separate.** Exposure, gamma and channel view only redraw the
  float image already held; they never re-run development. Display textures are
  tiled, uploaded on demand and capped at 384 MiB of the display GPU.

See [GUI.md](GUI.md).

---

## Practical advice

| You want… | Do this | Why |
|---|---|---|
| Fastest batch | One `vkraw` command for the whole folder, `--backend auto` | Pays GPU start-up and shader compilation once; keeps the workspace cached |
| Best speed on heavy algorithms | Use a GPU for `ri`, `mlri` | These gain the most (≈15× for `mlri` above) |
| Lower memory use | Lower `--parallel`, keep half-float output, set `--memory-limit` | Fewer frames in flight; half-float tiles need ~10 instead of 16 bytes/pixel |
| To share the GPU with other apps | `--gpu-memory-limit 2G` | vkraw tiles to stay inside it |
| To run in a container | Leave `--memory-limit auto` (it reads cgroup limits) and allow ~0.5 GB extra | The budget covers pixel storage, not process overhead |
| To compare algorithms fairly | `--sample-type float`, lossless compression, same WB/highlights/gamut | Removes rounding and compression from the comparison |
| A stage timing that looks odd | Read the per-frame line: `decode / demosaic / highlights / encode` | Colour counts only in `total`: it is fused into the GPU readback or each tile, or runs after the demosaic on the CPU path; stages overlap across frames, so they do not sum to wall time |

---

## Glossary

- **Bayer / CFA mosaic**: the sensor's grid of red, green and blue filters;
  each photosite records one colour.
- **Demosaic**: estimating the two missing colours at every photosite.
- **Scene-linear**: values proportional to scene light, with no tone curve.
- **Backend**: where computation runs: `cpu`, `gpu` (Vulkan) or `auto`.
- **Upload / readback**: copying data to or from GPU memory; often slower than
  the computation itself.
- **Submission**: a batch of GPU commands sent in one go. Fewer submissions mean
  less overhead.
- **Workspace**: the scratch buffers an algorithm needs while it runs.
- **Admission / reservation**: vkraw's check that a frame's memory fits the
  budget before it starts, and the amount it then holds until finished.
- **Tile / halo**: a piece of the frame processed separately, and the border of
  extra input pixels it needs to avoid seams.
- **Half-float**: 16-bit floating-point EXR samples, about 3 significant
  digits, range up to 65504.
- **Gamut**: the colour space of the output (camera native, ACEScg, Rec.2020,
  DaVinci Wide Gamut…).
