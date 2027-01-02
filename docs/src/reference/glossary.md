# Glossary

These terms describe how vkraw reads sensor data, processes frames and
writes images. For the distinctions between memory estimates and
reservations, see [Internal terminology](../internals/architecture.md#internal-terminology).

| Term | Definition |
| --- | --- |
| Active area | The light-sensitive region of a camera sensor (`ActiveArea`), excluding masked optical-black borders |
| Admission | The check that a frame fits the system and GPU memory budgets before decoding starts |
| Arena | A pool of GPU buffers that vkraw reuses across frames and processing stages |
| Backend | The processor that runs a stage. With `--backend auto`, vkraw selects the CPU or GPU. |
| Bayer mosaic | A repeating 2×2 colour filter array of one red, two green (`Gr` and `Gb`), and one blue photosite |
| CA (chromatic aberration) | Colour fringes caused by differences in magnification (lateral CA) or focus (axial CA) between wavelengths |
| CFA (colour filter array) | The grid of colour filters sitting over a sensor so each photosite records one colour channel |
| Clip | A RAW video file, such as an MLV, ProRes RAW or Blackmagic RAW recording, treated as a sequence of frames |
| Clip exposure | An exposure adjustment in stops, taken from the recording or set by the user, applied before gamut conversion |
| Decoder demosaic | Interpolation performed by the clip decoder, which supplies linear camera RGB to vkraw |
| Demosaic | Reconstructing the two missing colour channels at every photosite to produce full three-channel RGB |
| Display-referred | Image values prepared for a particular display. In vkraw, you can apply a 3D LUT to produce a display-referred export. |
| DMOD | The default demosaicing algorithm. It estimates green along several directions and uses that detail to reconstruct red and blue. |
| Donor | An unclipped sample below the repair threshold (`--rhi-threshold`) whose measured colour ratio helps reconstruct nearby highlights |
| Gamut | The RGB primary chromaticities and white point defining a linear colour space (such as `native`, `acescg`, `egamut2`, `dwg`, or `bmdwg5`) |
| Half-float (`fp16`) | IEEE 754 binary16 floating-point storage used by default in OpenEXR outputs, holding values up to `65504` |
| Halo | The border of extra input photosites added around each demosaic tile so interior tile pixels match whole-frame output without seams |
| Interpolation transfer | The odd-symmetric signed log curve (`s = 0.004`) applied before demosaicing and inverted before linear colour processing |
| Lease | An active memory reservation in the scheduler or GPU arena held by one frame or GPU operation until completion |
| LUT (lookup table) | A table that maps input colours to output colours. vkraw accepts three-dimensional `.cube` files. |
| MINRGB | The lowest of the aligned red, green and blue values at a photosite, with negative results set to zero. RHI uses this value to estimate brightness and calculate colour ratios. |
| Optical black | The masked part of the sensor used to measure the signal recorded in the absence of light |
| Photosite | A light-sensitive element on the sensor. In a colour filter array, each photosite measures one colour channel. |
| Post-filter | The default separable 9-tap raised-cosine lowpass and two-pixel sharpen filter that nulls the 2×2 Bayer grid frequency (`0.5` cycles/pixel) |
| Readback | Copying finished pixel or video buffers from GPU memory back to host RAM |
| Reduced decode | Decoding a clip directly at a smaller size. The available resolutions depend on the format. |
| RHI (Ratio Harmonic Infill) | The default method for reconstructing highlights. It estimates missing colour ratios from nearby samples while limiting how far colour spreads across edges. |
| Scene-linear | Scene-referred values directly proportional to scene radiance with no log curve or tone mapping |
| Scene-referred | Pixel values representing light in the photographed scene (either scene-linear or camera log encoded), prior to any display transform |
| Sensor-referred | Normalized linear sensor data before clip exposure or output gamut conversion (`--exposure off` or `--cfa`) |
| Sequence | A clip or a group of numbered still frames in one folder treated as a single unit for naming, playback, per-clip exposure, and ProRes export |
| X-Trans | Fujifilm's repeating 6×6 colour filter array containing 20 green, 8 red, and 8 blue photosites per tile |
