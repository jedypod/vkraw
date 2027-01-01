//! Backend contracts: algorithms declare their working set before admission.
use crate::image::{CfaImage, CfaKind, Interpolation, Linear, Plane, RgbImage, Size};
use anyhow::Result;
use std::sync::Arc;

/// A user-adjustable setting of a configurable method. Values travel as f64
/// in [`Setting`] order; a choice is the index of its option.
#[derive(Debug, Clone, Copy)]
pub struct Setting {
    /// Stable identifier, used in saved presets and metadata.
    pub id: &'static str,
    pub label: &'static str,
    /// One or two sentences: the effect, and the useful range.
    pub help: &'static str,
    pub kind: SettingKind,
    pub default: f64,
    /// Unit shown beside the value, or empty.
    pub unit: &'static str,
    /// Suggested slider span inside the legal range; exact entry may exceed it.
    pub slider: Option<(f64, f64)>,
}
#[derive(Debug, Clone, Copy)]
pub enum SettingKind {
    Integer {
        min: u64,
        max: u64,
    },
    /// Finite real number. `log` suggests a logarithmic control.
    Float {
        min: f64,
        max: f64,
        min_exclusive: bool,
        log: bool,
    },
    Choice(&'static [&'static str]),
    /// On or off, carried as 1 or 0.
    Bool,
}
impl Setting {
    /// Range and type check only; methods validate combinations themselves.
    pub fn check(&self, value: f64) -> anyhow::Result<()> {
        anyhow::ensure!(value.is_finite(), "{} must be finite", self.label);
        match self.kind {
            SettingKind::Integer { min, max } => anyhow::ensure!(
                value.fract() == 0. && value >= min as f64 && value <= max as f64,
                "{} must be a whole number from {min} to {max}",
                self.label
            ),
            SettingKind::Float {
                min,
                max,
                min_exclusive,
                ..
            } => anyhow::ensure!(
                (if min_exclusive {
                    value > min
                } else {
                    value >= min
                }) && value <= max,
                "{} must be {} {min} and at most {max}",
                self.label,
                if min_exclusive { "above" } else { "at least" }
            ),
            SettingKind::Choice(options) => anyhow::ensure!(
                value.fract() == 0. && value >= 0. && (value as usize) < options.len(),
                "{} must be one of {}",
                self.label,
                options.join(", ")
            ),
            SettingKind::Bool => anyhow::ensure!(
                value == 0. || value == 1.,
                "{} must be on (1) or off (0)",
                self.label
            ),
        }
        Ok(())
    }
}
/// An f32 setting as the f64 with the same shortest decimal form, so 0.4f32
/// reports 0.4 rather than 0.4000000059604645.
pub fn widen(value: f32) -> f64 {
    value.to_string().parse().unwrap_or(value as f64)
}
/// Check `values` against `settings` before a method interprets them.
pub fn check_settings(settings: &[Setting], values: &[f64]) -> anyhow::Result<()> {
    anyhow::ensure!(
        values.len() == settings.len(),
        "expected {} setting values, got {}",
        settings.len(),
        values.len()
    );
    for (setting, value) in settings.iter().zip(values) {
        setting.check(*value)?;
    }
    Ok(())
}

/// Every per-algorithm fact the planners, backends and documentation use,
/// declared once. Admission estimates, tile layouts and device workspace are
/// derived from it.
#[derive(Debug, Clone, Copy)]
pub struct Descriptor {
    /// Complete dependency radius each tile adds per side, including chained
    /// passes and iteration selection. None keeps the algorithm untiled.
    pub halo: Option<usize>,
    /// Host scratch per pixel beyond the mosaic and the RGB output.
    pub scratch_bytes_per_pixel: usize,
    /// The colour filter array kind the algorithm demosaics; frames of the
    /// other kind run that kind's default algorithm instead.
    pub cfa: CfaKind,
    /// The device implementation, if there is one.
    pub device: Option<DeviceLayout>,
    /// Output pixels per input pixel along each axis, as 1/n: 1 for full
    /// resolution, 2 when each 2x2 Bayer block becomes one RGB pixel.
    pub downsample: usize,
    /// Whether the algorithm must see scene-linear samples: the
    /// interpolation transfer is then bypassed.
    pub linear: bool,
}

/// A device implementation: its shader set and the storage it allocates.
/// Tiles need no alignment beyond the Bayer phase, which tiling carries in
/// each tile's pattern.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DeviceLayout {
    pub kernel: DeviceKernel,
    /// Device storage per pixel, including the RGB readback.
    pub bytes_per_pixel: usize,
    /// Fixed device storage: parameter blocks and placeholder bindings.
    pub fixed_bytes: usize,
    /// Buffers padded by a border on every side, if any.
    pub padding: Option<Padding>,
}

/// Device buffers allocated with `border` extra rows and columns on each side;
/// `bytes_per_pixel` is their combined size per padded pixel.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Padding {
    pub border: usize,
    pub bytes_per_pixel: usize,
}

/// The shader set a device implementation runs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DeviceKernel {
    Dwi,
    Gdwi,
    /// Malvar–He–Cutler: [`crate::algorithms::MHC`].
    Mhc,
    /// Half-resolution Bayer: [`crate::algorithms::HALF`].
    Half,
    /// Half-resolution Bayer colour differences: [`crate::algorithms::HALFCD`].
    HalfCd,
    Mlri,
    Ri,
    Dmod,
    /// X-Trans: [`crate::algorithms::Dmodx`].
    Dmodx,
}

impl DeviceLayout {
    /// Device storage for a frame of `size`, excluding profiling.
    pub fn bytes(&self, size: Size) -> Option<usize> {
        let padding = match self.padding {
            None => 0,
            Some(Padding {
                border,
                bytes_per_pixel,
            }) => {
                let padded = size
                    .width
                    .checked_add(2 * border)?
                    .checked_mul(size.height.checked_add(2 * border)?)?;
                (padded - size.pixels()).checked_mul(bytes_per_pixel)?
            }
        };
        size.pixels()
            .checked_mul(self.bytes_per_pixel)?
            .checked_add(padding)?
            .checked_add(self.fixed_bytes)
    }
}

/// A configured algorithm, possibly wrapped by the post-filter.
pub type Algorithm = Arc<dyn DemosaicAlgorithm>;

pub trait DemosaicAlgorithm: Send + Sync {
    /// Stable identifier.
    fn name(&self) -> &'static str;
    /// Short presentation name; defaults to the identifier.
    fn label(&self) -> &'static str {
        self.name()
    }
    /// One-sentence summary for choosers and tooltips.
    fn description(&self) -> &'static str {
        ""
    }
    /// Adjustable settings, in the order [`Self::configure`] takes values.
    fn settings(&self) -> &'static [Setting] {
        &[]
    }
    /// This instance's setting values, in [`Self::settings`] order.
    fn setting_values(&self) -> Vec<f64> {
        self.settings().iter().map(|s| s.default).collect()
    }
    /// A configured instance from validated `values` ([`Self::settings`]
    /// order). Algorithms with settings implement it; the others are shared
    /// statics that [`crate::algorithms::configure`] wraps.
    fn configure(&self, values: &[f64]) -> Result<Algorithm> {
        check_settings(self.settings(), values)?;
        anyhow::bail!("demosaic algorithm {} has no settings", self.name())
    }
    /// The lowpass/sharpen post-filter this instance applies after
    /// interpolation, if any ([`crate::postfilter::Filtered`]). Backends that
    /// implement the filter themselves consult it; `run_cpu` already includes it.
    fn post_filter(&self) -> Option<crate::postfilter::PostFilter> {
        None
    }
    /// This instance without the post-filter [`Self::post_filter`] names,
    /// for a preview that keeps the interpolation apart from the filter.
    fn unfiltered(&self) -> Option<&Algorithm> {
        None
    }
    /// The algorithm's single declaration of halo, scratch and device layout.
    fn descriptor(&self) -> Descriptor;
    fn run_cpu(&self, input: &CfaImage<Interpolation>) -> Result<RgbImage<Interpolation>>;
}

#[derive(Debug, Clone, Copy, Default)]
pub struct ResourceEstimate {
    pub host_bytes: usize,
    pub workspace_bytes: usize,
    pub device_bytes: usize,
}

/// A clip frame's decode, which a backend may run on its GPU with the rest of
/// the develop ([`ComputeBackend::try_develop_deferred`]): what the decoder
/// needs, and the levels its RGB is normalized by, `(v − black) / (white −
/// black)` as the host's decode normalizes it.
#[derive(Clone)]
pub enum DecodeJob {
    /// A Blackmagic RAW frame: its `sample`, decoded at `scale` (full size
    /// or a decoder downscale level) and reconstructed to linear camera RGB
    /// of `crop` (at that scale) with `params`. Its `coefficients` are
    /// entropy decoded with the frame, before the develop's turn, so frames
    /// waiting for the GPU decode them in parallel; the sample stays for a
    /// develop on the host.
    Braw {
        sample: std::sync::Arc<[u8]>,
        coefficients: std::sync::Arc<braw_rs::decoder::Coefficients>,
        scale: braw_rs::Scale,
        params: braw_rs::reconstruct::CameraParams,
        crop: braw_rs::reconstruct::Rect,
        black: f32,
        white: f32,
    },
    /// A full-size ProRes RAW frame's mosaic, for a develop whose host
    /// stages read only its highlights ([`crate::develop::defers_sparse`]):
    /// as [`MosaicJob::ProResRaw`] (`size` as stored, the mosaic coming out
    /// in `orientation`), with the oriented `pattern` and the sensor's
    /// normalized clip `margins`.
    ProResRawMosaic {
        packet: std::sync::Arc<[u8]>,
        table: std::sync::Arc<[f32]>,
        size: Size,
        orientation: crate::image::Orientation,
        pattern: crate::image::CfaPattern,
        margins: [f32; 3],
    },
    /// A ProRes RAW frame at a decoder downscale level: `packet` decoded at
    /// `scale` to red, green and blue code values, each looked up in
    /// `table` (the header curve and the normalization, 65536 entries),
    /// planes of `size` read from rows of `stride` pixels.
    ProResRawLevel {
        packet: std::sync::Arc<[u8]>,
        scale: proresraw_rs::Scale,
        table: std::sync::Arc<[f32]>,
        size: Size,
        stride: usize,
    },
}
impl DecodeJob {
    /// Bytes of the job's input, held until the develop.
    pub fn input_bytes(&self) -> usize {
        match self {
            Self::Braw {
                sample,
                coefficients,
                ..
            } => {
                sample.len()
                    + std::mem::size_of_val(coefficients.blocks.as_slice())
                    + coefficients.decoded.len()
            }
            Self::ProResRawLevel { packet, table, .. }
            | Self::ProResRawMosaic { packet, table, .. } => packet.len() + table.len() * 4,
        }
    }
    /// The warning about `skipped` tiles of frame `index` the decode could
    /// not decode, in the decoder's words as its host decode warns.
    pub fn skipped_warning(&self, index: u32, skipped: usize) -> String {
        match self {
            Self::Braw { .. } => format!(
                "{skipped} tiles of frame {index} were incomplete and decode as far as their data goes"
            ),
            Self::ProResRawLevel { .. } | Self::ProResRawMosaic { .. } => {
                format!("{skipped} tiles of frame {index} were invalid and decode as black")
            }
        }
    }
}

/// A clip frame's mosaic decode, which a backend may run on its GPU
/// ([`ComputeBackend::try_decode_mosaic`]).
pub enum MosaicJob<'a> {
    /// A ProRes RAW frame: `packet`, whose header is `header`, decoded to
    /// the code values of its coded picture; each visible sensel's code
    /// indexes `table` (the header curve and the normalization, 65536
    /// entries), and the visible picture of `size` comes out in
    /// `orientation`.
    ProResRaw {
        packet: &'a [u8],
        header: &'a proresraw_rs::FrameHeader,
        table: &'a [f32],
        size: Size,
        orientation: crate::image::Orientation,
    },
}

/// What [`ComputeBackend::try_park_mosaic`] measures on the mosaic for the
/// host besides parking it: the CFA clip estimator's samples
/// ([`crate::highlight::clipping::sample`]) on `grid`, a patch being flat
/// when its range is at most `ranges[channel]`, the channel of each 2×2
/// phase `(y & 1) * 2 + (x & 1)` being `channels[phase]`.
#[derive(Clone, Debug)]
pub struct ClipSampling {
    pub grid: crate::highlight::clipping::SampleGrid,
    pub ranges: [f32; 3],
    pub channels: [usize; 4],
}

/// A mosaic decoded and parked by [`ComputeBackend::try_park_mosaic`], none
/// of it read back but the clip estimator's samples.
pub struct ParkedMosaic {
    /// The copy, [`Resident::sparse`]: its host frame will hold only the
    /// tiles [`ComputeBackend::try_gather_tiles`] brings back.
    pub resident: Resident,
    pub samples: Option<crate::highlight::clipping::Samples>,
    pub skipped_tiles: usize,
}

/// The tiles of a parked mosaic of `size` (output orientation) a highlight
/// method reads: the `tile`-square tiles holding a sample above the
/// threshold of its 2×2 phase, `(y & 1) * 2 + (x & 1)`, grown by `grow`
/// tiles each way.
#[derive(Clone, Copy, Debug)]
pub struct HotTiles {
    pub size: Size,
    pub tile: usize,
    pub thresholds: [f32; 4],
    pub grow: usize,
}

/// The tiles of a `tiles_x` × `tiles_y` grid whose bit `mask` sets (bit `t`
/// of word `t / 32` for tile `t`, row by row), grown by `grow` tiles each
/// way, in index order: [`HotTiles`] and [`RgbHotTiles`] after the marking.
pub fn grown_tiles(mask: &[u32], (tiles_x, tiles_y): (usize, usize), grow: usize) -> Vec<u32> {
    let set = |t: usize| mask[t / 32] >> (t % 32) & 1 != 0;
    let mut out = Vec::new();
    for ty in 0..tiles_y {
        for tx in 0..tiles_x {
            let near = (ty.saturating_sub(grow)..=(ty + grow).min(tiles_y - 1)).any(|y| {
                (tx.saturating_sub(grow)..=(tx + grow).min(tiles_x - 1))
                    .any(|x| set(y * tiles_x + x))
            });
            if near {
                out.push((ty * tiles_x + tx) as u32);
            }
        }
    }
    out
}

/// The tiles of RGB planes of `size` parked by [`ComputeBackend::try_park_rgb`]
/// (output orientation) that a highlight method reads: the `tile`-square
/// tiles holding a sample of any plane above that plane's threshold, grown
/// by `grow` tiles each way. A tile is read in all three planes.
#[derive(Clone, Copy, Debug)]
pub struct RgbHotTiles {
    pub size: Size,
    pub tile: usize,
    pub thresholds: [f32; 3],
    pub grow: usize,
}
impl RgbHotTiles {
    /// The tile grid, columns by rows.
    pub fn grid(&self) -> (usize, usize) {
        (
            self.size.width.div_ceil(self.tile),
            self.size.height.div_ceil(self.tile),
        )
    }
    /// The bit mask of the tiles holding a sample above its plane's
    /// threshold, before growing ([`grown_tiles`]).
    pub fn mask(&self, image: &RgbImage<Linear>) -> Vec<u32> {
        let (tiles_x, tiles_y) = self.grid();
        let mut mask = vec![0u32; (tiles_x * tiles_y).div_ceil(32)];
        let width = self.size.width;
        for (plane, threshold) in image.planes().iter().zip(self.thresholds) {
            for (p, &v) in plane.data().iter().enumerate() {
                if v > threshold {
                    let t = (p / width / self.tile) * tiles_x + p % width / self.tile;
                    mask[t / 32] |= 1 << (t % 32);
                }
            }
        }
        mask
    }
    /// `image` with every sample outside the grown tiles zero: what a
    /// backend's gather returns, as the host computes it.
    pub fn gather(&self, image: &RgbImage<Linear>) -> Result<RgbImage<Linear>> {
        anyhow::ensure!(image.size() == self.size, "hot tiles of another size");
        let grid = self.grid();
        let list = grown_tiles(&self.mask(image), grid, self.grow);
        let (width, height, tile) = (self.size.width, self.size.height, self.tile);
        let planes = image.planes().each_ref().map(|plane| {
            let mut samples = vec![0f32; self.size.pixels()];
            for &t in &list {
                let (x0, y0) = (t as usize % grid.0 * tile, t as usize / grid.0 * tile);
                let n = tile.min(width - x0);
                for y in y0..(y0 + tile).min(height) {
                    let row = y * width + x0..y * width + x0 + n;
                    samples[row.clone()].copy_from_slice(&plane.data()[row]);
                }
            }
            Plane::new(self.size, samples)
        });
        let [r, g, b] = planes;
        RgbImage::from_planes([r?, g?, b?])
    }
}

/// RGB planes decoded and parked by [`ComputeBackend::try_park_rgb`], none
/// of them read back.
pub struct ParkedRgb {
    /// The copy, [`Resident::sparse`]: its host frame holds only the tiles
    /// [`ComputeBackend::try_gather_rgb_tiles`] brings back; sites are
    /// `channel * pixels + index`.
    pub resident: Resident,
    pub skipped_tiles: usize,
}

/// A mosaic decoded by [`ComputeBackend::try_decode_mosaic`].
pub struct DecodedMosaic {
    /// The normalized mosaic in its orientation, as the host decode
    /// normalizes it.
    pub plane: Plane,
    /// The copy kept on the GPU for the frame's demosaic to claim.
    pub resident: Option<Resident>,
    /// Tiles the decode skipped.
    pub skipped_tiles: usize,
}

/// A frame developed by [`ComputeBackend::try_develop_deferred`].
pub struct GpuDeveloped {
    /// The output in its orientation, colour applied.
    pub developed: Developed,
    /// Tiles the decode could not finish.
    pub skipped_tiles: usize,
}

/// Output RGB from [`ComputeBackend::try_develop`], colour applied.
pub enum Developed {
    Rgb(RgbImage<Linear>),
    /// Already rounded to EXR binary16.
    Half(crate::image::HalfRgbImage),
    /// Kept on the GPU ([`Output::Gpu`]).
    Gpu(GpuImage),
    /// Y'CbCr codes of [`Output::Video`]'s crop.
    Video(crate::prores::encode::VideoPlanes),
}
impl Developed {
    /// Binary16 samples, rounding f32 output as the EXR writer would; an
    /// error for a frame kept on the GPU.
    pub fn into_half(self) -> Result<crate::image::HalfRgbImage> {
        match self {
            Self::Rgb(rgb) => Ok(crate::image::HalfRgbImage::from_rgb(&rgb)),
            Self::Half(half) => Ok(half),
            Self::Gpu(_) => anyhow::bail!("a frame kept on the GPU has no host samples"),
            Self::Video(_) => anyhow::bail!("a Y'CbCr frame has no RGB samples"),
        }
    }
}
/// A developed frame a backend kept on its GPU ([`Output::Gpu`]) for a
/// window drawing with the same device. Core does not look inside: the
/// backend that made it and the window know its type.
#[derive(Clone)]
pub struct GpuImage {
    /// The frame's size, in output orientation.
    pub size: Size,
    /// Device bytes it holds.
    pub bytes: usize,
    pub image: Arc<dyn std::any::Any + Send + Sync>,
}
impl std::fmt::Debug for GpuImage {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GpuImage")
            .field("size", &self.size)
            .field("bytes", &self.bytes)
            .finish_non_exhaustive()
    }
}

/// A copy of a frame's mosaic that a backend kept on its GPU after an
/// operation, which a later develop may claim instead of uploading the
/// mosaic. It travels with the host frame ([`crate::raw::RawFrame`]): every
/// host write to the mosaic after the operation either records the sites it
/// rewrote, which the backend then patches on the GPU, or bumps the
/// revision, after which the copy is stale and the mosaic is uploaded.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Resident {
    frame: u64,
    revision: u32,
    patch: Vec<u32>,
    /// Set for a sparse copy, and shared by its clones: the backend keeps
    /// the copy through a trim while any of them lives.
    sparse: Option<Arc<()>>,
}
impl Resident {
    /// The copy a backend kept under `frame`, which names it among all the
    /// process's copies.
    pub fn new(frame: u64) -> Self {
        Self {
            frame,
            revision: 0,
            patch: Vec::new(),
            sparse: None,
        }
    }
    /// A copy whose host frame holds only some of the mosaic (the tiles a
    /// highlight method reads): the develop must claim the copy, and any
    /// route that would use the host's samples instead fails with
    /// [`SparseDeclined`].
    pub fn sparse(frame: u64) -> Self {
        Self {
            sparse: Some(Arc::default()),
            ..Self::new(frame)
        }
    }
    pub fn is_sparse(&self) -> bool {
        self.sparse.is_some()
    }
    /// For a sparse copy, a reference that is dead once no host frame needs
    /// the copy.
    pub fn needed(&self) -> Option<std::sync::Weak<()>> {
        self.sparse.as_ref().map(Arc::downgrade)
    }
    pub fn frame(&self) -> u64 {
        self.frame
    }
    /// Unrecorded host writes since the copy was kept.
    pub fn revision(&self) -> u32 {
        self.revision
    }
    /// Record a host write the patch does not cover.
    pub fn bump(&mut self) {
        self.revision += 1;
    }
    /// Record host writes to `sites`, sample indices of the mosaic, whose
    /// current values the GPU copy needs. A site beyond `u32` bumps instead.
    pub fn record(&mut self, sites: impl IntoIterator<Item = usize>) {
        for site in sites {
            match u32::try_from(site) {
                Ok(site) => self.patch.push(site),
                Err(_) => self.bump(),
            }
        }
    }
    /// The sites to patch, or None when an unrecorded write made the copy
    /// stale.
    pub fn patch(&self) -> Option<&[u32]> {
        (self.revision == 0).then_some(&self.patch)
    }
}

/// A develop of a frame whose host mosaic is sparse ([`Resident::sparse`])
/// could not use its GPU copy; the caller decodes the frame in full and
/// develops it again.
#[derive(Debug)]
pub struct SparseDeclined;
impl std::fmt::Display for SparseDeclined {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("the frame's GPU copy could not be used")
    }
}
impl std::error::Error for SparseDeclined {}

/// A frame decoded and reconstructed to RGB by
/// [`ComputeBackend::try_develop_braw`].
#[derive(Debug)]
pub struct DecoderPlanes {
    /// R, G and B, each row-major and tightly packed at the frame's size,
    /// with the values of the decoder's host conversion.
    pub planes: [Vec<f32>; 3],
    /// Tiles the decode could not finish (a tile cut short).
    pub skipped_tiles: usize,
}

/// Where a call ran: the methods that may run on a GPU, or fall back from
/// it, report it in a [`Route`] the caller passes, starting from the CPU.
pub use crate::trace::Route;

/// The samples a GPU develop returns.
#[derive(Clone, Debug, PartialEq)]
pub enum Output {
    /// f32 RGB on the host.
    Float,
    /// RGB rounded to EXR binary16 on the host.
    Half,
    /// RGB kept on the GPU as a [`GpuImage`], for a window drawing with the
    /// backend's device. A backend that cannot keep a frame there (the
    /// host, a tiled develop, a frame beyond its texture size) returns
    /// [`Developed::Rgb`] instead.
    Gpu,
    /// A movie frame's Y'CbCr codes ([`Developed::Video`]). A backend that
    /// cannot convert this frame on its device returns [`Developed::Half`] or
    /// [`Developed::Rgb`] instead, which the encoder converts on the host.
    Video(VideoOutput),
}
impl Output {
    /// Whether host RGB this output may fall back to is best rounded to
    /// binary16: the movie encoder reads no more than half precision.
    pub fn half_fallback(&self) -> bool {
        matches!(self, Self::Half | Self::Video(_))
    }
    /// This output with [`VideoOutput::crop`] set to `crop` when unset.
    pub fn cropped(self, crop: crate::image::Rect) -> Self {
        match self {
            Self::Video(VideoOutput { target, crop: None }) => Self::Video(VideoOutput {
                target,
                crop: Some(crop),
            }),
            output => output,
        }
    }
}
/// What [`Output::Video`] converts to, and which part of the frame.
#[derive(Clone, Debug, PartialEq)]
pub struct VideoOutput {
    pub target: std::sync::Arc<crate::prores::encode::VideoTarget>,
    /// The rectangle of the developed frame to convert, in its output
    /// orientation and pixels; None converts the whole frame. A develop sets
    /// it to its output crop before asking the backend.
    pub crop: Option<crate::image::Rect>,
}
impl From<crate::encoding::ExrSampleType> for Output {
    fn from(sample_type: crate::encoding::ExrSampleType) -> Self {
        match sample_type {
            crate::encoding::ExrSampleType::Float => Self::Float,
            crate::encoding::ExrSampleType::Half => Self::Half,
        }
    }
}

pub trait ComputeBackend: Send + Sync {
    /// Fails once the develop this backend runs has been cancelled, with
    /// [`crate::scheduling::Cancelled`]. A develop calls it between its
    /// stages, so a superseded one stops after the stage it is in instead
    /// of running to the end. Backends themselves never cancel; a scheduled
    /// develop's [`crate::tiling::MemoryLimitedBackend`] does.
    fn checkpoint(&self) -> Result<()> {
        Ok(())
    }
    /// Solve a prepared graph-Laplacian hierarchy (image-wide highlight
    /// infill). CPU is the default; devices execute the same flat layout.
    fn solve_laplacian(
        &self,
        system: &crate::laplacian::Hierarchy,
        budget: crate::laplacian::Budget,
        _route: &mut Route,
    ) -> Result<Vec<f32>> {
        system.solve_cpu(budget)
    }
    /// [`crate::axial_ca::correct_mosaic`] on this backend's GPU: the
    /// corrected mosaic and, when the GPU kept it, its [`Resident`] copy; or
    /// None when it takes no such frame, which the host pass then corrects.
    /// A GPU error is an error: falling back is the caller's policy.
    fn try_axial_ca_mosaic(
        &self,
        _: &CfaImage<Linear>,
        _: [f32; 3],
        _: &crate::axial_ca::Settings,
        _: &mut Route,
    ) -> Result<Option<(Plane, Option<Resident>)>> {
        Ok(None)
    }
    /// GPU bytes [`Self::try_axial_ca_mosaic`] needs for a frame of `size`,
    /// or None when this backend would decline it, so planning reserves
    /// nothing for it.
    fn axial_ca_bytes(&self, _: Size, _: &crate::axial_ca::Settings) -> Option<usize> {
        None
    }
    /// Decode a Blackmagic RAW `sample` at full size and reconstruct the
    /// rectangle `crop` of its coded picture to linear camera RGB with
    /// `params` on this backend's GPU, with the values of braw_rs's host
    /// reconstruction; or None when it takes no such frame, which the host
    /// then decodes. A GPU error is an error: falling back is the caller's
    /// policy.
    fn try_develop_braw(
        &self,
        _sample: &[u8],
        _params: &braw_rs::reconstruct::CameraParams,
        _crop: braw_rs::reconstruct::Rect,
        _route: &mut Route,
    ) -> Result<Option<DecoderPlanes>> {
        Ok(None)
    }
    /// Decode `job`'s mosaic on this backend's GPU and keep a copy there for
    /// the frame's demosaic to claim ([`Resident`]), returning the
    /// normalized mosaic for the host stages; or None when it takes no such
    /// frame, which the host then decodes. A GPU error is an error: falling
    /// back is the caller's policy.
    fn try_decode_mosaic(
        &self,
        _job: MosaicJob<'_>,
        _route: &mut Route,
    ) -> Result<Option<DecodedMosaic>> {
        Ok(None)
    }
    /// [`Self::try_decode_mosaic`] without its readback: the mosaic parked
    /// for the demosaic to claim, and only `sampling`'s samples read back;
    /// or None when it takes no such frame. A GPU error is an error.
    fn try_park_mosaic(
        &self,
        _job: MosaicJob<'_>,
        _sampling: Option<&ClipSampling>,
        _route: &mut Route,
    ) -> Result<Option<ParkedMosaic>> {
        Ok(None)
    }
    /// The host frame of a parked mosaic ([`Self::try_park_mosaic`]): a
    /// plane of `tiles.size` holding the parked samples in the tiles
    /// `tiles` names and 0 elsewhere; or None when the copy is gone or the
    /// backend takes no such request.
    fn try_gather_tiles(
        &self,
        _resident: &Resident,
        _tiles: &HotTiles,
        _route: &mut Route,
    ) -> Result<Option<Plane>> {
        Ok(None)
    }
    /// Whether this backend may take frames
    /// [`Self::try_develop_deferred`], so a develop asks clips for deferred
    /// frames ([`crate::develop::defers`]).
    fn develops_deferred(&self) -> bool {
        false
    }
    /// Whether this backend parks mosaics and gathers their tiles
    /// ([`Self::try_park_mosaic`], [`Self::try_gather_tiles`]), so a develop
    /// whose host stages read only highlights asks clips for deferred
    /// mosaics.
    fn develops_sparse(&self) -> bool {
        false
    }
    /// Whether this backend parks deferred RGB, gathers its tiles and
    /// develops it patched ([`Self::try_park_rgb`],
    /// [`Self::try_gather_rgb_tiles`], [`Self::try_develop_parked_rgb`]), so
    /// a develop whose only host stage on the RGB is a highlight method with
    /// a [`crate::highlight::HighlightReconstruction::sparse_rgb_fraction`]
    /// asks clips for deferred RGB.
    fn develops_sparse_rgb(&self) -> bool {
        false
    }
    /// [`Self::try_develop_deferred`]'s decode alone: the RGB decoded,
    /// normalized and turned to `orientation`, parked for
    /// [`Self::try_develop_parked_rgb`] and none of it read back; or None
    /// when it takes no such frame. A GPU error is an error.
    fn try_park_rgb(
        &self,
        _job: &DecodeJob,
        _orientation: crate::image::Orientation,
        _route: &mut Route,
    ) -> Result<Option<ParkedRgb>> {
        Ok(None)
    }
    /// The host frame of parked RGB ([`Self::try_park_rgb`]): planes of
    /// `tiles.size` holding the parked samples in the tiles `tiles` names
    /// and 0 elsewhere, as [`RgbHotTiles::gather`]; or None when the copy is
    /// gone or the backend takes no such request.
    fn try_gather_rgb_tiles(
        &self,
        _resident: &Resident,
        _tiles: &RgbHotTiles,
        _route: &mut Route,
    ) -> Result<Option<RgbImage<Linear>>> {
        Ok(None)
    }
    /// Develop parked RGB ([`Self::try_park_rgb`]) as
    /// [`Self::try_develop_deferred`] develops its decode, after writing
    /// `image`'s samples at the sites `resident` recorded into the copy.
    /// The planes are parked in the output orientation, so `correction`
    /// applies only to frames parked as stored. None when the copy is gone
    /// or the backend takes no such frame; the copy is used up either way.
    #[allow(clippy::too_many_arguments)]
    fn try_develop_parked_rgb(
        &self,
        _resident: &Resident,
        _image: &RgbImage<Linear>,
        _color: &crate::color::processing::PixelColor,
        _output: Output,
        _correction: Option<crate::lateral_ca::Correction>,
        _post: Option<crate::postfilter::RgbPostFilter>,
        _route: &mut Route,
    ) -> Result<Option<GpuDeveloped>> {
        Ok(None)
    }
    /// Decode `job` and develop the RGB that needs no host stage, all on
    /// this backend's GPU: `post` (the post-filter, before everything
    /// else), `correction` (a lateral CA warp with a known
    /// solve, of the planes as stored), `color`, `orientation` and, for half
    /// output, the binary16 rounding, returning the developed frame as
    /// [`Self::try_develop`] does; or None when it takes no such frame,
    /// which the host then decodes and develops. A GPU error is an error:
    /// falling back is the caller's policy.
    #[allow(clippy::too_many_arguments)]
    fn try_develop_deferred(
        &self,
        _job: &DecodeJob,
        _orientation: crate::image::Orientation,
        _color: &crate::color::processing::PixelColor,
        _output: Output,
        _correction: Option<crate::lateral_ca::Correction>,
        _post: Option<crate::postfilter::RgbPostFilter>,
        _route: &mut Route,
    ) -> Result<Option<GpuDeveloped>> {
        Ok(None)
    }
    fn supports_transfer(
        &self,
        _: &dyn DemosaicAlgorithm,
        _: &dyn crate::transfer::DemosaicTransfer,
    ) -> bool {
        false
    }
    /// Linear Bayer to linear RGB without modifying the original host input.
    /// None requests the ordinary CPU transfer wrapper, also after auto fallback.
    fn try_demosaic_with_transfer(
        &self,
        _: &dyn DemosaicAlgorithm,
        _: &CfaImage<Linear>,
        _: &dyn crate::transfer::DemosaicTransfer,
        _: &mut Route,
    ) -> Result<Option<RgbImage<Linear>>> {
        Ok(None)
    }
    /// Linear Bayer to output RGB with the pointwise colour step as a fixed
    /// epilogue: demosaic transfer, demosaic, inverse transfer, then `color`
    /// (white balance and gamut). Half output may also be rounded to EXR
    /// binary16 here, returning [`Developed::Half`]; otherwise the writer
    /// rounds. Samples must be finite (and, when rounded here, within the binary16
    /// range), or the call fails with the same errors as the host path. None
    /// requests the host path, which also handles whole-frame CPU fallback.
    fn try_develop(
        &self,
        _: &dyn DemosaicAlgorithm,
        _: &CfaImage<Linear>,
        _: &dyn crate::transfer::DemosaicTransfer,
        _: &crate::color::processing::PixelColor,
        _: Output,
    ) -> Result<Option<Developed>> {
        Ok(None)
    }
    /// [`Self::try_develop`] of a mosaic of which `resident` names a copy
    /// on this backend's GPU, which it may use instead of uploading `input`,
    /// reporting where it ran in `route`.
    #[allow(clippy::too_many_arguments)]
    fn try_develop_resident(
        &self,
        algorithm: &dyn DemosaicAlgorithm,
        input: &CfaImage<Linear>,
        curve: &dyn crate::transfer::DemosaicTransfer,
        color: &crate::color::processing::PixelColor,
        output: Output,
        _resident: Option<&Resident>,
        _route: &mut Route,
    ) -> Result<Option<Developed>> {
        self.try_develop(algorithm, input, curve, color, output)
    }
    /// [`Self::try_develop`] with lateral CA correction between the
    /// post-filter's lowpass and its sharpen term (after the demosaic when
    /// there is no post-filter), as the host route applies it: only the
    /// measurement ([`crate::lateral_ca::estimate_from_downsampled`]) runs on
    /// the host. None requests the host route.
    #[allow(clippy::too_many_arguments)]
    fn try_develop_lateral_ca(
        &self,
        _: &dyn DemosaicAlgorithm,
        _: &CfaImage<Linear>,
        _: &dyn crate::transfer::DemosaicTransfer,
        _: &crate::color::processing::PixelColor,
        _: Output,
        _: crate::lateral_ca::Correction,
        _: &mut Route,
    ) -> Result<Option<Developed>> {
        Ok(None)
    }
    /// Workspace [`Self::try_develop_lateral_ca`] needs beyond
    /// [`Self::transfer_working_bytes`], or None when this backend has no
    /// such route for `algorithm` and `curve`, so planning reserves the host
    /// route's planes instead.
    fn lateral_ca_bytes(
        &self,
        _: Size,
        _: &dyn DemosaicAlgorithm,
        _: &dyn crate::transfer::DemosaicTransfer,
    ) -> Option<usize> {
        None
    }
    /// [`Self::try_develop`] of a Bayer mosaic whose lateral CA correction
    /// ([`crate::lateral_ca::mosaic::warp`]) is still to be applied, which
    /// this backend applies before demosaicing. None leaves the correction
    /// to the host, which then applies it and calls [`Self::try_develop`].
    #[allow(clippy::too_many_arguments)]
    fn try_develop_mosaic_lateral_ca(
        &self,
        _: &dyn DemosaicAlgorithm,
        _: &CfaImage<Linear>,
        _: &dyn crate::transfer::DemosaicTransfer,
        _: &crate::color::processing::PixelColor,
        _: Output,
        _: &crate::lateral_ca::mosaic::MosaicCorrection,
        _: &mut Route,
    ) -> Result<Option<Developed>> {
        Ok(None)
    }
    /// Workspace [`Self::try_develop_mosaic_lateral_ca`] needs beyond
    /// [`Self::transfer_working_bytes`] for a whole Bayer frame of `size`,
    /// or None when this backend would not correct it, so the highlight
    /// stage corrects the mosaic on the host instead. A frame that does not
    /// fit whole is declined here, so the decision is made once, up front.
    fn mosaic_lateral_ca_bytes(
        &self,
        _: Size,
        _: &dyn DemosaicAlgorithm,
        _: &dyn crate::transfer::DemosaicTransfer,
    ) -> Option<usize> {
        None
    }
    fn name(&self) -> &'static str;
    /// The GPU's state for display, or None for a backend without one.
    fn gpu_status(&self) -> Option<crate::gpu_status::GpuStatus> {
        None
    }
    fn supports(&self, algorithm: &dyn DemosaicAlgorithm) -> bool;
    /// Working set of the route [`Self::demosaic`] takes, including any
    /// fallback it runs on the same input.
    fn working_bytes(&self, size: Size, algorithm: &dyn DemosaicAlgorithm) -> Result<usize>;
    /// Working set of the transfer route ([`Self::try_demosaic_with_transfer`]
    /// and [`Self::try_develop`]) for `curve`. A backend whose transfer
    /// route falls back returns None instead of running the fallback on the
    /// same input, so callers re-plan host work within their allowance.
    fn transfer_working_bytes(
        &self,
        size: Size,
        algorithm: &dyn DemosaicAlgorithm,
        _: &dyn crate::transfer::DemosaicTransfer,
    ) -> Result<usize> {
        self.working_bytes(size, algorithm)
    }
    fn resources(&self, size: Size, algorithm: &dyn DemosaicAlgorithm) -> Result<ResourceEstimate> {
        Ok(ResourceEstimate {
            host_bytes: self.working_bytes(size, algorithm)?,
            ..Default::default()
        })
    }
    fn cached_workspace_bytes(&self) -> usize {
        0
    }
    /// How many develops of a frame like this one may run at once. A
    /// backend that copies one frame's download out while the next frame
    /// records and computes returns 2 when two workspaces fit its storage;
    /// its retained storage then includes both. One keeps develops serial.
    fn develop_lanes(&self, _: Size, _: &dyn DemosaicAlgorithm) -> usize {
        1
    }
    /// As [`Self::develop_lanes`], for a deferred develop
    /// ([`Self::try_develop_deferred`]) of `job` to planes of `size`, with a
    /// lateral CA correction when `lateral` and the post-filter when `post`;
    /// parked between its decode and its develop while the host repairs
    /// its highlights when `parked` ([`Self::try_park_rgb`]).
    fn deferred_lanes(
        &self,
        _: &DecodeJob,
        _: Size,
        _lateral: bool,
        _post: bool,
        _parked: bool,
    ) -> usize {
        1
    }
    /// Trim idle storage to the admitted processing allowance, on the processing
    /// thread before execution (never from decoder admission). A sparse frame's
    /// copy ([`Resident::sparse`]) is not idle while the frame lives.
    fn trim_workspace(&self, _: usize, _: Size) {}
    /// Release idle retained storage before allocation retries or CPU fallback.
    fn release_workspace(&self) {}
    /// Binding, dispatch and optional device-memory limits. Core tiling uses
    /// this independently of the complete pipeline's host-memory reservation.
    fn validate_frame(&self, _: Size, _: &dyn DemosaicAlgorithm) -> Result<()> {
        Ok(())
    }
    /// Host fallback when this backend's device limits reject every efficient
    /// plan for a frame (for example, when live device memory is exhausted).
    fn fallback_backend(&self) -> Option<&dyn ComputeBackend> {
        None
    }
    /// Only resource failures may be retried using smaller tiles.
    fn is_memory_error(&self, _: &anyhow::Error) -> bool {
        false
    }

    fn demosaic(
        &self,
        algorithm: &dyn DemosaicAlgorithm,
        input: &CfaImage<Interpolation>,
    ) -> Result<RgbImage<Interpolation>>;
    /// [`Self::demosaic`], reporting where it ran in `route`. A backend that
    /// may demosaic on a GPU implements it, and [`Self::demosaic`] with it.
    fn demosaic_routed(
        &self,
        algorithm: &dyn DemosaicAlgorithm,
        input: &CfaImage<Interpolation>,
        _route: &mut Route,
    ) -> Result<RgbImage<Interpolation>> {
        self.demosaic(algorithm, input)
    }
}

pub struct CpuBackend;
impl ComputeBackend for CpuBackend {
    fn name(&self) -> &'static str {
        "cpu"
    }
    fn supports(&self, _: &dyn DemosaicAlgorithm) -> bool {
        true
    }
    fn working_bytes(&self, size: Size, algorithm: &dyn DemosaicAlgorithm) -> Result<usize> {
        // Mosaic + RGB + declared scratch. Includes scratch for both chroma planes.
        let per_pixel = crate::tiling::FRAME_BUFFER_BYTES_PER_PIXEL
            .checked_add(algorithm.descriptor().scratch_bytes_per_pixel)
            .ok_or_else(|| anyhow::anyhow!("working set size overflow"))?;
        size.pixels()
            .checked_mul(per_pixel)
            .ok_or_else(|| anyhow::anyhow!("working set size overflow"))
    }
    fn resources(&self, size: Size, algorithm: &dyn DemosaicAlgorithm) -> Result<ResourceEstimate> {
        let host_bytes = size
            .pixels()
            .checked_mul(crate::tiling::FRAME_BUFFER_BYTES_PER_PIXEL)
            .ok_or_else(|| anyhow::anyhow!("host size overflow"))?;
        Ok(ResourceEstimate {
            host_bytes,
            workspace_bytes: self.working_bytes(size, algorithm)? - host_bytes,
            device_bytes: 0,
        })
    }
    fn demosaic(
        &self,
        algorithm: &dyn DemosaicAlgorithm,
        input: &CfaImage<Interpolation>,
    ) -> Result<RgbImage<Interpolation>> {
        anyhow::ensure!(
            algorithm.descriptor().cfa == input.pattern.kind(),
            "{} does not support a {:?} CFA",
            algorithm.name(),
            input.pattern.kind()
        );
        let out = algorithm.run_cpu(input)?;
        out.ensure_finite()?;
        Ok(out)
    }
}

#[cfg(test)]
mod grown_tiles_tests {
    use super::grown_tiles as grown;

    #[test]
    fn grown_tiles_cover_the_neighbourhood_and_stay_in_the_grid() {
        // A 5x4 grid with tiles 6 (1,1) and 19 (4,3) set.
        let mask = [1u32 << 6 | 1 << 19];
        assert_eq!(grown(&mask, (5, 4), 0), [6, 19]);
        let one = grown(&mask, (5, 4), 1);
        for t in [0, 1, 2, 5, 6, 7, 10, 11, 12, 13, 14, 18, 19] {
            assert!(one.contains(&t), "{t} in {one:?}");
        }
        assert!(!one.contains(&4) && !one.contains(&15));
        assert_eq!(grown(&[0], (5, 4), 2), Vec::<u32>::new());
    }
}
