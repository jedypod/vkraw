//! The ordered development pipeline. Only the demosaic stages see encoded data.
use crate::{
    algorithms,
    backend::{ComputeBackend, CpuBackend, Developed, Output},
    color::{
        camera::{self, WhiteBalance},
        exposure::{ClipExposure, scale_output},
        gamut::Gamut,
        matrix::{IDENTITY, Matrix},
    },
    encoding::Metadata,
    highlight,
    image::{
        BayerPattern, CfaImage, CfaKind, CfaPattern, HalfRgbImage, Interpolation, Linear,
        OrientOptions, Orientation, Plane, Rect, RgbImage, Size,
    },
    raw::{DeferredFrame, RawFrame, RgbFrame},
    source::FrameSource,
    trace::{Route, Trace},
    transfer::{self, DemosaicTransfer},
};
use anyhow::{Context, Result};
use rayon::prelude::*;
use std::{
    borrow::Cow,
    cell::Cell,
    collections::BTreeMap,
    path::PathBuf,
    sync::Arc,
    time::{Duration, Instant},
};

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum CropMode {
    Full,
    #[default]
    ActiveArea,
    Default,
}
impl CropMode {
    pub const ALL: [Self; 3] = [Self::Full, Self::ActiveArea, Self::Default];
    pub fn label(self) -> &'static str {
        match self {
            Self::Full => "Full decoded area",
            Self::ActiveArea => "Active area",
            Self::Default => "Camera default crop",
        }
    }
    pub fn name(self) -> &'static str {
        match self {
            Self::Full => "none",
            Self::ActiveArea => "active",
            Self::Default => "default",
        }
    }
}

/// CFA export stages; each includes the previous ones. Any mode bypasses
/// demosaic, highlight reconstruction and the demosaic transfer. Crop and
/// orientation apply as for demosaiced output.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum CfaMode {
    /// Raw sensor values as decoded, divided by the white level.
    Raw,
    /// Black-subtracted and normalized.
    Normalized,
    /// Normalized, with white balance applied.
    WhiteBalanced,
    /// White-balanced, with gamut conversion applied.
    Gamut,
}
impl CfaMode {
    pub fn from_number(n: u8) -> Option<Self> {
        Some(match n {
            1 => Self::Raw,
            2 => Self::Normalized,
            3 => Self::WhiteBalanced,
            4 => Self::Gamut,
            _ => return None,
        })
    }
    pub const ALL: [Self; 4] = [
        Self::Raw,
        Self::Normalized,
        Self::WhiteBalanced,
        Self::Gamut,
    ];
    pub fn number(self) -> u8 {
        self as u8 + 1
    }
    pub fn label(self) -> &'static str {
        match self {
            Self::Raw => "1 · Raw sensor levels",
            Self::Normalized => "2 · Black-subtracted, normalized",
            Self::WhiteBalanced => "3 · Normalized + white balance",
            Self::Gamut => "4 · White balance + gamut",
        }
    }
    pub fn description(self) -> &'static str {
        match self {
            Self::Raw => {
                "Decoded sensor values divided by the white level; the black level is kept."
            }
            Self::Normalized => "Black-subtracted and normalized so white is 1.",
            Self::WhiteBalanced => "As level 2, with white balance applied at each photosite.",
            Self::Gamut => "As level 3, with each photosite converted to the output gamut.",
        }
    }
    pub fn name(self) -> &'static str {
        match self {
            Self::Raw => "raw",
            Self::Normalized => "normalized",
            Self::WhiteBalanced => "white-balanced",
            Self::Gamut => "gamut",
        }
    }
}

#[derive(Clone)]
pub struct DevelopOptions {
    /// Export the CFA instead of demosaicing.
    pub cfa: Option<CfaMode>,
    /// Trim a CFA export's crop so its output starts with this pattern.
    pub cfa_layout: Option<BayerPattern>,
    /// Divide a CFA export by the lowest estimated sensor clip level, so the
    /// first channel to clip reaches 1. Requires a black-subtracted mode.
    pub cfa_clip_normalize: bool,
    /// Optional sensor-linear defect repair; None leaves samples untouched.
    pub hot_pixels: Option<crate::hot_pixels::Settings>,
    /// Optional lateral CA correction after demosaicing; None skips it.
    pub lateral_ca: Option<crate::lateral_ca::Settings>,
    /// Where lateral CA solves come from: measured per frame, given, or
    /// shared by the frames of a sequence.
    pub lateral_ca_source: crate::lateral_ca::Source,
    /// Optional axial chromatic aberration correction; None leaves channels
    /// as interpolated.
    pub axial_ca: Option<crate::axial_ca::Settings>,
    /// The configured algorithm, wrapped in the post-filter when it is on.
    pub algorithm: crate::backend::Algorithm,
    pub demosaic_transfer: &'static dyn DemosaicTransfer,
    pub white_balance: WhiteBalance,
    /// The clip's exposure, applied in linear light just before the output
    /// gamut conversion. CFA exports stay sensor-referred.
    pub clip_exposure: ClipExposure,
    /// Clips whose exposure is their own, in stops, keyed by the frame's
    /// file path ([`FrameSource::path`]); [`Self::for_frame`] gives their
    /// frames [`ClipExposure::Custom`].
    pub clip_exposure_overrides: Arc<BTreeMap<PathBuf, f64>>,
    /// Highlight method and its settings.
    pub highlight: highlight::Method,
    pub gamut: Option<Gamut>,
    pub crop: CropMode,
    /// How the recorded orientation is applied at decode.
    pub orient: OrientOptions,
    /// What a clip is asked to decode: its mosaic, or its decoder's RGB at
    /// full or reduced resolution. CFA exports always take the mosaic
    /// ([`crate::raw::DecodeRequest::for_options`]).
    pub samples: crate::raw::Samples,
    /// Measure the GPU's own execution time of this frame's GPU steps
    /// ([`crate::trace::GpuDetail::execution`]), which costs timestamp
    /// queries. Off by default; a preview may ask for it, and the
    /// scheduler clears it for batch frames.
    pub gpu_timing: bool,
}
impl DevelopOptions {
    /// These options as a frame with a `kind` CFA runs them. Every registered
    /// algorithm demosaics Bayer; X-Trans frames run DMOD's X-Trans form, or
    /// half size's when `half` is configured, with the configured post-filter
    /// ([`algorithms::xtrans`]). A highlight method that needs a Bayer sensor is
    /// turned off on other frames ([`Self::highlight_unsupported`]).
    pub fn for_cfa(&self, kind: CfaKind) -> Result<Cow<'_, Self>> {
        let mut options = Cow::Borrowed(self);
        if self.cfa.is_some() {
            return Ok(options);
        }
        let demosaics = self.algorithm.descriptor().cfa;
        if demosaics != kind {
            anyhow::ensure!(
                kind == CfaKind::XTrans,
                "{} demosaics {} sensors and cannot develop a {} frame",
                self.algorithm.name(),
                demosaics.name(),
                kind.name()
            );
            options.to_mut().algorithm = algorithms::xtrans(&self.algorithm);
        }
        if self.highlight_unsupported(kind) {
            options.to_mut().highlight = std::sync::Arc::new(highlight::OFF);
        }
        Ok(options)
    }
    /// These options for one frame: a keyed lateral CA source becomes the
    /// frame's own, and a clip with its own exposure gets it.
    pub fn for_frame(&self, input: &FrameSource) -> Cow<'_, Self> {
        let keyed = matches!(self.lateral_ca_source, crate::lateral_ca::Source::Keyed(_));
        let exposure = self.clip_exposure_overrides.get(&input.path);
        if !keyed && exposure.is_none() {
            return Cow::Borrowed(self);
        }
        let mut options = self.clone();
        if keyed {
            options.lateral_ca_source = self.lateral_ca_source.for_frame(input);
        }
        if let Some(&stops) = exposure {
            options.clip_exposure = ClipExposure::Custom(stops);
        }
        Cow::Owned(options)
    }
    /// Lateral CA correction of a `kind` frame on its mosaic, before
    /// demosaicing: Bayer frames, whose red and blue sites form regular
    /// lattices. A raw CFA export skips it like every repair.
    pub fn lateral_ca_on_mosaic(&self, kind: CfaKind) -> Option<crate::lateral_ca::Settings> {
        self.lateral_ca
            .filter(|_| kind == CfaKind::Bayer && self.cfa != Some(CfaMode::Raw))
    }
    /// Whether a backend may warp a Bayer mosaic in its demosaic submit
    /// instead of the host at the start of the highlight stage: only when
    /// nothing reads the warped mosaic before the demosaic, that is no
    /// highlight method with a CFA stage, no axial pass and no CFA export.
    pub fn device_mosaic_lateral_ca(&self) -> bool {
        self.lateral_ca.is_some()
            && self.cfa.is_none()
            && self.axial_ca.is_none()
            && self.highlight.cfa_clip_fraction().is_none()
    }
    /// Lateral CA correction of a `kind` frame after demosaicing: X-Trans
    /// frames, which have no regular red or blue lattice.
    pub fn lateral_ca_demosaiced(&self, kind: CfaKind) -> Option<crate::lateral_ca::Settings> {
        self.lateral_ca
            .filter(|_| kind == CfaKind::XTrans && self.cfa.is_none())
    }
    /// Lateral CA correction of a source that arrives as RGB, stored so or
    /// demosaiced by its decoder. A CFA export writes the samples as
    /// recorded, like every repair.
    pub fn lateral_ca_rgb_source(&self) -> Option<crate::lateral_ca::Settings> {
        self.lateral_ca.filter(|_| self.cfa.is_none())
    }
    /// The lowpass/sharpen post-filter of a source that arrives as RGB, in
    /// the configured interpolation transfer, when it is on. It follows the
    /// highlight reconstruction and precedes the CA corrections, as a
    /// mosaic's follows its demosaic. A CFA export writes the samples as
    /// recorded.
    pub fn rgb_post_filter(&self) -> Option<crate::postfilter::RgbPostFilter> {
        let filter = self
            .algorithm
            .post_filter()
            .filter(|_| self.cfa.is_none())?;
        Some(crate::postfilter::RgbPostFilter {
            filter,
            transfer: self.demosaic_transfer,
        })
    }
    /// Why a `kind` frame develops with another demosaic algorithm than the
    /// configured one: X-Trans frames run [`algorithms::xtrans`], an X-Trans
    /// form of DMOD or half size. Previews report it; exports do not.
    pub fn algorithm_fallback(&self, kind: CfaKind) -> Option<String> {
        if self.cfa.is_some() || kind == self.algorithm.descriptor().cfa {
            return None;
        }
        let used = algorithms::xtrans(&self.algorithm);
        (used.name() != self.algorithm.name()).then(|| {
            format!(
                "{} sensor: {} has no {} form; developed with {}",
                kind.name(),
                self.algorithm.label(),
                kind.name(),
                used.label()
            )
        })
    }
    /// Whether the configured highlight method cannot run on a `kind` frame,
    /// which then develops with highlight reconstruction off.
    pub fn highlight_unsupported(&self, kind: CfaKind) -> bool {
        self.cfa.is_none()
            && !self.highlight.supports(kind)
            && self.highlight.name() != highlight::HighlightReconstruction::name(&highlight::OFF)
    }
    /// The interpolation transfer frames are demosaiced through: the selected
    /// one, or linear for algorithms that must see scene-linear samples.
    pub fn transfer(&self) -> &'static dyn DemosaicTransfer {
        if self.algorithm.descriptor().linear {
            &transfer::LINEAR
        } else {
            self.demosaic_transfer
        }
    }
}
impl Default for DevelopOptions {
    fn default() -> Self {
        Self {
            cfa: None,
            cfa_layout: None,
            cfa_clip_normalize: false,
            hot_pixels: None,
            lateral_ca: None,
            lateral_ca_source: Default::default(),
            axial_ca: None,
            algorithm: algorithms::default_bayer(),
            demosaic_transfer: &transfer::LOG,
            white_balance: WhiteBalance::AsShot,
            clip_exposure: ClipExposure::Off,
            clip_exposure_overrides: Default::default(),
            highlight: std::sync::Arc::new(highlight::RHI),
            gamut: None,
            crop: CropMode::ActiveArea,
            orient: OrientOptions::default(),
            samples: crate::raw::Samples::Mosaic,
            gpu_timing: false,
        }
    }
}
pub enum DevelopedPixels {
    Rgb(RgbImage<Linear>),
    /// Output RGB already rounded to EXR half precision on the device.
    RgbHalf(HalfRgbImage),
    /// Output RGB kept on the GPU for the window ([`Output::Gpu`]).
    Gpu(crate::backend::GpuImage),
    /// A movie frame's Y'CbCr codes, its crop applied ([`Output::Video`]).
    Video(crate::prores::encode::VideoPlanes),
    /// Mosaic samples in output orientation; `pattern` maps plane
    /// coordinates to colors.
    Cfa {
        plane: Plane,
        pattern: CfaPattern,
        /// Camera-to-output matrix; each site contributes its column.
        matrix: Matrix,
    },
}
pub struct DevelopedFrame {
    /// Already in output orientation; `crop` is in the same coordinates.
    pub pixels: DevelopedPixels,
    pub crop: Rect,
    /// The orientation applied at decode, for display.
    pub applied_orientation: Orientation,
    /// The source's recorded pixel aspect ratio, in the sensor's
    /// orientation ([`crate::raw::CameraMetadata::pixel_aspect`]); the
    /// output resolves it ([`crate::image::PixelAspect::resolve`]).
    pub pixel_aspect: Option<f64>,
    pub metadata: Metadata,
    pub output_gamut: Option<Gamut>,
    pub demosaic_time: Duration,
    pub color_time: Duration,
    /// Clipping analysis and Bayer stage wall time, separate from color.
    /// Fused RGB reconstruction remains included in color time.
    pub highlight_time: Option<Duration>,
    /// Stages this frame could not run as requested.
    pub warnings: Vec<String>,
    /// The steps the frame ran ([`crate::trace`]).
    pub trace: Trace,
}
pub fn develop(
    frame: RawFrame,
    options: &DevelopOptions,
    backend: &dyn ComputeBackend,
) -> Result<DevelopedFrame> {
    develop_for_output(frame, options, backend, Output::Float)
}
/// [`develop`] for a known output. Half output lets a backend fuse
/// white balance, gamut and binary16 rounding into its readback, returning
/// [`DevelopedPixels::RgbHalf`]; otherwise the result is identical to
/// [`develop`]'s f32 RGB.
pub fn develop_for_output(
    mut frame: RawFrame,
    options: &DevelopOptions,
    backend: &dyn ComputeBackend,
    output: Output,
) -> Result<DevelopedFrame> {
    prepare_sensor(&mut frame, options, None)?;
    let highlights = prepare_highlights(&mut frame, options)?;
    develop_prepared(frame, options, backend, output, highlights)
}

/// The lateral CA solve of `frame` exactly as a develop under `options`
/// measures it: the sensor stage, which repairs hot pixels and then measures
/// the raw Bayer mosaic. A shared source in `options` receives the solve
/// too. None without a mosaic correction, such as for X-Trans or with the
/// correction off.
pub fn solve_lateral_ca(
    mut frame: RawFrame,
    options: &DevelopOptions,
) -> Result<Option<crate::lateral_ca::Solve>> {
    prepare_sensor(&mut frame, options, None)?;
    Ok(frame.lateral_ca)
}

/// The scheduler invokes this once, under the decode reservation, before
/// clipping analysis and scratch measurement: hot pixel repair, then the
/// lateral CA measurement of the repaired Bayer mosaic, whose solve the
/// frame carries to the start of the highlight stage ([`correct_cfa`]).
/// Measured here, the solve depends on the raw sites alone: not on the
/// highlight method, which later fills clipped sites with values it invents,
/// nor on the backend. Raw CFA exports bypass both. It always runs on the
/// CPU: clipping analysis needs the host plane next, and a device upload
/// and readback cost more than the filter.
pub(crate) fn prepare_sensor(
    frame: &mut RawFrame,
    options: &DevelopOptions,
    cpu_pool: Option<&rayon::ThreadPool>,
) -> Result<()> {
    let options = options.for_cfa(frame.mosaic.pattern.kind())?;
    if let Some(settings) = options.hot_pixels {
        settings.validate()?;
        if options.cfa != Some(CfaMode::Raw) {
            // A cropped output discards the masked border; its samples must
            // not bound the repair of the active sites beside it.
            let area = match options.crop {
                CropMode::Full => Rect::full(frame.mosaic.size()),
                CropMode::ActiveArea | CropMode::Default => frame.active_area,
            };
            let start = Instant::now();
            let filter = || crate::hot_pixels::filter(&frame.mosaic, area, settings);
            frame.mosaic.plane = match cpu_pool {
                Some(pool) => pool.install(filter),
                None => filter(),
            }?;
            // A GPU copy of the decoded mosaic no longer holds the plane.
            if let Some(resident) = &mut frame.gpu_resident {
                resident.bump();
            }
            frame.trace.cpu("hot pixels", start.elapsed());
        }
    }
    if let Some(settings) = options.lateral_ca_on_mosaic(frame.mosaic.pattern.kind()) {
        // The whole active area, so the model is centred on the sensor and
        // a crop takes a subset of one correction.
        let start = Instant::now();
        let measure = || {
            crate::lateral_ca::mosaic::resolve(
                &frame.mosaic,
                frame.active_area,
                frame.clipping,
                settings,
                &options.lateral_ca_source,
            )
        };
        frame.lateral_ca = match cpu_pool {
            Some(pool) => pool.install(measure),
            None => measure(),
        }?;
        frame.trace.cpu("lateral CA measure", start.elapsed());
    }
    Ok(())
}

/// The CA corrections of a Bayer mosaic, at the start of the highlight stage
/// after the clip estimate ([`prepare_highlights`]) and before the
/// reconstruction, which then reads aligned, defringed donors beside each
/// clip: the lateral warp with the solve the sensor stage measured
/// ([`prepare_sensor`]), then the axial pass on the warped mosaic. Both keep
/// the photosites the highlight method reads as clipped (at its fraction of
/// the estimated levels) clipped, and rewrite none of them. Raw CFA exports
/// bypass both.
///
/// When no highlight method reads the mosaic and `backend` can warp it in
/// its demosaic submit, the warp is left to it in `highlights` instead: the
/// host's resampling and its plane copy are most of the stage's cost.
///
/// [`solve_highlights`] and [`reconstruct_highlights`] both call it; it runs
/// once per frame, whichever comes first.
fn correct_cfa(
    frame: &mut RawFrame,
    options: &DevelopOptions,
    backend: &dyn ComputeBackend,
    highlights: &mut PreparedHighlights,
) -> Result<()> {
    if std::mem::replace(&mut highlights.corrected, true) {
        return Ok(());
    }
    let kind = frame.mosaic.pattern.kind();
    let options = &*options.for_cfa(kind)?;
    if options.cfa == Some(CfaMode::Raw) {
        return Ok(());
    }
    let start = Instant::now();
    let clip = options
        .highlight
        .cfa_clip_fraction()
        .filter(|_| options.cfa.is_none())
        .map(|fraction| highlights.clipping.map(|level| level * fraction));
    if let (Some(_), Some(solve)) = (options.lateral_ca_on_mosaic(kind), frame.lateral_ca.clone()) {
        let area = frame.active_area;
        let on_device = options.device_mosaic_lateral_ca()
            && backend
                .mosaic_lateral_ca_bytes(
                    frame.mosaic.size(),
                    options.algorithm.as_ref(),
                    options.transfer(),
                )
                .is_some();
        if on_device {
            highlights.mosaic_lateral_ca = Some(crate::lateral_ca::mosaic::MosaicCorrection {
                area,
                solve,
                mirrored: options.crop != CropMode::Full,
            });
        } else {
            let start = Instant::now();
            frame.mosaic.plane =
                crate::lateral_ca::mosaic::warp(&frame.mosaic, area, &solve, clip)?;
            if let Some(resident) = &mut frame.gpu_resident {
                resident.bump();
            }
            frame.trace.cpu("lateral CA warp", start.elapsed());
        }
    }
    // The demosaic then builds red and blue detail from green on corrected
    // samples. Clipped photosites are those at the estimated clip levels.
    if let (Some(settings), CfaKind::Bayer) = (options.axial_ca, kind) {
        // The backend's GPU takes the pass when it can, and may keep the
        // corrected mosaic; the host does not otherwise.
        let start = Instant::now();
        let mut route = Route::timed(options.gpu_timing);
        (frame.mosaic.plane, frame.gpu_resident) = match backend.try_axial_ca_mosaic(
            &frame.mosaic,
            highlights.clipping,
            &settings,
            &mut route,
        )? {
            Some(corrected) => corrected,
            None => (
                crate::axial_ca::correct_mosaic(&frame.mosaic, highlights.clipping, &settings)?,
                None,
            ),
        };
        frame.trace.push("axial CA", route, start.elapsed());
    }
    highlights.time += start.elapsed();
    Ok(())
}

/// The correction's stage, mode and settings, and the solve it applied.
fn lateral_ca_metadata(
    metadata: &mut Metadata,
    options: &DevelopOptions,
    kind: CfaKind,
    solve: Option<&crate::lateral_ca::Solve>,
) {
    let value = match (
        options.lateral_ca_on_mosaic(kind),
        options.lateral_ca_demosaiced(kind),
    ) {
        (Some(s), _) => format!("mosaic; {}", s.describe()),
        (_, Some(s)) => format!("demosaiced; {}", s.describe()),
        _ => "off".into(),
    };
    metadata.insert("lateral-ca".into(), value);
    if let Some(solve) = solve {
        metadata.insert("lateral-ca-model".into(), solve.to_string());
    }
}

fn hot_pixel_metadata(metadata: &mut Metadata, options: &DevelopOptions, kind: CfaKind) {
    let value = match options.hot_pixels {
        Some(s) if options.cfa != Some(CfaMode::Raw) => {
            let form = match kind {
                CfaKind::Bayer if s.color_difference => "guided-quincunx",
                CfaKind::Bayer => "quincunx",
                CfaKind::XTrans if s.color_difference => "guided-xtrans",
                CfaKind::XTrans => "xtrans",
            };
            format!("{form}; threshold={}", s.threshold)
        }
        _ => "off".into(),
    };
    metadata.insert("hot-pixels".into(), value);
}

/// The axial CA correction's stage and settings, or off.
fn axial_ca_metadata(metadata: &mut Metadata, options: &DevelopOptions, stage: &str) {
    let value = match options.axial_ca {
        Some(s) if options.cfa != Some(CfaMode::Raw) => format!("{stage}; {}", s.describe()),
        _ => "off".into(),
    };
    metadata.insert("axial-ca".into(), value);
}

/// Prepare once, before scheduler scratch measurement, and reuse for processing.
#[derive(Clone)]
pub(crate) struct PreparedHighlights {
    pub clipping: [f32; 3],
    analysis: Option<highlight::clipping::Estimate>,
    /// Whether [`correct_cfa`] has run on the frame.
    corrected: bool,
    /// The mosaic's lateral CA correction when [`correct_cfa`] left it to
    /// the backend.
    mosaic_lateral_ca: Option<crate::lateral_ca::mosaic::MosaicCorrection>,
    /// Clipping analysis and the CA corrections.
    time: Duration,
}
impl PreparedHighlights {
    pub(crate) fn time(&self) -> Duration {
        self.time
    }
}

pub(crate) fn prepare_highlights(
    frame: &mut RawFrame,
    options: &DevelopOptions,
) -> Result<PreparedHighlights> {
    let options = options.for_cfa(frame.mosaic.pattern.kind())?;
    let start = Instant::now();
    let analysis = if match options.cfa {
        Some(_) => options.cfa_clip_normalize,
        // The plateau estimator reads Bayer phases; X-Trans highlight methods
        // use the normalization references.
        None => options.highlight.uses_clipping() && frame.mosaic.pattern.kind() == CfaKind::Bayer,
    } {
        Some(highlight::clipping::estimate(
            &frame.mosaic,
            frame.active_area,
            frame.clipping,
        )?)
    } else {
        None
    };
    let time = if analysis.is_some() {
        let time = start.elapsed();
        frame.trace.cpu("clip estimate", time);
        time
    } else {
        Duration::ZERO
    };
    Ok(PreparedHighlights {
        clipping: analysis.map_or(frame.clipping, |a| a.levels),
        time,
        analysis,
        corrected: false,
        mosaic_lateral_ca: None,
    })
}

pub(crate) fn develop_prepared(
    mut frame: RawFrame,
    options: &DevelopOptions,
    backend: &dyn ComputeBackend,
    output: Output,
    highlights: PreparedHighlights,
) -> Result<DevelopedFrame> {
    let reconstructed = reconstruct_highlights(&mut frame, options, backend, highlights)?;
    develop_reconstructed(frame, options, backend, output, reconstructed, None)
}

/// What highlight reconstruction leaves besides the mosaic it repaired in
/// place: the measurements and metadata the develop epilogue reports.
#[derive(Clone)]
pub(crate) struct Reconstructed {
    highlights: PreparedHighlights,
    cfa_metadata: Option<Vec<(String, String)>>,
    /// Clipping analysis, the CA corrections and the CFA stage.
    time: Duration,
}
/// A frame's highlight stage after the solve, before its colour stage and the
/// mirroring ([`solve_highlights`]).
#[derive(Clone)]
pub(crate) struct Solved {
    highlights: PreparedHighlights,
    repair: highlight::Repair,
    /// Clipping analysis and the solve.
    time: Duration,
}
impl Solved {
    pub(crate) fn clipping(&self) -> [f32; 3] {
        self.highlights.clipping
    }
    pub(crate) fn bytes(&self) -> usize {
        self.repair.bytes()
    }
    /// The same result for a frame that did not run the solve again.
    pub(crate) fn reused(mut self) -> Self {
        self.highlights.time = Duration::ZERO;
        self.time = Duration::ZERO;
        self
    }
}
impl Reconstructed {
    pub(crate) fn clipping(&self) -> [f32; 3] {
        self.highlights.clipping
    }
    /// The same result for a frame that did not run the stage again.
    pub(crate) fn reused(mut self) -> Self {
        self.highlights.time = Duration::ZERO;
        self.time = Duration::ZERO;
        self
    }
}

/// The CFA highlight stage of [`develop_prepared`]: the CA corrections
/// ([`correct_cfa`]), reconstruction on the linear mosaic and, for cropped
/// output, mirroring outside the active area. CFA exports bypass the last
/// two.
pub(crate) fn reconstruct_highlights(
    frame: &mut RawFrame,
    options: &DevelopOptions,
    backend: &dyn ComputeBackend,
    mut highlights: PreparedHighlights,
) -> Result<Reconstructed> {
    correct_cfa(frame, options, backend, &mut highlights)?;
    let options = &*options.for_cfa(frame.mosaic.pattern.kind())?;
    if options.cfa.is_some() {
        return Ok(Reconstructed {
            highlights,
            cfa_metadata: None,
            time: Duration::ZERO,
        });
    }
    output_crop(
        options.crop,
        frame.mosaic.size(),
        frame.active_area,
        frame.crop,
    )?;
    let color = camera::compile_with_camera(
        &frame.metadata,
        &options.white_balance,
        options.gamut.as_ref(),
    )?;
    let start = Instant::now();
    let cfa_metadata = apply_cfa(frame, options, highlights.clipping, color.gains, backend)?;
    let time = start.elapsed() + highlights.time;
    if options.crop != CropMode::Full {
        mirror_outside(frame);
    }
    Ok(Reconstructed {
        highlights,
        cfa_metadata,
        time,
    })
}

/// The highlight method's CFA stage on `frame`'s mosaic. With a GPU copy of
/// the mosaic, a method that can resume runs as its solve and finish, which
/// equal its CFA stage and name the sites they rewrite for the copy's
/// patch; any other CFA stage makes the copy stale.
fn apply_cfa(
    frame: &mut RawFrame,
    options: &DevelopOptions,
    clipping: [f32; 3],
    gains: [f32; 3],
    backend: &dyn ComputeBackend,
) -> Result<Option<Vec<(String, String)>>> {
    let (image, area, trace) = (&mut frame.mosaic, frame.active_area, &mut frame.trace);
    let start = Instant::now();
    let solves = highlight::Solver::timed(backend, options.gpu_timing);
    let apply = |image: &mut CfaImage<Linear>, trace: &mut Trace, start: Instant| {
        let metadata = options
            .highlight
            .apply_cfa(image, area, clipping, gains, &solves)?;
        // None: the method has no CFA stage and wrote nothing.
        if metadata.is_some() {
            trace.push("highlights", solves.route(), start.elapsed());
        }
        Ok::<_, anyhow::Error>(metadata)
    };
    let Some(resident) = &mut frame.gpu_resident else {
        return apply(image, trace, start);
    };
    if let Some(repair) = options
        .highlight
        .solve_cfa(image, area, clipping, &solves)?
    {
        trace.push("highlight solve", solves.route(), start.elapsed());
        resident.record(repair.sites().iter().map(|&(site, _)| site));
        let start = Instant::now();
        let metadata = options
            .highlight
            .finish_cfa(image, area, clipping, gains, &repair)?;
        trace.cpu("highlight finish", start.elapsed());
        return Ok(metadata);
    }
    let metadata = apply(image, trace, start)?;
    if metadata.is_some() {
        resident.bump();
    }
    Ok(metadata)
}

/// Mirror the mosaic outside the active area: the masked border is
/// discarded, so keep it out of the interpolation. The GPU copy patches the
/// rewritten sites.
fn mirror_outside(frame: &mut RawFrame) {
    let resident = &mut frame.gpu_resident;
    frame.mosaic.mirror_outside(frame.active_area, |site| {
        if let Some(resident) = resident {
            resident.record([site]);
        }
    });
}

/// The first part of [`reconstruct_highlights`] on a preview, when the method
/// can resume after it. [`finish_highlights`] completes the stage.
pub(crate) fn solve_highlights(
    frame: &mut RawFrame,
    options: &DevelopOptions,
    backend: &dyn ComputeBackend,
    highlights: &mut PreparedHighlights,
) -> Result<Option<Solved>> {
    correct_cfa(frame, options, backend, highlights)?;
    let options = &*options.for_cfa(frame.mosaic.pattern.kind())?;
    if options.cfa.is_some() {
        return Ok(None);
    }
    output_crop(
        options.crop,
        frame.mosaic.size(),
        frame.active_area,
        frame.crop,
    )?;
    let start = Instant::now();
    let solves = highlight::Solver::timed(backend, options.gpu_timing);
    let repair = options.highlight.solve_cfa(
        &mut frame.mosaic,
        frame.active_area,
        highlights.clipping,
        &solves,
    )?;
    if repair.is_some() {
        frame
            .trace
            .push("highlight solve", solves.route(), start.elapsed());
    }
    if let (Some(repair), Some(resident)) = (&repair, &mut frame.gpu_resident) {
        // The solve and its finish write only the repaired sites.
        resident.record(repair.sites().iter().map(|&(site, _)| site));
    }
    Ok(repair.map(|repair| Solved {
        highlights: highlights.clone(),
        repair,
        time: start.elapsed() + highlights.time,
    }))
}

/// The rest of [`reconstruct_highlights`] after [`solve_highlights`].
pub(crate) fn finish_highlights(
    frame: &mut RawFrame,
    options: &DevelopOptions,
    solved: Solved,
) -> Result<Reconstructed> {
    let options = &*options.for_cfa(frame.mosaic.pattern.kind())?;
    let color = camera::compile_with_camera(
        &frame.metadata,
        &options.white_balance,
        options.gamut.as_ref(),
    )?;
    let start = Instant::now();
    let cfa_metadata = options.highlight.finish_cfa(
        &mut frame.mosaic,
        frame.active_area,
        solved.highlights.clipping,
        color.gains,
        &solved.repair,
    )?;
    let finish = start.elapsed();
    frame.trace.cpu("highlight finish", finish);
    let time = finish + solved.time;
    if options.crop != CropMode::Full {
        mirror_outside(frame);
    }
    Ok(Reconstructed {
        highlights: solved.highlights,
        cfa_metadata,
        time,
    })
}

/// A preview's use of the host route of [`develop_reconstructed`], which
/// demosaics and filters apart: the interpolation to resume from, or where to
/// keep the one it computes.
pub(crate) enum HostDemosaic<'a> {
    Resume(RgbImage<Interpolation>),
    /// Keep the interpolation, with the frame's trace up to it.
    Keep(&'a dyn Fn(&RgbImage<Interpolation>, &Trace)),
}

/// Demosaic and colour, or the CFA export, of a frame whose highlight stage
/// has run ([`reconstruct_highlights`]). Exports pass no `host`.
pub(crate) fn develop_reconstructed(
    mut frame: RawFrame,
    options: &DevelopOptions,
    backend: &dyn ComputeBackend,
    output: Output,
    reconstructed: Reconstructed,
    host: Option<HostDemosaic<'_>>,
) -> Result<DevelopedFrame> {
    let kind = frame.mosaic.pattern.kind();
    let configured = options;
    let options = &*configured.for_cfa(kind)?;
    let crop = output_crop(
        options.crop,
        frame.mosaic.size(),
        frame.active_area,
        frame.crop,
    )?;
    let Reconstructed {
        highlights,
        cfa_metadata: cfa_highlights,
        time: bayer_highlight_time,
    } = reconstructed;
    let mosaic_lateral_ca = highlights.mosaic_lateral_ca.clone();
    if let Some(mode) = options.cfa {
        return develop_cfa(frame, options, mode, crop, highlights);
    }
    backend.checkpoint()?;
    // A movie frame converted on the device is cropped there.
    let output = output.cropped(downsampled(crop, options.algorithm.descriptor().downsample));
    // Metadata keeps reporting rectangles in sensor coordinates.
    let (applied, size) = (frame.applied_orientation, frame.mosaic.size());
    let sensor = move |r: Rect| applied.inverse().rect(r, size);
    let color = camera::compile_with_camera(
        &frame.metadata,
        &options.white_balance,
        options.gamut.as_ref(),
    )?;
    let gains = color.gains;
    let exposure = options.clip_exposure.stops(frame.metadata.exposure_ev);
    let matrix = scale_output(color.camera_to_output, exposure);
    let bayer_highlights = cfa_highlights.is_some();
    let mut trace = std::mem::take(&mut frame.trace);
    let start = Instant::now();
    let pixel_color = crate::color::processing::PixelColor::new(gains, matrix);
    let downsample = options.algorithm.descriptor().downsample;
    // A slot the correction fills with the solve it measures, or finds
    // filled, for the metadata; a sequence's frames share theirs.
    let slot = lateral_ca_slot(&options.lateral_ca_source);
    let mosaic_solve = frame.lateral_ca.clone();
    let correction = options
        .lateral_ca_demosaiced(kind)
        .map(|settings| rgb_correction(settings, crop, frame.active_area, downsample, &slot));
    let lateral_ca = |rgb: RgbImage<Interpolation>| match &correction {
        Some(c) => crate::lateral_ca::correct(rgb, options.transfer(), c),
        None => Ok(rgb),
    };
    // X-Trans frames get the axial CA correction after the demosaic, after
    // the lateral correction when that is on too. It runs on the host.
    let axial = options.axial_ca.filter(|_| kind == CfaKind::XTrans);
    let clipping = frame.clipping;
    // The host corrections' times, for their own steps.
    let (lateral_time, axial_time) = (Cell::new(None), Cell::new(None));
    let corrected = |rgb: RgbImage<Interpolation>| -> Result<RgbImage<Interpolation>> {
        let start = Instant::now();
        let rgb = lateral_ca(rgb)?;
        if correction.is_some() {
            lateral_time.set(Some(start.elapsed()));
        }
        match axial {
            Some(settings) => {
                let start = Instant::now();
                let rgb =
                    crate::axial_ca::correct(rgb, options.transfer(), Some(clipping), &settings)?;
                axial_time.set(Some(start.elapsed()));
                Ok(rgb)
            }
            None => Ok(rgb),
        }
    };
    // The host route's steps after `demosaic`, which took `time` with them.
    let host_steps = |trace: &mut Trace, demosaic: Option<Route>, time: Duration| {
        let lateral = lateral_time.get();
        let axial = axial_time.get();
        let own = time
            .saturating_sub(lateral.unwrap_or_default())
            .saturating_sub(axial.unwrap_or_default());
        match demosaic {
            Some(route) => trace.push("demosaic", route, own),
            // A resumed interpolation runs only its post-filter here.
            None if options.algorithm.post_filter().is_some() => trace.cpu("post-filter", own),
            None => {}
        }
        if let Some(time) = lateral {
            trace.cpu("lateral CA", time);
        }
        if let Some(time) = axial {
            trace.cpu("axial CA", time);
        }
    };
    // The post-filter, with the CA corrections between its lowpass and its
    // sharpen term when one is on: the lowpass settles the Bayer grid before
    // the analysis, and sharpening follows the resampling.
    let filtered = |rgb: RgbImage<Interpolation>| -> Result<RgbImage<Interpolation>> {
        match (
            options.algorithm.post_filter(),
            correction.is_some() || axial.is_some(),
        ) {
            (Some(filter), true) => {
                let (lowpass, sharpen) = filter.split();
                let rgb = corrected(lowpass.apply_rgb(rgb))?;
                Ok(match sharpen {
                    Some(taps) => crate::postfilter::PostFilter::apply_taps_rgb(&taps, rgb),
                    None => rgb,
                })
            }
            (Some(filter), false) => Ok(filter.apply_rgb(rgb)),
            (None, _) => corrected(rgb),
        }
    };
    // Colour is a fixed epilogue of develop: the backend applies white
    // balance and gamut (and binary16 rounding for half output) in its
    // readback, or per tile.
    // Where the fused route ran, or why it did not; a lateral warp of the
    // mosaic it declined runs on the host for `warp_time`.
    let mut fused = Route::timed(options.gpu_timing);
    let mut warp_time = Duration::ZERO;
    let (pixels, demosaic_time, color_time) = if let Some(HostDemosaic::Resume(rgb)) = host {
        let encoded_rgb = filtered(rgb)?;
        let demosaic_time = start.elapsed();
        host_steps(&mut trace, None, demosaic_time);
        backend.checkpoint()?;
        let start = Instant::now();
        let rgb = pixel_color.apply_encoded(encoded_rgb, options.transfer())?;
        let color_time = start.elapsed();
        trace.cpu("colour", color_time);
        (DevelopedPixels::Rgb(rgb), demosaic_time, color_time)
    } else if let Some(developed) = match (&correction, &mosaic_lateral_ca) {
        // The X-Trans axial pass runs on the host, between the demosaic and
        // the sharpen term, so the frame keeps off the device's fused route.
        _ if axial.is_some() => None,
        (Some(correction), _) => {
            let developed = backend.try_develop_lateral_ca(
                options.algorithm.as_ref(),
                &frame.mosaic,
                options.transfer(),
                &pixel_color,
                output.clone(),
                correction.clone(),
                &mut fused,
            )?;
            if developed.is_some() {
                trace.push("lateral CA", in_the_demosaic(&fused), Duration::ZERO);
            }
            developed
        }
        (None, Some(mosaic)) => match backend.try_develop_mosaic_lateral_ca(
            options.algorithm.as_ref(),
            &frame.mosaic,
            options.transfer(),
            &pixel_color,
            output.clone(),
            mosaic,
            &mut fused,
        )? {
            Some(developed) => {
                trace.push("lateral CA warp", in_the_demosaic(&fused), Duration::ZERO);
                Some(developed)
            }
            // Declined after all (out of device memory, or the device was
            // lost): correct here, then take the ordinary routes.
            None => {
                let start = Instant::now();
                mosaic.apply(&mut frame.mosaic)?;
                if let Some(resident) = &mut frame.gpu_resident {
                    resident.bump();
                }
                warp_time = start.elapsed();
                let fresh = fused.part();
                let declined = std::mem::replace(&mut fused, fresh);
                trace.push("lateral CA warp", declined, warp_time);
                backend.try_develop_resident(
                    options.algorithm.as_ref(),
                    &frame.mosaic,
                    options.transfer(),
                    &pixel_color,
                    output.clone(),
                    None,
                    &mut fused,
                )?
            }
        },
        (None, None) => backend.try_develop_resident(
            options.algorithm.as_ref(),
            &frame.mosaic,
            options.transfer(),
            &pixel_color,
            output,
            frame.gpu_resident.as_ref(),
            &mut fused,
        )?,
    } {
        drop(frame.mosaic);
        // Colour is part of the readback or each tile; it has no separate time.
        let demosaic_time = start.elapsed();
        let video = matches!(developed, Developed::Video(_)).then(|| in_the_demosaic(&fused));
        trace.push(
            "demosaic + colour",
            fused,
            demosaic_time.saturating_sub(warp_time),
        );
        if let Some(route) = video {
            trace.push(VIDEO_STEP, route, Duration::ZERO);
        }
        (
            match developed {
                Developed::Rgb(rgb) => DevelopedPixels::Rgb(rgb),
                Developed::Half(half) => DevelopedPixels::RgbHalf(half),
                Developed::Gpu(image) => DevelopedPixels::Gpu(image),
                Developed::Video(planes) => DevelopedPixels::Video(planes),
            },
            demosaic_time,
            Duration::ZERO,
        )
    } else {
        // A sparse host mosaic holds only the tiles its highlight method
        // read: it must never be demosaiced here.
        if frame
            .gpu_resident
            .as_ref()
            .is_some_and(crate::backend::Resident::is_sparse)
        {
            return Err(crate::backend::SparseDeclined.into());
        }
        let encoded = transfer::encode_bayer(frame.mosaic, options.transfer());
        let mut route = Route::timed(options.gpu_timing);
        let encoded_rgb = match host {
            Some(HostDemosaic::Keep(keep)) if backend.name() == "cpu" => {
                let unfiltered = options.algorithm.unfiltered().unwrap_or(&options.algorithm);
                let rgb = backend.demosaic_routed(unfiltered.as_ref(), &encoded, &mut route)?;
                let mut kept = trace.clone();
                kept.push(
                    "demosaic",
                    route.clone().after(fused.clone()),
                    start.elapsed().saturating_sub(warp_time),
                );
                keep(&rgb, &kept);
                filtered(rgb)?
            }
            _ if correction.is_some() || axial.is_some() => {
                let unfiltered = options.algorithm.unfiltered().unwrap_or(&options.algorithm);
                filtered(backend.demosaic_routed(unfiltered.as_ref(), &encoded, &mut route)?)?
            }
            _ => backend.demosaic_routed(options.algorithm.as_ref(), &encoded, &mut route)?,
        };
        drop(encoded);
        let demosaic_time = start.elapsed();
        host_steps(
            &mut trace,
            Some(route.after(fused)),
            demosaic_time.saturating_sub(warp_time),
        );
        backend.checkpoint()?;
        // On the host, colour starts from the transfer-encoded RGB: the
        // inverse transfer joins the colour traversal.
        let start = Instant::now();
        let rgb = pixel_color.apply_encoded(encoded_rgb, options.transfer())?;
        let color_time = start.elapsed();
        trace.cpu("colour", color_time);
        (DevelopedPixels::Rgb(rgb), demosaic_time, color_time)
    };
    let mut metadata = frame.metadata.exif;
    let mut warnings = frame.metadata.warnings;
    let highlight_name = if configured.highlight_unsupported(kind) {
        let reason = format!(
            "{} does not support {} sensors",
            configured.highlight.name(),
            kind.name()
        );
        warnings.push(format!(
            "highlight reconstruction is off for {} frames: {reason}",
            kind.name()
        ));
        format!("{} ({reason})", options.highlight.name())
    } else {
        options.highlight.name().into()
    };
    clip_exposure_metadata(&mut metadata, options, exposure);
    hot_pixel_metadata(&mut metadata, options, kind);
    lateral_ca_metadata(
        &mut metadata,
        options,
        kind,
        slot.get().or(mosaic_solve.as_ref()),
    );
    axial_ca_metadata(
        &mut metadata,
        options,
        match kind {
            CfaKind::Bayer => "mosaic",
            CfaKind::XTrans => "demosaiced",
        },
    );
    metadata.extend(options.highlight.metadata());
    metadata.extend(cfa_highlights.into_iter().flatten());
    if let Some(analysis) = highlights.analysis {
        metadata.extend(analysis.metadata());
    }
    Common {
        make: frame.metadata.make,
        model: frame.metadata.model,
        // An algorithm without a device implementation always ran on the
        // CPU, even when the GPU stays enabled for other frames.
        backend: if options.algorithm.descriptor().device.is_some() {
            backend.name()
        } else {
            "cpu"
        },
        white_balance: format!("{:?}", options.white_balance),
        gains,
        highlight: highlight_name,
        gamut_name: options
            .gamut
            .as_ref()
            .map_or("native", |g| g.name.as_str())
            .into(),
        matrix,
        channels: if options.gamut.as_ref().is_some_and(|g| g.xyz) {
            "R=X G=Y B=Z"
        } else {
            "RGB"
        }
        .into(),
        source_orientation: frame.source_orientation,
        applied_orientation: frame.applied_orientation,
        source_crop: sensor(frame.crop),
        active_area: sensor(frame.active_area),
        crop_mode: options.crop,
        crop: sensor(crop),
    }
    .insert(&mut metadata);
    for (key, value) in [
        ("algorithm", options.algorithm.name().into()),
        (
            "algorithm-settings",
            options
                .algorithm
                .settings()
                .iter()
                .zip(options.algorithm.setting_values())
                .map(|(s, v)| format!("{}={v}", s.id))
                .collect::<Vec<_>>()
                .join(" "),
        ),
        (
            "post-filter",
            options
                .algorithm
                .post_filter()
                .map_or_else(|| "off".into(), |f| f.describe()),
        ),
        ("demosaic-transfer", options.transfer().name().into()),
        (
            "demosaic-transfer-revision",
            options.transfer().revision().to_string(),
        ),
        ("demosaic-transfer-precision", "float32".into()),
        ("sensor-clipping", format!("{:?}", frame.clipping)),
        (
            "highlight-stage",
            if !bayer_highlights {
                "white-balanced-rgb"
            } else if kind == CfaKind::XTrans {
                "linear-xtrans"
            } else {
                "linear-bayer"
            }
            .into(),
        ),
    ] {
        metadata.insert(key.into(), value);
    }
    if let Some(gamut) = &color.camera_gamut {
        camera_metadata(&mut metadata, gamut);
    }
    output_gamut_metadata(
        &mut metadata,
        options.gamut.as_ref().or(color.camera_gamut.as_ref()),
    );
    let scale = options.algorithm.descriptor().downsample;
    if scale > 1 {
        metadata.insert("output-scale".into(), format!("1/{scale}"));
    }
    Ok(DevelopedFrame {
        pixels,
        crop: downsampled(crop, scale),
        applied_orientation: frame.applied_orientation,
        pixel_aspect: frame.metadata.pixel_aspect,
        metadata,
        output_gamut: options.gamut.clone().or(color.camera_gamut),
        demosaic_time,
        color_time,
        highlight_time: (bayer_highlights || highlights.analysis.is_some())
            .then_some(bayer_highlight_time),
        warnings,
        trace,
    })
}
/// A correction the GPU applied inside its demosaic submit: its time is the
/// demosaic's.
/// The trace step of a movie frame's Y'CbCr conversion done by the backend
/// in the develop's readback ([`Output::Video`]); without it, the encoder
/// converts the frame on the host.
pub const VIDEO_STEP: &str = "Y'CbCr";
fn in_the_demosaic(fused: &Route) -> Route {
    Route {
        ran: fused.ran,
        note: Some("in the demosaic".into()),
        ..Route::default()
    }
}
/// Export the linear mosaic in a CFA mode: no demosaic or highlight
/// reconstruction, only the mode's colour stages and clip normalization.
fn develop_cfa(
    mut frame: RawFrame,
    options: &DevelopOptions,
    mode: CfaMode,
    crop: Rect,
    highlights: PreparedHighlights,
) -> Result<DevelopedFrame> {
    let kind = frame.mosaic.pattern.kind();
    // Metadata keeps reporting rectangles in sensor coordinates.
    let (applied, size) = (frame.applied_orientation, frame.mosaic.size());
    let sensor = move |r: Rect| applied.inverse().rect(r, size);
    let source_crop = crop;
    let crop = match options.cfa_layout {
        Some(layout) => {
            let pattern = frame
                .mosaic
                .pattern
                .bayer()
                .context("CFA layout conformance needs a Bayer sensor")?;
            // Conform in sensor coordinates, as before orientation moved to
            // decode, so equal trims keep their sensor-space tie-break.
            let applied = frame.applied_orientation;
            let size = frame.mosaic.size();
            let sensor = applied.inverse();
            let conformed = conform_crop(
                sensor.rect(crop, size),
                pattern.oriented(sensor, size),
                applied,
                layout,
            )?;
            applied.rect(conformed, sensor.output_size(size))
        }
        None => crop,
    };
    let CfaColor {
        balanced,
        gains,
        matrix,
        native,
        output_gamut,
    } = cfa_color(mode, &frame.metadata, options)?;
    let clip_scale = match &highlights.analysis {
        Some(analysis) if options.cfa_clip_normalize => {
            anyhow::ensure!(
                mode != CfaMode::Raw,
                "clip normalization requires --cfa 2 or above"
            );
            let level = analysis.levels.into_iter().fold(f32::INFINITY, f32::min);
            anyhow::ensure!(
                level.is_finite() && level > 0.,
                "invalid estimated clip level"
            );
            Some(level)
        }
        _ => None,
    };
    if balanced || clip_scale.is_some() {
        let scales = std::array::from_fn::<f32, 3, _>(|c| {
            (if balanced { gains[c] } else { 1. }) / clip_scale.unwrap_or(1.)
        });
        let pattern = frame.mosaic.pattern;
        let width = frame.mosaic.plane.size().width;
        frame
            .mosaic
            .plane
            .data_mut()
            .par_chunks_mut(width)
            .enumerate()
            .for_each(|(y, row)| {
                for (x, v) in row.iter_mut().enumerate() {
                    *v *= scales[pattern.channel(x, y)];
                }
            });
    }
    let mut metadata = frame.metadata.exif;
    hot_pixel_metadata(&mut metadata, options, kind);
    lateral_ca_metadata(&mut metadata, options, kind, frame.lateral_ca.as_ref());
    axial_ca_metadata(
        &mut metadata,
        options,
        match kind {
            CfaKind::Bayer => "mosaic",
            CfaKind::XTrans => "demosaiced",
        },
    );
    if let Some(native) = &native {
        camera_metadata(&mut metadata, native);
    }
    if let Some(analysis) = highlights.analysis {
        metadata.extend(analysis.metadata());
    }
    Common {
        make: frame.metadata.make,
        model: frame.metadata.model,
        backend: "cpu",
        white_balance: if balanced {
            format!("{:?}", options.white_balance)
        } else {
            "bypass".into()
        },
        gains,
        highlight: "bypass".into(),
        gamut_name: if mode == CfaMode::Gamut {
            options
                .gamut
                .as_ref()
                .map_or("native", |g| g.name.as_str())
                .into()
        } else {
            "bypass".into()
        },
        matrix,
        channels: if output_gamut.as_ref().is_some_and(|g| g.xyz) {
            format!(
                "R=X G=Y B=Z, {} sensor samples at their CFA sites",
                kind.name()
            )
        } else {
            format!(
                "RGB={} sensor samples at their CFA sites, zero elsewhere",
                kind.name()
            )
        },
        source_orientation: frame.source_orientation,
        applied_orientation: frame.applied_orientation,
        source_crop: sensor(frame.crop),
        active_area: sensor(frame.active_area),
        crop_mode: options.crop,
        crop: sensor(crop),
    }
    .insert(&mut metadata);
    for (key, value) in [
        (
            "cfa-clip-normalization",
            clip_scale.map_or_else(
                || "off".into(),
                |level| format!("divided by estimated clip level {level}"),
            ),
        ),
        ("algorithm", "bypass".into()),
        ("bayer", mode.name().into()),
        (
            "cfa-pattern",
            frame.mosaic.pattern.shifted(crop.x, crop.y).name(),
        ),
        ("demosaic-transfer", "bypass".into()),
        ("sensor-clipping", format!("{:?}", frame.clipping)),
        (
            "cfa-layout",
            match options.cfa_layout {
                Some(layout) => {
                    format!(
                        "{} enforced; trimmed from {:?}",
                        layout.name(),
                        sensor(source_crop)
                    )
                }
                None => "source".into(),
            },
        ),
        (
            "raw-linearization",
            if mode == CfaMode::Raw {
                format!(
                    "rawler decoder; raw sensor values divided by white level {}, no black subtraction",
                    frame.white_level
                )
            } else {
                "rawler decoder; black-subtracted and normalized".into()
            },
        ),
    ] {
        metadata.insert(key.into(), value);
    }
    Ok(DevelopedFrame {
        pixels: DevelopedPixels::Cfa {
            pattern: frame.mosaic.pattern,
            plane: frame.mosaic.plane,
            matrix,
        },
        crop,
        applied_orientation: frame.applied_orientation,
        pixel_aspect: frame.metadata.pixel_aspect,
        metadata,
        output_gamut,
        demosaic_time: Duration::ZERO,
        color_time: Duration::ZERO,
        highlight_time: clip_scale.is_some().then_some(highlights.time),
        warnings: frame.metadata.warnings,
        trace: frame.trace,
    })
}
/// Develop a source the camera stored already demosaiced. Demosaic and
/// highlight reconstruction are bypassed; white balance, gamut, crop and
/// orientation apply as usual. A CFA mode has no mosaic to export, so its
/// colour stages are applied to the RGB samples instead.
pub fn develop_rgb(
    mut frame: RgbFrame,
    options: &DevelopOptions,
    backend: &dyn ComputeBackend,
) -> Result<DevelopedFrame> {
    let prepared = prepare_rgb(&mut frame, options)?;
    develop_rgb_prepared(frame, options, backend, prepared)
}

/// An RGB source's clips, measured once before scheduler scratch measurement
/// and reused for processing.
pub(crate) struct PreparedRgb {
    pub clipping: [Option<f32>; 3],
    /// Whether the decoder gave the clips rather than the estimate.
    decoder_clipping: bool,
    time: Duration,
}
impl PreparedRgb {
    pub(crate) fn time(&self) -> Duration {
        self.time
    }
}

pub(crate) fn prepare_rgb(frame: &mut RgbFrame, options: &DevelopOptions) -> Result<PreparedRgb> {
    let start = Instant::now();
    // CFA modes write the samples as recorded.
    let uses_clipping = options.cfa.is_none() && options.highlight.uses_clipping();
    // A decoder's own clips are exact; a plateau search can land on the
    // wrong level where its interpolation overshoots.
    let decoder_clipping = uses_clipping && frame.clipping.is_some();
    let clipping = match (uses_clipping, frame.clipping) {
        (false, _) => [None; 3],
        (true, Some(known)) => known.map(Some),
        (true, None) => {
            let clipping = highlight::clipping::rgb::estimate(
                &frame.rgb,
                frame.active_area,
                frame.white_level.recip(),
            )?
            .map(|p| p.map(|p| p.level));
            frame.trace.cpu("clip estimate", start.elapsed());
            clipping
        }
    };
    Ok(PreparedRgb {
        clipping,
        decoder_clipping,
        time: start.elapsed(),
    })
}

pub(crate) fn develop_rgb_prepared(
    mut frame: RgbFrame,
    options: &DevelopOptions,
    backend: &dyn ComputeBackend,
    prepared: PreparedRgb,
) -> Result<DevelopedFrame> {
    let crop = output_crop(
        options.crop,
        frame.rgb.size(),
        frame.active_area,
        frame.crop,
    )?;
    let mut warnings = std::mem::take(&mut frame.metadata.warnings);
    let color = rgb_color(options, &frame.metadata, &mut warnings)?;
    let (gains, matrix) = (color.gains, color.matrix);
    // CFA modes write the samples as recorded.
    let start = Instant::now();
    let (highlight, highlight_metadata) = match options.cfa {
        Some(_) => ("bypass".into(), Vec::new()),
        None => rgb_highlights(
            &mut frame,
            options,
            &prepared,
            gains,
            backend,
            &mut warnings,
        )?,
    };
    let highlight_time = start.elapsed() + prepared.time;
    backend.checkpoint()?;
    if let Some(post) = options.rgb_post_filter() {
        let start = Instant::now();
        frame.rgb = post.apply_between(frame.rgb, &|| backend.checkpoint())?;
        frame.trace.cpu("post-filter", start.elapsed());
        backend.checkpoint()?;
    }
    // Lateral before axial, as for X-Trans frames after their demosaic.
    let slot = lateral_ca_slot(&options.lateral_ca_source);
    let geometry = RgbGeometry::of(&frame);
    if let Some(correction) = rgb_source_correction(geometry, options, &slot)? {
        let start = Instant::now();
        frame.rgb =
            crate::lateral_ca::correct(frame.rgb.into_domain(), &transfer::LINEAR, &correction)?
                .into_domain();
        frame.trace.cpu("lateral CA", start.elapsed());
        backend.checkpoint()?;
    }
    let start = Instant::now();
    if let (Some(settings), None) = (options.axial_ca, options.cfa) {
        let clipping = prepared.clipping.map(|c| c.unwrap_or(1.));
        frame.rgb = crate::axial_ca::correct(
            frame.rgb.into_domain(),
            &transfer::LINEAR,
            Some(clipping),
            &settings,
        )?
        .into_domain();
        frame.trace.cpu("axial CA", start.elapsed());
        backend.checkpoint()?;
    }
    let colour = Instant::now();
    crate::color::processing::PixelColor::new(gains, matrix).apply(&mut frame.rgb)?;
    frame.trace.cpu("colour", colour.elapsed());
    let color_time = start.elapsed();
    let source = RgbSource {
        geometry,
        source_orientation: frame.source_orientation,
        white_level: frame.white_level,
        demosaic: std::mem::take(&mut frame.demosaic),
    };
    let pixel_aspect = frame.metadata.pixel_aspect;
    let metadata = rgb_metadata(
        frame.metadata,
        source,
        options,
        &color,
        crop,
        (highlight, highlight_metadata),
        &slot,
        "cpu",
    );
    Ok(DevelopedFrame {
        pixels: DevelopedPixels::Rgb(frame.rgb),
        crop,
        applied_orientation: frame.applied_orientation,
        pixel_aspect,
        metadata,
        output_gamut: color.output_gamut,
        demosaic_time: Duration::ZERO,
        color_time,
        highlight_time: Some(highlight_time),
        warnings,
        trace: frame.trace,
    })
}

/// Whether a develop with `options` on `backend` asks clips for deferred
/// frames ([`crate::raw::DeferredFrame`]): the backend takes them, and no
/// stage on the host reads the whole RGB. That is no CFA export, no
/// highlight method that reads clip levels unless it repairs gathered tiles
/// and the backend parks RGB for it ([`develop_parked_rgb`]), no axial CA,
/// and lateral CA off or with a solve already known, so nothing is measured
/// on the frame.
pub fn defers(options: &DevelopOptions, backend: &dyn ComputeBackend) -> bool {
    options.cfa.is_none()
        && (!options.highlight.uses_clipping()
            || (options.highlight.sparse_rgb_fraction().is_some() && backend.develops_sparse_rgb()))
        && options.axial_ca.is_none()
        && (options.lateral_ca_rgb_source().is_none()
            || options.lateral_ca_source.known().is_some())
        && backend.develops_deferred()
}

/// Whether a develop with `options` on `backend` asks clips for deferred
/// mosaics ([`crate::backend::DecodeJob::ProResRawMosaic`]): the backend
/// parks mosaics and gathers their tiles, and the only host stages are the
/// clip estimate and a highlight method that repairs the mosaic in its own
/// tiles, recording the sites for the GPU copy (RHI). That is no CFA
/// export, no hot pixel repair, no axial or lateral CA.
pub fn defers_sparse(options: &DevelopOptions, backend: &dyn ComputeBackend) -> bool {
    options.cfa.is_none()
        && options.highlight.uses_clipping()
        && options.highlight.cfa_clip_fraction().is_some()
        && options.hot_pixels.is_none()
        && options.axial_ca.is_none()
        && options.lateral_ca.is_none()
        && backend.develops_sparse()
}

/// The tiles RHI-style highlight methods read around their clipped
/// samples: 32 sensels square, and two of them each way (their own one-tile
/// growth, then their reach of at most 3 sensels).
const SPARSE_TILE: usize = 32;
const SPARSE_GROW: usize = 2;

/// Develop a deferred mosaic ([`defers_sparse`]): parked on `backend`'s GPU
/// with only the clip estimator's samples read back, then only the tiles
/// the highlight method reads, so the host's mosaic holds those tiles and
/// zeros. The method repairs it as on a full frame (it reads nothing
/// else) and the demosaic claims the GPU copy patched with its repair. A
/// backend that declines, or any route that would need the whole host
/// mosaic ([`crate::backend::SparseDeclined`]), decodes the frame in full and
/// develops it as usual, with that result exactly.
fn develop_sparse(
    frame: DeferredFrame,
    options: &DevelopOptions,
    backend: &dyn ComputeBackend,
    output: Output,
) -> Result<DevelopedFrame> {
    let crate::backend::DecodeJob::ProResRawMosaic {
        packet,
        table,
        size,
        orientation,
        pattern,
        margins,
    } = &frame.job
    else {
        anyhow::bail!("not a deferred mosaic");
    };
    let mut route = Route::timed(options.gpu_timing);
    let start = Instant::now();
    let header = proresraw_rs::parse_header(packet)?;
    let active = frame.active_area;
    let channels = [0, 1, 2, 3].map(|phase| pattern.channel(phase % 2, phase / 2));
    let sampling =
        highlight::clipping::SampleGrid::new(active).map(|grid| crate::backend::ClipSampling {
            grid,
            ranges: highlight::clipping::SampleGrid::flat_ranges(*margins),
            channels,
        });
    let job = crate::backend::MosaicJob::ProResRaw {
        packet,
        header: &header,
        table,
        size: *size,
        orientation: *orientation,
    };
    let Some(parked) = backend.try_park_mosaic(job, sampling.as_ref(), &mut route)? else {
        route
            .note
            .get_or_insert_with(|| "the GPU did not park the mosaic".into());
        return develop_on_host(frame, options, backend, output, route);
    };
    let estimate = highlight::clipping::decide(
        &parked.samples.unwrap_or_default(),
        *pattern,
        active,
        *margins,
    )?;
    // At or below the method's own thresholds, so every tile it marks is
    // gathered.
    let fraction = options
        .highlight
        .cfa_clip_fraction()
        .context("a sparse develop needs a CFA clip fraction")?
        .min(0.99)
        * 0.999;
    let tiles = crate::backend::HotTiles {
        size: frame.oriented_size(),
        tile: SPARSE_TILE,
        thresholds: channels.map(|c| estimate.levels[c] * fraction),
        grow: SPARSE_GROW,
    };
    let Some(plane) = backend.try_gather_tiles(&parked.resident, &tiles, &mut route)? else {
        route
            .note
            .get_or_insert_with(|| "the parked mosaic's tiles could not be read".into());
        return develop_on_host(frame, options, backend, output, route);
    };
    let mut warnings = frame.metadata.warnings.clone();
    if parked.skipped_tiles > 0 {
        let index = frame.source.index.unwrap_or_default();
        warnings.push(frame.job.skipped_warning(index, parked.skipped_tiles));
    }
    let mut metadata = frame.metadata.clone();
    metadata.warnings = warnings;
    let mut trace = frame.trace.clone();
    trace.push("decode (sparse)", route, start.elapsed());
    let raw = RawFrame {
        mosaic: CfaImage::new(plane, *pattern)?,
        crop: frame.crop,
        active_area: active,
        source_orientation: frame.source_orientation,
        applied_orientation: frame.applied_orientation,
        clipping: *margins,
        white_level: frame.white_level,
        lateral_ca: None,
        metadata,
        gpu_resident: Some(parked.resident),
        trace,
    };
    let highlights = PreparedHighlights {
        clipping: estimate.levels,
        analysis: Some(estimate),
        corrected: false,
        mosaic_lateral_ca: None,
        time: Duration::ZERO,
    };
    match develop_prepared(raw, options, backend, output.clone(), highlights) {
        Err(error)
            if error
                .downcast_ref::<crate::backend::SparseDeclined>()
                .is_some() =>
        {
            let route = Route {
                note: Some(format!("{error:#}; decoded in full")),
                ..Route::default()
            };
            develop_on_host(frame, options, backend, output, route)
        }
        result => result,
    }
}

/// Develop a deferred frame: on `backend`'s GPU in one go, decode, lateral
/// CA with a known solve, colour, orientation and the output's rounding,
/// when the backend takes it ([`ComputeBackend::try_develop_deferred`]);
/// otherwise the frame is decoded on the host as its clip decodes it and
/// developed as [`develop_rgb`] develops it, with that result exactly. The
/// metadata is the host route's but for `backend` and `demosaic`.
pub fn develop_deferred(
    frame: DeferredFrame,
    options: &DevelopOptions,
    backend: &dyn ComputeBackend,
    output: Output,
) -> Result<DevelopedFrame> {
    if let crate::backend::DecodeJob::ProResRawMosaic { .. } = frame.job {
        return develop_sparse(frame, options, backend, output);
    }
    let mut route = Route::timed(options.gpu_timing);
    let geometry = RgbGeometry {
        size: frame.oriented_size(),
        crop: frame.crop,
        active_area: frame.active_area,
        applied_orientation: frame.applied_orientation,
    };
    let slot = lateral_ca_slot(&options.lateral_ca_source);
    let correction = rgb_source_correction(geometry, options, &slot)?;
    // The GPU warps the planes as stored, so a correction applies only to
    // frames shown as stored.
    let on_gpu = correction
        .as_ref()
        .is_none_or(|_| slot.get().is_some() && frame.applied_orientation == Orientation::IDENTITY);
    if !on_gpu {
        return develop_on_host(frame, options, backend, output, route);
    }
    let start = Instant::now();
    let crop = output_crop(options.crop, geometry.size, frame.active_area, frame.crop)?;
    let mut warnings = frame.metadata.warnings.clone();
    // Where the decode's warning about unfinished tiles goes, as on the host.
    let decoder_warnings = warnings.len();
    let color = rgb_color(options, &frame.metadata, &mut warnings)?;
    let pixel_color = crate::color::processing::PixelColor::new(color.gains, color.matrix);
    let (developed, highlight, steps, highlight_time) = if options.highlight.uses_clipping() {
        let parked = develop_parked_rgb(
            &frame,
            options,
            backend,
            (&pixel_color, color.gains),
            output.clone().cropped(crop),
            correction,
            &mut route,
        )?;
        let Some(parked) = parked else {
            return develop_on_host(frame, options, backend, output, route);
        };
        let ParkedDeveloped {
            developed,
            highlight,
            steps,
            highlight_time,
        } = parked;
        (developed, highlight, steps, Some(highlight_time))
    } else {
        let Some(developed) = backend.try_develop_deferred(
            &frame.job,
            frame.applied_orientation,
            &pixel_color,
            output.clone().cropped(crop),
            correction,
            options.rgb_post_filter(),
            &mut route,
        )?
        else {
            return develop_on_host(frame, options, backend, output, route);
        };
        let highlight = (options.highlight.name().into(), Vec::new());
        let steps = vec![("decode and develop", route, start.elapsed())];
        (developed, highlight, steps, None)
    };
    let DeferredFrame {
        source,
        source_orientation,
        applied_orientation,
        white_level,
        demosaic,
        metadata,
        mut trace,
        ..
    } = frame;
    if developed.skipped_tiles > 0 {
        let index = source.index.unwrap_or_default();
        warnings.insert(
            decoder_warnings,
            frame.job.skipped_warning(index, developed.skipped_tiles),
        );
    }
    let time = start.elapsed();
    // Steps are never empty: the develop is last.
    let ran = steps.last().map(|(_, route, _)| route.ran);
    for (name, route, time) in steps {
        trace.push(name, route, time);
    }
    if matches!(developed.developed, Developed::Video(_)) {
        let mut route = Route {
            note: Some("in the develop".into()),
            ..Route::default()
        };
        if let Some(ran) = ran {
            route.ran = ran;
        }
        trace.push(VIDEO_STEP, route, Duration::ZERO);
    }
    let source = RgbSource {
        geometry,
        source_orientation,
        white_level,
        demosaic: demosaic + " (GPU)",
    };
    let pixel_aspect = metadata.pixel_aspect;
    let metadata = rgb_metadata(
        metadata,
        source,
        options,
        &color,
        crop,
        highlight,
        &slot,
        backend.name(),
    );
    Ok(DevelopedFrame {
        pixels: match developed.developed {
            Developed::Rgb(rgb) => DevelopedPixels::Rgb(rgb),
            Developed::Half(half) => DevelopedPixels::RgbHalf(half),
            Developed::Gpu(image) => DevelopedPixels::Gpu(image),
            Developed::Video(planes) => DevelopedPixels::Video(planes),
        },
        crop,
        applied_orientation,
        pixel_aspect,
        metadata,
        output_gamut: color.output_gamut,
        demosaic_time: Duration::ZERO,
        color_time: time,
        highlight_time,
        warnings,
        trace,
    })
}
/// What [`develop_parked_rgb`] developed: the frame, its highlight stage's
/// name and metadata, the steps for the trace and the repair's time.
struct ParkedDeveloped {
    developed: crate::backend::GpuDeveloped,
    highlight: (String, Vec<(String, String)>),
    steps: Vec<(&'static str, Route, Duration)>,
    highlight_time: Duration,
}

/// Develop a deferred RGB frame with a highlight method that reads clip
/// levels on `backend`'s GPU, its RGB never all on the host: the decode
/// parked in the output orientation, the tiles the method reads gathered
/// ([`SPARSE_TILE`], [`SPARSE_GROW`]; zeros elsewhere), repaired on the host
/// as on the whole frame (the method reads nothing else), then the parked
/// copy patched with the repair and developed as
/// [`ComputeBackend::try_develop_deferred`] develops. The clips are the
/// decoder's; a frame without them, a method that needs the whole frame
/// and any decline return None with `route` noting why, and the caller
/// decodes the frame on the host, with that result exactly.
fn develop_parked_rgb(
    frame: &DeferredFrame,
    options: &DevelopOptions,
    backend: &dyn ComputeBackend,
    (color, gains): (&crate::color::processing::PixelColor, [f32; 3]),
    output: Output,
    correction: Option<crate::lateral_ca::Correction>,
    route: &mut Route,
) -> Result<Option<ParkedDeveloped>> {
    let method = &options.highlight;
    let decline = |route: &mut Route, why: &str| {
        route.note.get_or_insert_with(|| why.into());
        Ok(None)
    };
    let Some(fraction) = method.sparse_rgb_fraction() else {
        return decline(route, "the highlight method reads the whole frame");
    };
    let Some(clips) = frame.clipping else {
        return decline(route, "the decoder gives no clip levels");
    };
    if !backend.develops_sparse_rgb() {
        return decline(route, "the GPU does not park RGB");
    }
    let start = Instant::now();
    let Some(parked) = backend.try_park_rgb(&frame.job, frame.applied_orientation, route)? else {
        return decline(route, "the GPU did not park the RGB");
    };
    // At or below the method's own thresholds, so every tile it marks is
    // gathered.
    let tiles = crate::backend::RgbHotTiles {
        size: frame.oriented_size(),
        tile: SPARSE_TILE,
        thresholds: clips.map(|c| c * fraction.min(0.99) * 0.999),
        grow: SPARSE_GROW,
    };
    let Some(mut rgb) = backend.try_gather_rgb_tiles(&parked.resident, &tiles, route)? else {
        return decline(route, "the parked RGB's tiles could not be read");
    };
    let decode_time = start.elapsed();
    let start = Instant::now();
    let clipping = clips.map(Some);
    let solves = highlight::Solver::timed(backend, options.gpu_timing);
    let mut sites = Vec::new();
    let Some(entries) = method.apply_rgb_recorded(
        &mut rgb,
        frame.active_area,
        clipping,
        gains,
        &solves,
        &mut sites,
    )?
    else {
        return decline(route, "the highlight method has no RGB stage");
    };
    let mut resident = parked.resident;
    resident.record(sites);
    let highlight_time = start.elapsed();
    let start = Instant::now();
    let mut develop = Route::timed(options.gpu_timing);
    let Some(mut developed) = backend.try_develop_parked_rgb(
        &resident,
        &rgb,
        color,
        output,
        correction,
        options.rgb_post_filter(),
        &mut develop,
    )?
    else {
        return decline(route, "the parked RGB could not be developed");
    };
    developed.skipped_tiles = parked.skipped_tiles;
    let highlight = (
        method.name().into(),
        rgb_highlight_entries(method.as_ref(), entries, clipping, true),
    );
    Ok(Some(ParkedDeveloped {
        developed,
        highlight,
        steps: vec![
            ("decode (sparse)", std::mem::take(route), decode_time),
            ("highlights", solves.route(), highlight_time),
            ("develop", develop, start.elapsed()),
        ],
        highlight_time,
    }))
}

/// [`develop_deferred`]'s host route: decode `frame` as its clip does,
/// continuing `route`, then develop it as an undeferred frame develops.
fn develop_on_host(
    frame: DeferredFrame,
    options: &DevelopOptions,
    backend: &dyn ComputeBackend,
    output: Output,
    mut route: Route,
) -> Result<DevelopedFrame> {
    let start = Instant::now();
    let decoded = crate::source::decode_on(&frame.source, frame.request, backend, &mut route)?;
    match decoded {
        crate::raw::Decoded::Rgb(mut rgb) => {
            rgb.trace = frame.trace;
            rgb.trace.push("decode", route, start.elapsed());
            develop_rgb(rgb, options, backend)
        }
        crate::raw::Decoded::Cfa(mut raw) => {
            raw.trace = frame.trace;
            raw.trace.push("decode", route, start.elapsed());
            develop_for_output(raw, options, backend, output)
        }
        crate::raw::Decoded::Deferred(_) => anyhow::bail!("{} decoded deferred", frame.source),
    }
}

/// An RGB source's colour step under `options` and the names the metadata
/// gives it.
struct RgbColor {
    gains: [f32; 3],
    /// Includes the clip exposure's gain.
    matrix: Matrix,
    /// The clip exposure applied in stops; None for a CFA export's RGB.
    exposure: Option<f64>,
    native: Option<Gamut>,
    output_gamut: Option<Gamut>,
    white_balance: String,
    gamut_name: String,
}
/// The colour step of an RGB source with `metadata` under `options`,
/// adding to `warnings` what the source cannot do.
fn rgb_color(
    options: &DevelopOptions,
    metadata: &crate::raw::CameraMetadata,
    warnings: &mut Vec<String>,
) -> Result<RgbColor> {
    Ok(match options.cfa {
        Some(mode) => {
            warnings.push(format!(
                "source is stored demosaiced; --cfa={} writes {} RGB instead of a CFA",
                mode as u8 + 1,
                mode.name()
            ));
            if options.cfa_clip_normalize {
                warnings
                    .push("source is stored demosaiced; --cfa-clip-normalize has no effect".into());
            }
            if let Some(layout) = options.cfa_layout {
                warnings.push(format!(
                    "source is stored demosaiced; --cfa-layout {} has no effect",
                    layout.name()
                ));
            }
            let color = cfa_color(mode, metadata, options)?;
            RgbColor {
                gains: color.gains,
                matrix: color.matrix,
                exposure: None,
                native: color.native,
                output_gamut: color.output_gamut,
                white_balance: if color.balanced {
                    format!("{:?}", options.white_balance)
                } else {
                    "bypass".into()
                },
                gamut_name: match (mode, &options.gamut) {
                    (CfaMode::Gamut, Some(gamut)) => gamut.name.clone(),
                    (CfaMode::Gamut, None) => "native".into(),
                    _ => "bypass".into(),
                },
            }
        }
        None => {
            if !metadata.exif.contains_key("decoder-downscale") {
                warnings.push(format!(
                    "source is stored demosaiced; {} demosaic is not applied",
                    options.algorithm.label()
                ));
            }
            let color = camera::compile_with_camera(
                metadata,
                &options.white_balance,
                options.gamut.as_ref(),
            )?;
            let exposure = options.clip_exposure.stops(metadata.exposure_ev);
            RgbColor {
                gains: color.gains,
                matrix: scale_output(color.camera_to_output, exposure),
                exposure: Some(exposure),
                native: color.camera_gamut.clone(),
                output_gamut: options.gamut.clone().or(color.camera_gamut),
                white_balance: format!("{:?}", options.white_balance),
                gamut_name: options
                    .gamut
                    .as_ref()
                    .map_or("native", |g| g.name.as_str())
                    .into(),
            }
        }
    })
}
/// An RGB source's size and rectangles in output orientation, and the
/// orientation applied.
#[derive(Clone, Copy)]
struct RgbGeometry {
    size: Size,
    crop: Rect,
    active_area: Rect,
    applied_orientation: Orientation,
}
impl RgbGeometry {
    fn of(frame: &RgbFrame) -> Self {
        Self {
            size: frame.rgb.size(),
            crop: frame.crop,
            active_area: frame.active_area,
            applied_orientation: frame.applied_orientation,
        }
    }
}
/// What the metadata of a developed RGB source says of its source.
struct RgbSource {
    geometry: RgbGeometry,
    source_orientation: Orientation,
    white_level: f32,
    demosaic: String,
}
/// The metadata of an RGB source with camera `camera` developed under
/// `options` with `color` into the output `crop`, by `backend`: the
/// highlight method's name and entries, the lateral CA solve `slot` holds.
#[allow(clippy::too_many_arguments)]
fn rgb_metadata(
    camera: crate::raw::CameraMetadata,
    source: RgbSource,
    options: &DevelopOptions,
    color: &RgbColor,
    crop: Rect,
    (highlight, highlight_metadata): (String, Vec<(String, String)>),
    slot: &crate::lateral_ca::Shared,
    backend: &'static str,
) -> Metadata {
    let RgbGeometry {
        size,
        crop: source_crop,
        active_area,
        applied_orientation,
    } = source.geometry;
    let sensor = move |r: Rect| applied_orientation.inverse().rect(r, size);
    let mut metadata = camera.exif;
    if let Some(native) = &color.native {
        camera_metadata(&mut metadata, native);
    }
    metadata.extend(highlight_metadata);
    metadata.insert(
        "lateral-ca".into(),
        options
            .lateral_ca_rgb_source()
            .map_or("off".into(), |s| format!("demosaiced; {}", s.describe())),
    );
    if let Some(solve) = slot.get() {
        metadata.insert("lateral-ca-model".into(), solve.to_string());
    }
    axial_ca_metadata(&mut metadata, options, "demosaiced");
    Common {
        make: camera.make,
        model: camera.model,
        backend,
        white_balance: color.white_balance.clone(),
        gains: color.gains,
        highlight,
        gamut_name: color.gamut_name.clone(),
        matrix: color.matrix,
        channels: if color.output_gamut.as_ref().is_some_and(|g| g.xyz) {
            "R=X G=Y B=Z"
        } else {
            "RGB"
        }
        .into(),
        source_orientation: source.source_orientation,
        applied_orientation,
        source_crop: sensor(source_crop),
        active_area: sensor(active_area),
        crop_mode: options.crop,
        crop: sensor(crop),
    }
    .insert(&mut metadata);
    for (key, value) in [
        ("source-layout", "demosaiced linear RGB".into()),
        ("hot-pixels", "bypass (demosaiced source)".into()),
        ("algorithm", "bypass".into()),
        ("demosaic", source.demosaic),
        (
            "post-filter",
            options
                .rgb_post_filter()
                .map_or_else(|| "off".into(), |p| p.filter.describe()),
        ),
        (
            "demosaic-transfer",
            options
                .rgb_post_filter()
                .map_or("bypass", |p| p.transfer.name())
                .into(),
        ),
        (
            "raw-linearization",
            if options.cfa == Some(CfaMode::Raw) {
                format!(
                    "rawler decoder; raw values divided by white level {}, no black subtraction",
                    source.white_level
                )
            } else {
                "rawler decoder; black-subtracted and normalized".into()
            },
        ),
    ] {
        metadata.insert(key.into(), value);
    }
    if let Some(cfa) = options.cfa {
        metadata.insert("bayer".into(), format!("{} (applied to RGB)", cfa.name()));
    }
    output_gamut_metadata(&mut metadata, color.output_gamut.as_ref());
    if let Some(exposure) = color.exposure {
        clip_exposure_metadata(&mut metadata, options, exposure);
    }
    metadata
}

/// The configured highlight method on an RGB source, in camera space at its
/// measured clips: the metadata `highlight` value and the stage's entries.
fn rgb_highlights(
    frame: &mut RgbFrame,
    options: &DevelopOptions,
    prepared: &PreparedRgb,
    gains: [f32; 3],
    backend: &dyn ComputeBackend,
    warnings: &mut Vec<String>,
) -> Result<(String, Vec<(String, String)>)> {
    let clipping = prepared.clipping;
    let method = &options.highlight;
    if !method.uses_clipping() {
        return Ok((method.name().into(), Vec::new()));
    }
    let start = Instant::now();
    let solves = highlight::Solver::timed(backend, options.gpu_timing);
    let applied = method.apply_rgb(&mut frame.rgb, frame.active_area, clipping, gains, &solves)?;
    if applied.is_some() {
        frame
            .trace
            .push("highlights", solves.route(), start.elapsed());
    }
    let Some(entries) = applied else {
        let reason = if frame.metadata.exif.contains_key("decoder-downscale") {
            "decoder downscale returns RGB"
        } else {
            "source is stored demosaiced"
        };
        warnings.push(format!(
            "{reason}; highlight reconstruction ({}) is disabled",
            method.name()
        ));
        return Ok(("bypass".into(), Vec::new()));
    };
    Ok((
        method.name().into(),
        rgb_highlight_entries(
            method.as_ref(),
            entries,
            clipping,
            prepared.decoder_clipping,
        ),
    ))
}

/// The metadata of an RGB source's highlight stage: what the method
/// measured (`entries`), its settings, the stage and the clips, from the
/// decoder or estimated.
fn rgb_highlight_entries(
    method: &dyn highlight::HighlightReconstruction,
    mut entries: Vec<(String, String)>,
    clipping: [Option<f32>; 3],
    decoder_clipping: bool,
) -> Vec<(String, String)> {
    let (estimator, source) = match decoder_clipping {
        true => ("decoder", "decoder"),
        false => ("rgb-plateau-v1", "estimated"),
    };
    entries.extend(method.metadata());
    entries.extend([
        ("highlight-stage".into(), "linear-rgb".into()),
        ("highlight-clipping".into(), format!("{clipping:?}")),
        ("highlight-clipping-estimator".into(), estimator.into()),
        ("highlight-clipping-source".into(), source.into()),
    ]);
    entries
}

/// A slot a post-demosaic correction fills with the solve it measures, or
/// finds filled, for the metadata; a sequence's frames share theirs.
fn lateral_ca_slot(source: &crate::lateral_ca::Source) -> crate::lateral_ca::Shared {
    match source {
        crate::lateral_ca::Source::Shared(slot) => slot.clone(),
        source => {
            let slot = crate::lateral_ca::Shared::default();
            if let Some(solve) = source.known() {
                let _ = slot.set(solve.clone());
            }
            slot
        }
    }
}
/// The lateral CA correction of an RGB source of `geometry` under
/// `options`, at its full size, inside the output crop. None when the
/// correction is off.
fn rgb_source_correction(
    geometry: RgbGeometry,
    options: &DevelopOptions,
    slot: &crate::lateral_ca::Shared,
) -> Result<Option<crate::lateral_ca::Correction>> {
    let Some(settings) = options.lateral_ca_rgb_source() else {
        return Ok(None);
    };
    let crop = output_crop(
        options.crop,
        geometry.size,
        geometry.active_area,
        geometry.crop,
    )?;
    Ok(Some(rgb_correction(
        settings,
        crop,
        geometry.active_area,
        1,
        slot,
    )))
}
/// The lateral CA solve of an RGB source exactly as a develop under
/// `options` measures it, but before highlight reconstruction, which the
/// develop runs first: a shared source in `options` receives it, so a
/// sequence's frames all use their first frame's solve. None with the
/// correction off or an area too small to measure.
pub fn solve_lateral_ca_rgb(
    frame: RgbFrame,
    options: &DevelopOptions,
) -> Result<Option<crate::lateral_ca::Solve>> {
    let slot = lateral_ca_slot(&options.lateral_ca_source);
    let Some(correction) = rgb_source_correction(RgbGeometry::of(&frame), options, &slot)? else {
        return Ok(None);
    };
    let rgb: RgbImage<Interpolation> = frame.rgb.into_domain();
    crate::lateral_ca::measure(&rgb, &transfer::LINEAR, &correction)
}
/// The lateral CA correction of a demosaiced image `downsample` times
/// smaller than its source, inside the output `crop`: about the centre and
/// half diagonal of the source's `active` area, in the image's own pixels as
/// [`crate::lateral_ca::Correction`] wants them, with the solve `slot` holds
/// or fills.
fn rgb_correction(
    settings: crate::lateral_ca::Settings,
    crop: Rect,
    active: Rect,
    downsample: usize,
    slot: &crate::lateral_ca::Shared,
) -> crate::lateral_ca::Correction {
    let scale = downsample as f32;
    crate::lateral_ca::Correction {
        area: downsampled(crop, downsample),
        centre: [
            (active.x as f32 + (active.width - 1) as f32 / 2.) / scale,
            (active.y as f32 + (active.height - 1) as f32 / 2.) / scale,
        ],
        radius: (active.width as f32 / 2.).hypot(active.height as f32 / 2.) / scale,
        settings,
        source: crate::lateral_ca::Source::Shared(slot.clone()),
    }
}
/// `crop` in the pixels of an output downsampled by `scale`: every output
/// pixel any of whose source block lies inside the crop.
fn downsampled(crop: Rect, scale: usize) -> Rect {
    let (x, y) = (crop.x / scale, crop.y / scale);
    Rect {
        x,
        y,
        width: (crop.x + crop.width).div_ceil(scale) - x,
        height: (crop.y + crop.height).div_ceil(scale) - y,
    }
}
fn output_crop(mode: CropMode, size: Size, active: Rect, default: Rect) -> Result<Rect> {
    let crop = match mode {
        CropMode::Full => Rect::full(size),
        CropMode::ActiveArea => active,
        CropMode::Default => default,
    };
    crop.validate(size)?;
    if matches!(mode, CropMode::Default) {
        anyhow::ensure!(
            crop.x >= active.x
                && crop.y >= active.y
                && crop.x + crop.width <= active.x + active.width
                && crop.y + crop.height <= active.y + active.height,
            "camera default crop is outside active area"
        );
    }
    Ok(crop)
}

/// Shrink `crop` by at most one photosite per edge so the oriented output
/// begins with `layout`. Samples are only dropped, never resampled; of the
/// matching trims, the one keeping the most photosites wins.
fn conform_crop(
    crop: Rect,
    pattern: BayerPattern,
    orientation: Orientation,
    layout: BayerPattern,
) -> Result<Rect> {
    (0..16)
        .filter_map(|bits: usize| {
            let [left, top, right, bottom] = std::array::from_fn(|i| (bits >> i) & 1);
            let trimmed = Rect {
                x: crop.x + left,
                y: crop.y + top,
                width: crop.width.checked_sub(left + right)?,
                height: crop.height.checked_sub(top + bottom)?,
            };
            let size = Size::new(trimmed.width, trimmed.height).ok()?;
            (trimmed.width >= 2
                && trimmed.height >= 2
                && pattern
                    .shifted(trimmed.x, trimmed.y)
                    .oriented(orientation, size)
                    == layout)
                .then_some(trimmed)
        })
        .max_by_key(|r| (r.width * r.height, std::cmp::Reverse((r.x, r.y))))
        .ok_or_else(|| anyhow::anyhow!("crop is too small to conform to {}", layout.name()))
}

struct CfaColor {
    balanced: bool,
    gains: [f32; 3],
    matrix: Matrix,
    native: Option<Gamut>,
    output_gamut: Option<Gamut>,
}
/// Colour stages of a CFA export mode.
fn cfa_color(
    mode: CfaMode,
    metadata: &crate::raw::CameraMetadata,
    options: &DevelopOptions,
) -> Result<CfaColor> {
    // Raw and normalized exports leave white balance and gamut alone; later
    // stages require their color calibration, and failures are reported.
    let balanced = matches!(mode, CfaMode::WhiteBalanced | CfaMode::Gamut);
    let gamut = if mode == CfaMode::Gamut {
        options.gamut.as_ref()
    } else {
        None
    };
    let white_balance = if balanced {
        &options.white_balance
    } else {
        &WhiteBalance::None
    };
    let color = camera::compile_with_camera(metadata, white_balance, gamut);
    let color = if balanced { Some(color?) } else { color.ok() };
    let gains = color.as_ref().map_or([1.; 3], |color| color.gains);
    let matrix = color
        .as_ref()
        .map_or(IDENTITY, |color| color.camera_to_output);
    let native = color.and_then(|color| color.camera_gamut);
    let output_gamut = match mode {
        CfaMode::Raw | CfaMode::Normalized => None,
        CfaMode::WhiteBalanced => native.clone(),
        CfaMode::Gamut => options.gamut.clone().or(native.clone()),
    };
    Ok(CfaColor {
        balanced,
        gains,
        matrix,
        native,
        output_gamut,
    })
}
pub fn develop_cpu(frame: RawFrame, options: &DevelopOptions) -> Result<DevelopedFrame> {
    develop(frame, options, &CpuBackend)
}

fn numbers(values: impl IntoIterator<Item = f64>) -> String {
    values
        .into_iter()
        .map(|v| v.to_string())
        .collect::<Vec<_>>()
        .join(" ")
}

/// Metadata every develop route records. Values that differ by route are
/// given; the rest are formatted here. Rectangles are in sensor coordinates.
struct Common {
    make: String,
    model: String,
    backend: &'static str,
    white_balance: String,
    gains: [f32; 3],
    highlight: String,
    gamut_name: String,
    matrix: Matrix,
    channels: String,
    source_orientation: Orientation,
    applied_orientation: Orientation,
    source_crop: Rect,
    active_area: Rect,
    crop_mode: CropMode,
    crop: Rect,
}
impl Common {
    fn insert(self, metadata: &mut Metadata) {
        for (key, value) in [
            ("camera/make", self.make),
            ("camera/model", self.model),
            ("backend", self.backend.into()),
            ("output-transfer", "linear".into()),
            ("white-balance", self.white_balance),
            ("rgb-gains", format!("{:?}", self.gains)),
            ("highlight", self.highlight),
            ("output-gamut_name", self.gamut_name),
            (
                "camera-to-output",
                numbers(self.matrix.into_iter().flatten()),
            ),
            ("channels", self.channels),
            ("source-orientation", self.source_orientation.0.to_string()),
            (
                "applied-orientation",
                self.applied_orientation.0.to_string(),
            ),
            ("source-crop", format!("{:?}", self.source_crop)),
            ("source-active-area", format!("{:?}", self.active_area)),
            ("output-crop-mode", self.crop_mode.name().into()),
            ("output-crop", format!("{:?}", self.crop)),
        ] {
            metadata.insert(key.into(), value);
        }
    }
}
/// What the clip exposure applied, in stops, and where it came from.
fn clip_exposure_metadata(metadata: &mut Metadata, options: &DevelopOptions, stops: f64) {
    metadata.insert("clip-exposure-ev".into(), stops.to_string());
    metadata.insert(
        "clip-exposure-source".into(),
        options.clip_exposure.source().into(),
    );
}
fn output_gamut_metadata(metadata: &mut Metadata, gamut: Option<&Gamut>) {
    if let Some(gamut) = gamut {
        metadata.insert(
            "output-rgb_to_xyz".into(),
            numbers(gamut.rgb_to_xyz.into_iter().flatten()),
        );
        if let Some(primaries) = gamut.chromaticities() {
            metadata.insert("output-gamut_primaries".into(), numbers(primaries));
        }
    }
}
fn camera_metadata(metadata: &mut Metadata, gamut: &Gamut) {
    metadata.insert("camera-gamut_name".into(), "native".into());
    metadata.insert(
        "camera-rgb_to_xyz".into(),
        numbers(gamut.rgb_to_xyz.into_iter().flatten()),
    );
    if let Some(primaries) = gamut.chromaticities() {
        metadata.insert("camera-gamut_primaries".into(), numbers(primaries));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn demosaiced_lateral_ca_is_centred_on_the_sensor_in_image_pixels() {
        let active = Rect {
            x: 4,
            y: 2,
            width: 101,
            height: 61,
        };
        let crop = Rect {
            x: 10,
            y: 6,
            width: 80,
            height: 40,
        };
        let slot = crate::lateral_ca::Shared::default();
        let settings = crate::lateral_ca::Settings::default();
        let full = rgb_correction(settings, crop, active, 1, &slot);
        assert_eq!(full.area, crop);
        // The crop does not move the centre the solve is about.
        assert_eq!(full.centre, [54., 32.]);
        assert_eq!(full.radius, 50.5f32.hypot(30.5));
        let half = rgb_correction(settings, crop, active, 2, &slot);
        assert_eq!(half.centre, [27., 16.]);
        assert_eq!(half.radius, full.radius / 2.);
    }
    use crate::image::CfaImage;

    #[test]
    fn conformed_crops_trim_at_most_one_photosite_per_edge() {
        for pattern in BayerPattern::ALL {
            for orientation in (1..=8).map(Orientation) {
                for (x, y, width, height) in
                    [(0, 0, 6, 4), (1, 0, 5, 4), (3, 1, 7, 5), (2, 3, 4, 7)]
                {
                    let crop = Rect {
                        x,
                        y,
                        width,
                        height,
                    };
                    for layout in BayerPattern::ALL {
                        let r = conform_crop(crop, pattern, orientation, layout).unwrap();
                        let size = Size::new(r.width, r.height).unwrap();
                        assert_eq!(
                            pattern.shifted(r.x, r.y).oriented(orientation, size),
                            layout
                        );
                        assert!(r.x - crop.x <= 1 && r.y - crop.y <= 1);
                        assert!(
                            (crop.x + crop.width) - (r.x + r.width) <= 1
                                && (crop.y + crop.height) - (r.y + r.height) <= 1
                        );
                        if pattern
                            .shifted(x, y)
                            .oriented(orientation, Size::new(width, height).unwrap())
                            == layout
                        {
                            assert_eq!(r, crop);
                        }
                    }
                }
            }
        }
        let tiny = Rect {
            x: 0,
            y: 0,
            width: 2,
            height: 2,
        };
        assert!(
            conform_crop(tiny, BayerPattern::Rggb, Orientation(1), BayerPattern::Bggr).is_err()
        );
    }

    /// The host backend, claiming the mosaic lateral CA correction in the
    /// highlight stage and declining it when the frame develops.
    struct Declining(std::sync::atomic::AtomicUsize);
    impl ComputeBackend for Declining {
        fn try_develop_mosaic_lateral_ca(
            &self,
            _: &dyn crate::backend::DemosaicAlgorithm,
            _: &CfaImage<Linear>,
            _: &dyn transfer::DemosaicTransfer,
            _: &crate::color::processing::PixelColor,
            _: Output,
            _: &crate::lateral_ca::mosaic::MosaicCorrection,
            _: &mut Route,
        ) -> Result<Option<Developed>> {
            self.0.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            Ok(None)
        }
        fn mosaic_lateral_ca_bytes(
            &self,
            _: Size,
            _: &dyn crate::backend::DemosaicAlgorithm,
            _: &dyn transfer::DemosaicTransfer,
        ) -> Option<usize> {
            Some(0)
        }
        fn name(&self) -> &'static str {
            "cpu"
        }
        fn supports(&self, algorithm: &dyn crate::backend::DemosaicAlgorithm) -> bool {
            crate::backend::CpuBackend.supports(algorithm)
        }
        fn working_bytes(
            &self,
            size: Size,
            algorithm: &dyn crate::backend::DemosaicAlgorithm,
        ) -> Result<usize> {
            crate::backend::CpuBackend.working_bytes(size, algorithm)
        }
        fn demosaic(
            &self,
            algorithm: &dyn crate::backend::DemosaicAlgorithm,
            input: &CfaImage<Interpolation>,
        ) -> Result<RgbImage<Interpolation>> {
            crate::backend::CpuBackend.demosaic(algorithm, input)
        }
    }

    /// The host backend, claiming the axial CA pass and declining it when
    /// asked to run it.
    struct DecliningAxial(std::sync::atomic::AtomicUsize);
    impl ComputeBackend for DecliningAxial {
        fn try_axial_ca_mosaic(
            &self,
            _: &CfaImage<Linear>,
            _: [f32; 3],
            _: &crate::axial_ca::Settings,
            _: &mut Route,
        ) -> Result<Option<(Plane, Option<crate::backend::Resident>)>> {
            self.0.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            Ok(None)
        }
        fn axial_ca_bytes(&self, _: Size, _: &crate::axial_ca::Settings) -> Option<usize> {
            Some(0)
        }
        fn name(&self) -> &'static str {
            "cpu"
        }
        fn supports(&self, algorithm: &dyn crate::backend::DemosaicAlgorithm) -> bool {
            crate::backend::CpuBackend.supports(algorithm)
        }
        fn working_bytes(
            &self,
            size: Size,
            algorithm: &dyn crate::backend::DemosaicAlgorithm,
        ) -> Result<usize> {
            crate::backend::CpuBackend.working_bytes(size, algorithm)
        }
        fn demosaic(
            &self,
            algorithm: &dyn crate::backend::DemosaicAlgorithm,
            input: &CfaImage<Interpolation>,
        ) -> Result<RgbImage<Interpolation>> {
            crate::backend::CpuBackend.demosaic(algorithm, input)
        }
    }

    #[test]
    fn a_declined_axial_correction_is_applied_on_the_host() {
        let size = Size::new(96, 64).unwrap();
        let frame = || RawFrame {
            mosaic: CfaImage::new(
                Plane::from_fn(size, |x, y| {
                    let (x, y) = (x as f32, y as f32);
                    0.4 + 0.2 * ((x / 7.3).sin() * (y / 5.1).sin())
                        + 0.1 * ((x / 23. + y / 31.).sin() * 6.).tanh()
                }),
                BayerPattern::Rggb,
            )
            .unwrap(),
            crop: Rect::full(size),
            active_area: Rect::full(size),
            source_orientation: Orientation(1),
            applied_orientation: Orientation(1),
            clipping: [1.; 3],
            white_level: 1.,
            lateral_ca: None,
            metadata: Default::default(),
            gpu_resident: None,
            trace: Default::default(),
        };
        let options = DevelopOptions {
            white_balance: WhiteBalance::None,
            highlight: std::sync::Arc::new(highlight::OFF),
            axial_ca: Some(Default::default()),
            ..Default::default()
        };
        let declining = DecliningAxial(Default::default());
        let declined = develop(frame(), &options, &declining).unwrap();
        let host = develop(frame(), &options, &crate::backend::CpuBackend).unwrap();
        assert_eq!(declining.0.into_inner(), 1);
        let (DevelopedPixels::Rgb(a), DevelopedPixels::Rgb(b)) = (&declined.pixels, &host.pixels)
        else {
            panic!("float output")
        };
        assert!(
            a.planes()
                .iter()
                .zip(b.planes())
                .all(|(a, b)| a.data() == b.data())
        );
        assert_eq!(
            declined.metadata.get("axial-ca"),
            host.metadata.get("axial-ca")
        );
        // The pass did something to this frame.
        let uncorrected = develop(
            frame(),
            &DevelopOptions {
                axial_ca: None,
                ..options.clone()
            },
            &crate::backend::CpuBackend,
        )
        .unwrap();
        let DevelopedPixels::Rgb(c) = &uncorrected.pixels else {
            panic!("float output")
        };
        assert!(
            a.planes()
                .iter()
                .zip(c.planes())
                .any(|(a, c)| a.data() != c.data())
        );
    }

    /// The host backend, as if its GPU kept the corrected mosaic: the axial
    /// pass returns a token, and the demosaic records the token it gets.
    #[derive(Default)]
    struct KeepingAxial(std::sync::Mutex<Option<Option<crate::backend::Resident>>>);
    impl ComputeBackend for KeepingAxial {
        fn try_axial_ca_mosaic(
            &self,
            mosaic: &CfaImage<Linear>,
            clipping: [f32; 3],
            settings: &crate::axial_ca::Settings,
            _: &mut Route,
        ) -> Result<Option<(Plane, Option<crate::backend::Resident>)>> {
            let plane = crate::axial_ca::correct_mosaic(mosaic, clipping, settings)?;
            Ok(Some((plane, Some(crate::backend::Resident::new(7)))))
        }
        fn try_develop_resident(
            &self,
            _: &dyn crate::backend::DemosaicAlgorithm,
            _: &CfaImage<Linear>,
            _: &dyn DemosaicTransfer,
            _: &crate::color::processing::PixelColor,
            _: Output,
            resident: Option<&crate::backend::Resident>,
            _: &mut Route,
        ) -> Result<Option<crate::backend::Developed>> {
            *self.0.lock().unwrap() = Some(resident.cloned());
            Ok(None)
        }
        fn name(&self) -> &'static str {
            "keeping"
        }
        fn supports(&self, algorithm: &dyn crate::backend::DemosaicAlgorithm) -> bool {
            crate::backend::CpuBackend.supports(algorithm)
        }
        fn working_bytes(
            &self,
            size: Size,
            algorithm: &dyn crate::backend::DemosaicAlgorithm,
        ) -> Result<usize> {
            crate::backend::CpuBackend.working_bytes(size, algorithm)
        }
        fn demosaic(
            &self,
            algorithm: &dyn crate::backend::DemosaicAlgorithm,
            input: &CfaImage<Interpolation>,
        ) -> Result<RgbImage<Interpolation>> {
            crate::backend::CpuBackend.demosaic(algorithm, input)
        }
    }

    /// Every host write to the mosaic after the axial pass reaches the
    /// demosaic's token: the highlight repairs and the mirrored border as
    /// patch sites, a CFA stage that names no sites as a revision.
    #[test]
    fn host_writes_after_the_axial_pass_reach_the_gpu_token() {
        let size = Size::new(96, 64).unwrap();
        let inset = Rect {
            x: 4,
            y: 2,
            width: 88,
            height: 60,
        };
        let frame = |active: Rect| RawFrame {
            mosaic: CfaImage::new(
                Plane::from_fn(size, |x, y| {
                    let (fx, fy) = (x as f32, y as f32);
                    let bright = (fx - 40.).hypot(fy - 30.) < 9.;
                    if bright {
                        1.
                    } else {
                        0.3 + 0.2 * ((fx / 7.3).sin() * (fy / 5.1).sin())
                    }
                }),
                BayerPattern::Rggb,
            )
            .unwrap(),
            crop: active,
            active_area: active,
            source_orientation: Orientation(1),
            applied_orientation: Orientation(1),
            clipping: [1.; 3],
            white_level: 1.,
            lateral_ca: None,
            metadata: Default::default(),
            gpu_resident: None,
            trace: Default::default(),
        };
        let outside = size.pixels() - inset.width * inset.height;
        for (method, active, crop) in [
            ("off", Rect::full(size), CropMode::Full),
            ("off", inset, CropMode::ActiveArea),
            ("rhi", Rect::full(size), CropMode::Full),
            ("rhi", inset, CropMode::ActiveArea),
            ("gainmatch", Rect::full(size), CropMode::Full),
        ] {
            let options = DevelopOptions {
                white_balance: WhiteBalance::Gains([2., 1., 1.5]),
                highlight: highlight::lookup(method).unwrap(),
                axial_ca: Some(Default::default()),
                crop,
                ..Default::default()
            };
            let backend = KeepingAxial::default();
            develop(frame(active), &options, &backend).unwrap();
            let resident = backend.0.into_inner().unwrap().flatten().unwrap();
            assert_eq!(resident.frame(), 7);
            let patch = resident.patch();
            let border = if crop == CropMode::Full { 0 } else { outside };
            match method {
                "off" => assert_eq!(patch.map(<[u32]>::len), Some(border), "{method}"),
                "rhi" => assert!(patch.unwrap().len() > border, "{method} {crop:?}"),
                _ => assert_eq!(patch, None, "{method}"),
            }
        }
    }

    #[test]
    fn a_declined_mosaic_correction_is_applied_on_the_host() {
        let size = Size::new(320, 240).unwrap();
        // Mirrored about an inset active area, as a cropped output is.
        let active = Rect {
            x: 5,
            y: 4,
            width: 308,
            height: 229,
        };
        let frame = || RawFrame {
            mosaic: CfaImage::new(
                Plane::from_fn(size, |x, y| {
                    let (x, y) = (x as f32, y as f32);
                    0.4 + 0.2 * ((x / 7.3).sin() * (y / 5.1).sin())
                        + 0.1 * ((x / 23. + y / 31.).sin() * 6.).tanh()
                }),
                BayerPattern::Rggb,
            )
            .unwrap(),
            crop: active,
            active_area: active,
            source_orientation: Orientation(1),
            applied_orientation: Orientation(1),
            clipping: [1.; 3],
            white_level: 1.,
            lateral_ca: None,
            metadata: Default::default(),
            gpu_resident: None,
            trace: Default::default(),
        };
        let solve = crate::lateral_ca::Solve::from_numbers(&[
            -2e-3, 1e-3, 0., 1e-3, 0., 2e-3, 0., -1e-3, 0., 1e-3,
        ])
        .unwrap();
        let options = DevelopOptions {
            white_balance: WhiteBalance::None,
            highlight: std::sync::Arc::new(highlight::OFF),
            lateral_ca: Some(Default::default()),
            lateral_ca_source: crate::lateral_ca::Source::Fixed(solve),
            ..Default::default()
        };
        let declining = Declining(Default::default());
        let declined = develop(frame(), &options, &declining).unwrap();
        let host = develop(frame(), &options, &crate::backend::CpuBackend).unwrap();
        assert_eq!(declining.0.into_inner(), 1);
        let (DevelopedPixels::Rgb(a), DevelopedPixels::Rgb(b)) = (&declined.pixels, &host.pixels)
        else {
            panic!("float output")
        };
        assert!(
            a.planes()
                .iter()
                .zip(b.planes())
                .all(|(a, b)| a.data() == b.data())
        );
        let uncorrected = develop(
            frame(),
            &DevelopOptions {
                lateral_ca: None,
                ..options.clone()
            },
            &crate::backend::CpuBackend,
        )
        .unwrap();
        let DevelopedPixels::Rgb(c) = &uncorrected.pixels else {
            panic!("float output")
        };
        assert_ne!(a.planes()[0].data(), c.planes()[0].data());
    }
}
