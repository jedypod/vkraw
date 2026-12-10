//! One image sequence developed into one ProRes QuickTime movie.
//!
//! Frames develop and encode in parallel on the shared scheduler, are appended as
//! they finish and published once every movie frame has data. Movie frames with no
//! source (gaps in the numbering) and frames that fail are black, so the movie keeps
//! the sequence's timing; failures are still reported in the batch.
use super::{
    encode::{self, Settings, VideoTarget},
    mov::{MovWriter, VideoFormat},
};
use crate::backend::ComputeBackend;
use crate::color::output::{Source, Transform};
use crate::develop::DevelopOptions;
use crate::encoding::{ExrSampleType, ExrSettings};
use crate::scheduling::{
    self, BatchReport, Cancelled, Event, Job, ScheduleOptions, SharedResources,
};
use anyhow::{Context, Result, bail, ensure};
use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::Ordering;

/// The frames of one movie.
pub struct Movie<'a> {
    /// The sequence's existing frames, in order. Their outputs are unused.
    pub jobs: &'a [Job],
    /// Each job's frame number in the movie, increasing.
    pub slots: &'a [usize],
    /// Movie length in frames, gaps included.
    pub frames: usize,
    pub output: &'a Path,
    pub overwrite: bool,
}

pub struct MovieReport {
    pub batch: BatchReport,
    /// Movie frames written black: gaps and failed frames, in order.
    pub black: Vec<usize>,
}

/// A coded frame and its size.
struct Packet {
    data: Vec<u8>,
    width: usize,
    height: usize,
    /// The frame's resolved pixel aspect ratio.
    pixel_aspect: f64,
}

#[allow(clippy::too_many_arguments)]
pub fn run(
    movie: &Movie,
    options: &DevelopOptions,
    settings: &Settings,
    transform: &Arc<Transform>,
    schedule: &ScheduleOptions,
    backend: &dyn ComputeBackend,
    shared: Option<&SharedResources>,
    on_event: impl FnMut(Event<'_>),
) -> Result<MovieReport> {
    ensure!(
        movie.jobs.len() == movie.slots.len(),
        "one movie frame per job"
    );
    ensure!(
        movie.slots.windows(2).all(|w| w[0] < w[1])
            && movie.slots.last().is_some_and(|&s| s < movie.frames),
        "movie frames must increase within the movie"
    );
    // Half sizes the plan, and is what a frame the backend cannot convert to
    // Y'CbCr comes back as: ProRes holds at most 12 bits.
    let exr = ExrSettings {
        sample_type: ExrSampleType::Half,
        overwrite: movie.overwrite,
        codec_bytes_per_pixel: settings.profile.codec_bytes_per_pixel(),
        framing: settings.framing,
        ..ExrSettings::default()
    };
    // The backend converts each frame to Y'CbCr where it can, reading back
    // only the codes; frames it returns as RGB are converted on the host.
    // Framing crops and resamples host RGB, so it asks for that instead.
    let target = Arc::new(VideoTarget::new(transform.clone(), settings));
    let framed = !settings.framing.is_identity();
    let mut writer: Option<MovWriter> = None;
    let batch = scheduling::run_with_encoder(
        movie.jobs,
        options,
        &exr,
        (!framed).then_some(&target),
        schedule,
        backend,
        shared,
        on_event,
        |_, frame, _, lanes| {
            let threads = rayon::current_num_threads() / lanes;
            let pixel_aspect = settings
                .pixel_aspect
                .resolve(frame.pixel_aspect, frame.applied_orientation);
            if !framed {
                return Ok(Packet {
                    data: encode::encode(
                        &mut frame.pixels,
                        frame.crop,
                        &target,
                        settings,
                        threads,
                    )?,
                    width: frame.crop.width,
                    height: frame.crop.height,
                    pixel_aspect,
                });
            }
            let (source, pixel_aspect) = Source::framed(
                &frame.pixels,
                frame.crop,
                &settings.framing,
                pixel_aspect,
                transform,
            )?;
            let (width, height) = source.size();
            let planes = encode::convert_source(&source, &target)?;
            drop(source);
            Ok(Packet {
                data: encode::compress(planes, settings, threads)?,
                width,
                height,
                pixel_aspect,
            })
        },
        |index, packet: Packet| {
            let writer = match &mut writer {
                Some(writer) => writer,
                None => writer.insert(MovWriter::create(
                    movie.output,
                    format(settings, packet.width, packet.height, packet.pixel_aspect)?,
                    movie.frames,
                    movie.overwrite,
                )?),
            };
            let (width, height) = writer.size();
            ensure!(
                (packet.width, packet.height) == (width, height),
                "frame is {}x{}, the movie {width}x{height}",
                packet.width,
                packet.height
            );
            writer.write(movie.slots[index], &packet.data)
        },
    )?;
    ensure!(!schedule.cancellation.load(Ordering::Relaxed), Cancelled);
    let Some(mut writer) = writer else {
        bail!("no frame of the sequence developed; no movie was written");
    };
    let black: Vec<usize> = writer.missing().collect();
    if !black.is_empty() {
        let (width, height) = writer.size();
        let packet = encode::black(width, height, settings, rayon::current_num_threads())?;
        for &slot in &black {
            writer.write(slot, &packet)?;
        }
    }
    let modified = settings
        .capture_time
        .then(|| {
            movie
                .jobs
                .first()
                .and_then(|job| crate::source::captured_at(&job.input))
        })
        .flatten();
    writer
        .finish()?
        .modified(modified)
        .finish()
        .with_context(|| format!("publish {}", movie.output.display()))?;
    Ok(MovieReport { batch, black })
}

fn format(
    settings: &Settings,
    width: usize,
    height: usize,
    pixel_aspect: f64,
) -> Result<VideoFormat> {
    Ok(VideoFormat {
        fourcc: settings.profile.fourcc(),
        compressor: settings.profile.label(),
        width: u16::try_from(width).context("frame too wide for a movie")?,
        height: u16::try_from(height).context("frame too tall for a movie")?,
        rate: settings.rate,
        color: settings.tags,
        pixel_aspect: crate::image::aspect_spacing(pixel_aspect)?,
    })
}
