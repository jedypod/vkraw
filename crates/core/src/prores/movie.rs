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
use crate::color::output::Transform;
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
        ..ExrSettings::default()
    };
    // The backend converts each frame to Y'CbCr where it can, reading back
    // only the codes; frames it returns as RGB are converted on the host.
    let target = Arc::new(VideoTarget::new(transform.clone(), settings));
    let mut writer: Option<MovWriter> = None;
    let batch = scheduling::run_with_encoder(
        movie.jobs,
        options,
        &exr,
        Some(&target),
        schedule,
        backend,
        shared,
        on_event,
        |_, frame, _, lanes| {
            let threads = rayon::current_num_threads() / lanes;
            Ok(Packet {
                data: encode::encode(&mut frame.pixels, frame.crop, &target, settings, threads)?,
                width: frame.crop.width,
                height: frame.crop.height,
                pixel_aspect: settings
                    .pixel_aspect
                    .resolve(frame.pixel_aspect, frame.applied_orientation),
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
    writer
        .finish()?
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
        pixel_aspect: spacing(pixel_aspect)?,
    })
}

/// A pixel aspect ratio as `pasp` spacing: the nearest fraction with a
/// denominator of at most 1000 (2 → 2:1, 1.333… → 4:3, 1.33 → 133:100).
fn spacing(ratio: f64) -> Result<(u32, u32)> {
    ensure!(
        (1e-3..1e6).contains(&ratio),
        "invalid pixel aspect ratio {ratio}"
    );
    // Continued fraction convergents, kept while the denominator fits.
    let (mut h0, mut k0, mut h1, mut k1) = (0u64, 1u64, 1u64, 0u64);
    let mut x = ratio;
    loop {
        let a = x.floor();
        let (h2, k2) = (a as u64 * h1 + h0, a as u64 * k1 + k0);
        if k2 > 1000 || h2 > u32::MAX as u64 {
            break;
        }
        (h0, k0, h1, k1) = (h1, k1, h2, k2);
        let fraction = x - a;
        if fraction < 1e-9 || (h1 as f64 / k1 as f64 - ratio).abs() < 1e-9 * ratio {
            break;
        }
        x = 1. / fraction;
    }
    Ok((u32::try_from(h1)?, u32::try_from(k1.max(1))?))
}

#[cfg(test)]
mod tests {
    use super::spacing;

    #[test]
    fn spacing_is_the_nearest_small_fraction() {
        assert_eq!(spacing(1.).unwrap(), (1, 1));
        assert_eq!(spacing(2.).unwrap(), (2, 1));
        assert_eq!(spacing(4. / 3.).unwrap(), (4, 3));
        assert_eq!(spacing(1.33).unwrap(), (133, 100));
        assert_eq!(spacing(0.5).unwrap(), (1, 2));
        let (h, v) = spacing(std::f64::consts::PI).unwrap();
        assert!(v <= 1000 && (f64::from(h) / f64::from(v) - std::f64::consts::PI).abs() < 1e-6);
        for bad in [0., -1., f64::NAN, f64::INFINITY, 1e-4] {
            assert!(spacing(bad).is_err(), "{bad}");
        }
    }
}
