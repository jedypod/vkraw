//! A ProRes movie exported on the GPU, its frames converted to Y'CbCr in the
//! develop's readback, against the same movie exported on the host.
#[path = "../../../tests/support/dng.rs"]
#[allow(dead_code)]
mod dng;
use oxideav_prores::{
    decoder::{BitDepth, decode_packet_with_depth},
    frame::ChromaFormat,
};
use std::sync::Arc;
use vkraw_core::color::output::Transform;
use vkraw_core::{
    backend::{ComputeBackend, CpuBackend},
    color::curve::{Curve, CurveTable},
    develop::{DevelopOptions, VIDEO_STEP},
    image::PixelAspect,
    prores::{
        ColorTags, FrameRate,
        encode::{Profile, Settings},
        movie::{self, Movie},
    },
    scheduling::{Job, ScheduleOptions},
};
use vkraw_vulkan::VulkanBackend;

fn gpu() -> Option<VulkanBackend> {
    match VulkanBackend::new() {
        Ok(gpu) => Some(gpu),
        Err(e) => {
            assert!(std::env::var_os("VKRAW_REQUIRE_VULKAN").is_none(), "{e:#}");
            None
        }
    }
}
/// The coded frames of a movie vkraw wrote: its `mdat` holds them back to
/// back, each starting with its size and `icpf`.
fn packets(file: &[u8]) -> Vec<&[u8]> {
    let mut at = 0;
    let mdat = loop {
        let size = u32::from_be_bytes(file[at..at + 4].try_into().unwrap()) as usize;
        let (header, size) = match size {
            1 => (
                16,
                u64::from_be_bytes(file[at + 8..at + 16].try_into().unwrap()) as usize,
            ),
            size => (8, size),
        };
        if &file[at + 4..at + 8] == b"mdat" {
            break &file[at + header..at + size];
        }
        at += size;
    };
    let mut packets = Vec::new();
    let mut at = 0;
    while at < mdat.len() {
        let size = u32::from_be_bytes(mdat[at..at + 4].try_into().unwrap()) as usize;
        assert_eq!(&mdat[at + 4..at + 8], b"icpf");
        packets.push(&mdat[at..at + size]);
        at += size;
    }
    packets
}

#[test]
fn a_gpu_movie_codes_the_frames_a_host_movie_codes() {
    let Some(gpu) = gpu() else { return };
    let dir = tempfile::tempdir().unwrap();
    let jobs: Vec<_> = (0..3)
        .map(|i| {
            let input = dir.path().join(format!("clip_{i:04}.DNG"));
            std::fs::write(&input, dng::fixture_with_size(258, 174)).unwrap();
            Job {
                input: input.into(),
                output: dir.path().join("unused.exr"),
            }
        })
        .collect();
    let transform = Arc::new(Transform {
        curve: CurveTable::new(Curve::LogC3),
        cube: None,
    });
    for (profile, bits, depth, chroma) in [
        (Profile::Hq, 10, BitDepth::Ten, ChromaFormat::Y422),
        (Profile::P4444, 12, BitDepth::Twelve, ChromaFormat::Y444),
    ] {
        let settings = Settings {
            profile,
            rate: FrameRate::new(24, 1).unwrap(),
            tags: ColorTags {
                primaries: 1,
                transfer: 1,
                matrix: 1,
            },
            pixel_aspect: PixelAspect::Auto,
            framing: vkraw_core::framing::Framing::default(),
            capture_time: false,
        };
        let export = |backend: &dyn ComputeBackend, name: &str| {
            let output = dir.path().join(name);
            let report = movie::run(
                &Movie {
                    jobs: &jobs,
                    slots: &[0, 1, 2],
                    frames: 3,
                    output: &output,
                    overwrite: true,
                },
                &DevelopOptions::default(),
                &settings,
                &transform,
                &ScheduleOptions {
                    threads: 4,
                    max_inflight: 2,
                    ..Default::default()
                },
                backend,
                None,
                |_| {},
            )
            .unwrap();
            let converted: Vec<bool> = report
                .batch
                .frames
                .iter()
                .map(|f| f.result.as_ref().unwrap().trace.step(VIDEO_STEP).is_some())
                .collect();
            (std::fs::read(output).unwrap(), converted)
        };
        let (device, converted) = export(&gpu, "gpu.mov");
        assert_eq!(converted, [true; 3], "{profile:?}: converted on the GPU");
        let (host, converted) = export(&CpuBackend, "host.mov");
        assert_eq!(converted, [false; 3]);
        let (device, host) = (packets(&device), packets(&host));
        assert_eq!(device.len(), 3);
        for (frame, (d, h)) in device.iter().zip(&host).enumerate() {
            let decode =
                |p: &[u8]| decode_packet_with_depth(p, None, Some((depth, chroma))).unwrap();
            let (d, h) = (decode(d), decode(h));
            for (plane, (d, h)) in d.planes.iter().zip(&h.planes).enumerate() {
                let codes = |b: &[u8]| -> Vec<u16> {
                    b.as_chunks::<2>()
                        .0
                        .iter()
                        .map(|b| u16::from_le_bytes(*b))
                        .collect()
                };
                let (d, h) = (codes(&d.data), codes(&h.data));
                assert_eq!(d.len(), h.len());
                let worst = d.iter().zip(&h).map(|(a, b)| a.abs_diff(*b)).max().unwrap();
                let total: u64 = d
                    .iter()
                    .zip(&h)
                    .map(|(a, b)| u64::from(a.abs_diff(*b)))
                    .sum();
                eprintln!(
                    "{profile:?} frame {frame} plane {plane}: worst {worst}, mean {:.4}",
                    total as f64 / d.len() as f64
                );
                // The GPU route rounds RGB to binary16 before converting, as
                // its half readback always has; the host backend converts
                // f32. Measured on these frames, the GPU's half route and its
                // Y'CbCr route are equally far from the host's: worst 3 and
                // mean 0.36 codes at 10 bits, worst 8 and mean 0.85 at 12.
                let scale = 1u64 << (bits - 10);
                assert!(
                    u64::from(worst) <= 4 * scale,
                    "{profile:?} frame {frame} plane {plane}: {worst}"
                );
                assert!(
                    total * 2 <= d.len() as u64 * scale,
                    "{profile:?} frame {frame} plane {plane}"
                );
            }
        }
    }
}
