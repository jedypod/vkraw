//! The video epilogue of develop: a movie frame's Y'CbCr codes computed from
//! the linear output planes and read back in place of RGB
//! ([`vkraw_core::backend::Output::Video`]). The kernel (video.wgsl) does
//! what the half readback and [`vkraw_core::prores::encode::convert`] do
//! together: colour as the half pack colours, round to binary16, curve,
//! optional LUT, the tagged matrix with video range, 4:2:2 pairing and
//! rounding, over the frame's crop in output orientation. 4:2:2 reads back
//! 4 bytes a pixel instead of the half pack's 6.
//!
//! The matrix and the pair average round every product and sum as the host
//! does. The curve's interpolation and the LUT's may contract into FMAs, as
//! the viewer's do, which moves a code across a rounding boundary rarely:
//! the codes are the host route's to within one.
use crate::gpu;
use anyhow::{Result, ensure};
use bytemuck::{Pod, Zeroable};
use vkraw_core::{
    color::processing::PixelColor,
    image::{Orientation, Rect, Size},
    prores::encode::{VideoPlanes, VideoTarget},
};

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Params {
    units: u32,
    groups_x: u32,
    unfused: u32,
    exact: u32,
    gains: [f32; 4],
    matrix: [[f32; 4]; 3],
    source: [u32; 4],
    crop: [u32; 4],
    layout: [u32; 4],
    offsets: [u32; 4],
    lut_min: [f32; 4],
    lut_scale: [f32; 4],
    rows: [[f32; 4]; 3],
    limits: [f32; 4],
}

/// Where the planes of a crop sit in the kernel's output buffer: after a
/// flags word ([`NONFINITE`]), each row padded to a whole word.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Layout {
    pub width: usize,
    pub height: usize,
    pub chroma_width: usize,
    pub y_words: usize,
    pub c_words: usize,
}
impl Layout {
    pub fn new(crop: Rect, target: &VideoTarget) -> Self {
        let chroma_width = target.chroma_width(crop.width);
        Self {
            width: crop.width,
            height: crop.height,
            chroma_width,
            y_words: crop.width.div_ceil(2),
            c_words: chroma_width.div_ceil(2),
        }
    }
    /// Bytes of the flags word and the three planes.
    pub fn bytes(&self) -> u64 {
        (1 + self.height * (self.y_words + 2 * self.c_words)) as u64 * 4
    }
    /// The flags, and the planes, rows unpadded, as [`VideoPlanes`].
    pub fn copy_out(&self, mapped: &[u8]) -> (u32, VideoPlanes) {
        let flags = u32::from_le_bytes(mapped[..4].try_into().unwrap());
        let mapped = &mapped[4..];
        let h = self.height;
        let plane = |start: usize, words: usize, samples: usize| {
            let rows = &mapped[start * 4..(start + h * words) * 4];
            if words * 2 == samples {
                return rows.to_vec();
            }
            let mut out = Vec::with_capacity(samples * 2 * h);
            for row in rows.chunks_exact(words * 4) {
                out.extend_from_slice(&row[..samples * 2]);
            }
            out
        };
        let cb = h * self.y_words;
        let cr = cb + h * self.c_words;
        let planes = VideoPlanes {
            width: self.width,
            height: self.height,
            planes: [
                plane(0, self.y_words, self.width),
                plane(cb, self.c_words, self.chroma_width),
                plane(cr, self.c_words, self.chroma_width),
            ],
        };
        (flags, planes)
    }
}

/// The bytes the epilogue adds for a target: its curve table and cube,
/// uploaded with the frame, and the parameters.
/// Flag: a coloured sample was nonfinite.
pub(crate) const NONFINITE: u32 = 1;

/// What the epilogue for `crop` needs beyond a readback of 6 bytes a pixel
/// (the half pack's, which a demosaic's device layout covers along with
/// its 12-byte f32 readback): the tables and parameters, the flags word and
/// the rows' padding, in the codes and in their readback.
pub(crate) fn extra_bytes(target: &VideoTarget, crop: Rect) -> u64 {
    table_bytes(target) + 2 * (4 + 3 * 2 * crop.height as u64)
}
/// Whether this device takes the epilogue for `crop`: its codes fit one
/// binding.
pub(crate) fn fits(target: &VideoTarget, crop: Rect, limits: &wgpu::Limits) -> bool {
    Layout::new(crop, target).bytes()
        <= u64::from(limits.max_storage_buffer_binding_size).min(limits.max_buffer_size)
}

pub(crate) fn table_bytes(target: &VideoTarget) -> u64 {
    let transform = target.transform();
    let cube = transform.cube.as_ref().map_or(4, |c| c.table().len() * 12);
    (transform.curve.as_slice().len() * 4 + cube + size_of::<Params>()) as u64
}

pub(crate) struct Pipelines {
    layout: wgpu::BindGroupLayout,
    convert: wgpu::ComputePipeline,
}
impl Pipelines {
    pub fn new(device: &wgpu::Device) -> Self {
        use gpu::Binding::{Read, Uniform, Write};
        let layout = gpu::layout(
            device,
            "video output",
            &[Read, Read, Read, Write, Uniform, Read, Read],
        );
        let source = [
            include_str!("video.wgsl").replace("// OUTPUT_COMMON", crate::output::COMMON),
            vkraw_core::color::CURVE_LUT_WGSL.into(),
        ]
        .concat();
        let [convert] = gpu::pipelines(device, &layout, "video output", &source, ["convert"]);
        Self { layout, convert }
    }
}

impl super::VulkanBackend {
    /// Record the video epilogue over the linear output planes of `size`
    /// (stored orientation), for `crop` of the frame turned to
    /// `orientation`. Returns the codes' buffer, laid out as `Layout`; its
    /// flags word is cleared here.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn dispatch_video(
        &self,
        state: &crate::State,
        encoder: &mut wgpu::CommandEncoder,
        planes: [&wgpu::Buffer; 3],
        size: Size,
        color: &PixelColor,
        orientation: Orientation,
        unfused: bool,
        target: &VideoTarget,
        crop: Rect,
    ) -> Result<(wgpu::Buffer, Layout)> {
        let output = orientation.output_size(size);
        crop.validate(output)?;
        let pipelines = self.video.get_or_init(|| Pipelines::new(&self.device));
        let layout = Layout::new(crop, target);
        let limits = &self.limits;
        ensure!(
            layout.bytes() <= u64::from(limits.max_storage_buffer_binding_size),
            "video output exceeds a binding"
        );
        let units = (layout.height * layout.c_words) as u64;
        let count = units.div_ceil(256) as u32;
        let gx = count.min(limits.max_compute_workgroups_per_dimension);
        let gy = count.div_ceil(gx);
        ensure!(
            gy <= limits.max_compute_workgroups_per_dimension,
            "video output dispatch exceeds device limit"
        );
        let transform = target.transform();
        let cube = transform.cube.as_ref();
        let (lut_min, lut_scale, lut_size) = cube.map_or(([0.; 3], [0.; 3], 0), |cube| {
            (cube.domain().0, cube.scale(), cube.size() as u32)
        });
        let row3 = |r: [f32; 3]| [r[0], r[1], r[2], 0.];
        let cb = (layout.height * layout.y_words) as u32;
        let params = Params {
            units: units as u32,
            groups_x: gx,
            unfused: unfused.into(),
            exact: 1,
            gains: row3(color.gains),
            matrix: color.matrix.map(row3),
            source: [
                orientation.0.into(),
                size.width as u32,
                size.height as u32,
                0,
            ],
            crop: [crop.x, crop.y, crop.width, crop.height].map(|v| v as u32),
            layout: [
                target.is444().into(),
                layout.y_words as u32,
                layout.c_words as u32,
                output.width as u32,
            ],
            offsets: [
                cb,
                cb + (layout.height * layout.c_words) as u32,
                lut_size,
                0,
            ],
            lut_min: row3(lut_min),
            lut_scale: row3(lut_scale),
            rows: target.rows(),
            limits: target.limits(),
        };
        let uniform = self.workspace_upload(
            state,
            "video output parameters",
            bytemuck::bytes_of(&params),
            wgpu::BufferUsages::UNIFORM,
        );
        let curve = self.workspace_upload(
            state,
            "video curve table",
            bytemuck::cast_slice(transform.curve.as_slice()),
            wgpu::BufferUsages::STORAGE,
        );
        let lut = self.workspace_upload(
            state,
            "video LUT",
            match cube {
                Some(cube) => bytemuck::cast_slice(cube.table()),
                None => &[0; 4],
            },
            wgpu::BufferUsages::STORAGE,
        );
        let codes = self.workspace_buffer(
            state,
            "video codes",
            layout.bytes(),
            wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_SRC
                | wgpu::BufferUsages::COPY_DST,
        );
        let bindings = gpu::group(
            self,
            state,
            &pipelines.layout,
            "video output",
            &[
                planes[0], planes[1], planes[2], &codes, &uniform, &curve, &lut,
            ],
        );
        encoder.clear_buffer(&codes, 0, Some(4));
        let stage = self.profile_stage_started(state, encoder, || "output/video".into());
        gpu::dispatch(
            encoder,
            "video output",
            &pipelines.convert,
            &bindings,
            &[],
            [gx, gy],
        );
        self.profile_stage_finished(state, encoder, stage);
        Ok((codes, layout))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{State, VulkanBackend};
    use std::sync::Arc;
    use vkraw_core::color::output::Transform;
    use vkraw_core::{
        color::{
            cube::Cube,
            curve::{Curve, CurveTable},
        },
        develop::DevelopedPixels,
        image::{HalfRgbImage, Linear, Plane, RgbImage},
        prores::{
            ColorTags, FrameRate,
            encode::{Profile, Settings, convert},
        },
    };

    fn test_gpu() -> Option<VulkanBackend> {
        match VulkanBackend::new() {
            Ok(g) => Some(g.with_memory_limit(1 << 30).unwrap()),
            Err(e) => {
                assert!(std::env::var_os("VKRAW_REQUIRE_VULKAN").is_none(), "{e:#}");
                None
            }
        }
    }
    /// The video epilogue alone over `planes` of `size`.
    #[allow(clippy::too_many_arguments)]
    fn video_on_device(
        gpu: &VulkanBackend,
        planes: &[Vec<f32>; 3],
        size: Size,
        color: &PixelColor,
        orientation: Orientation,
        target: &VideoTarget,
        crop: Rect,
    ) -> (u32, VideoPlanes) {
        let buffers = planes.each_ref().map(|data| {
            let buffer = gpu.device.create_buffer(&wgpu::BufferDescriptor {
                label: None,
                size: (data.len() * 4) as u64,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            gpu.queue
                .write_buffer(&buffer, 0, bytemuck::cast_slice(data));
            buffer
        });
        let guard = gpu.lock_state("test");
        let state: &State = &guard;
        state.borrow_mut().open_test_frame();
        let mut encoder = gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
        let (codes, layout) = gpu
            .dispatch_video(
                state,
                &mut encoder,
                buffers.each_ref(),
                size,
                color,
                orientation,
                true,
                target,
                crop,
            )
            .unwrap();
        let bytes = layout.bytes();
        let readback = gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: bytes,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        encoder.copy_buffer_to_buffer(&codes, 0, &readback, 0, bytes);
        let submission = gpu.queue.submit([encoder.finish()]);
        readback
            .slice(..)
            .map_async(wgpu::MapMode::Read, |r| r.unwrap());
        gpu.device
            .poll(wgpu::PollType::Wait {
                submission_index: Some(submission),
                timeout: None,
            })
            .unwrap();
        let mapped = readback.slice(..).get_mapped_range();
        layout.copy_out(&mapped)
    }
    /// What today's movie route codes: the planes coloured as the host
    /// colours them, turned, rounded to binary16, then converted.
    fn on_host(
        planes: &[Vec<f32>; 3],
        size: Size,
        color: Option<&PixelColor>,
        orientation: Orientation,
        target: &VideoTarget,
        crop: Rect,
    ) -> VideoPlanes {
        let turned = planes.each_ref().map(|plane| {
            Plane::from_fn_oriented(size, orientation, |x, y| plane[y * size.width + x])
        });
        let mut rgb = RgbImage::<Linear>::from_planes(turned).unwrap();
        if let Some(color) = color {
            color.apply(&mut rgb).unwrap();
        }
        let half = DevelopedPixels::RgbHalf(HalfRgbImage::from_rgb(&rgb));
        convert(&half, crop, target).unwrap()
    }
    /// Every code within one of the host's, and nearly all equal.
    fn assert_close(device: &VideoPlanes, host: &VideoPlanes, what: &str) -> usize {
        assert_eq!(
            (device.width, device.height),
            (host.width, host.height),
            "{what}"
        );
        let mut differ = 0;
        for (p, (d, h)) in device.planes.iter().zip(&host.planes).enumerate() {
            assert_eq!(d.len(), h.len(), "{what} plane {p}");
            let codes = |b: &[u8]| -> Vec<u16> {
                b.as_chunks::<2>()
                    .0
                    .iter()
                    .map(|b| u16::from_le_bytes(*b))
                    .collect()
            };
            for (i, (d, h)) in codes(d).into_iter().zip(codes(h)).enumerate() {
                assert!(
                    d.abs_diff(h) <= 1,
                    "{what} plane {p} sample {i}: {d} vs {h}"
                );
                differ += usize::from(d != h);
            }
        }
        differ
    }
    fn settings(profile: Profile, matrix: u8) -> Settings {
        Settings {
            profile,
            rate: FrameRate::new(24, 1).unwrap(),
            tags: ColorTags {
                primaries: 1,
                transfer: 1,
                matrix,
            },
            pixel_aspect: vkraw_core::image::PixelAspect::Auto,
            framing: vkraw_core::framing::Framing::default(),
            capture_time: false,
        }
    }
    /// A smooth nonlinear 17-point cube over a domain beyond 0..1.
    fn cube() -> Cube {
        let n = 17;
        let mut text =
            format!("LUT_3D_SIZE {n}\nDOMAIN_MIN -0.1 -0.1 -0.1\nDOMAIN_MAX 1.2 1.2 1.2\n");
        for i in 0..n * n * n {
            let [r, g, b] = [i % n, i / n % n, i / (n * n)].map(|v| v as f32 / (n - 1) as f32);
            let v = [
                0.8 * r * r + 0.2 * g,
                (g + 0.3 * b).sqrt() * 0.9,
                0.5 * b + 0.25 * (r * 6.).sin() + 0.25,
            ];
            text += &format!("{} {} {}\n", v[0], v[1], v[2]);
        }
        Cube::parse(&text).unwrap()
    }

    /// The kernel against the host route for every orientation, an odd
    /// crop and the whole frame, 4:2:2 and 4:4:4, both matrices, with and
    /// without a LUT; samples include negatives, values beyond one and
    /// beyond binary16, binary16 subnormals, infinities and NaN.
    #[test]
    fn video_codes_match_the_host_conversion_of_the_half_readback() {
        let Some(gpu) = test_gpu() else { return };
        let size = Size::new(37, 11).unwrap();
        // Nonfinite colour is refused, by the test below.
        let special = [7e4, -7e4, 65510., 3e-6, -2e-7, 0., -0.];
        let planes: [Vec<f32>; 3] = std::array::from_fn(|c| {
            (0..size.pixels())
                .map(|i| match i % 41 {
                    k if k < special.len() && c == i % 3 => special[k],
                    _ => {
                        let (x, y) = ((i % size.width) as f32, (i / size.width) as f32);
                        (x * 0.07 - 0.3 + y * 0.11 * (c + 1) as f32).powi(3) * 0.4
                    }
                })
                .collect()
        });
        // Host colour refuses samples beyond f32 after the matrix; keep
        // these within binary16.
        let finite: [Vec<f32>; 3] = planes.each_ref().map(|p| {
            p.iter()
                .map(|&v| if v.abs() < 6e4 { v } else { 0.5 })
                .collect()
        });
        let identity = PixelColor::new([1.; 3], [[1., 0., 0.], [0., 1., 0.], [0., 0., 1.]]);
        let graded = PixelColor::new(
            [1.7, 1., 1.3],
            [[1.2, -0.15, -0.05], [-0.1, 1.15, -0.05], [0.02, -0.2, 1.18]],
        );
        let (mut samples, mut differ) = (0, 0);
        for (profile, matrix) in [(Profile::Hq, 1), (Profile::P4444, 9)] {
            let settings = settings(profile, matrix);
            for cube in [None, Some(cube())] {
                let transform = Arc::new(Transform {
                    curve: CurveTable::new(Curve::LogC3),
                    cube,
                });
                let target = VideoTarget::new(transform, &settings);
                for exif in 1..=8 {
                    let orientation = Orientation(exif);
                    let output = orientation.output_size(size);
                    let odd = Rect {
                        x: 3,
                        y: 2,
                        width: output.width - 6,
                        height: output.height - 3,
                    };
                    for crop in [Rect::full(output), odd] {
                        for (planes, device_color, host_color) in [
                            (&planes, &identity, None),
                            (&finite, &graded, Some(&graded)),
                        ] {
                            let what = format!(
                                "{profile:?} matrix {matrix} lut {} orientation {exif} crop {crop:?} colour {}",
                                target.transform().cube.is_some(),
                                host_color.is_some()
                            );
                            let (flags, device) = video_on_device(
                                &gpu,
                                planes,
                                size,
                                device_color,
                                orientation,
                                &target,
                                crop,
                            );
                            assert_eq!(flags, 0, "{what}");
                            let host =
                                on_host(planes, size, host_color, orientation, &target, crop);
                            differ += assert_close(&device, &host, &what);
                            samples += host.planes.iter().map(|p| p.len() / 2).sum::<usize>();
                        }
                    }
                }
            }
        }
        eprintln!("{differ} of {samples} codes differ by one");
        assert!(
            differ * 1000 <= samples,
            "{differ} of {samples} codes differ"
        );
    }

    /// A whole develop on the fused demosaic route asked for Video codes
    /// what the same develop asked for Half codes once the host converts
    /// it: today's movie route. Odd crops, a downsampling demosaic.
    #[test]
    fn a_fused_develop_returns_the_codes_of_its_half_readback() {
        use vkraw_core::{
            backend::{Output, VideoOutput},
            develop::{CropMode, DevelopOptions, develop_for_output},
            image::{BayerPattern, CfaImage},
            raw::RawFrame,
        };
        let Some(gpu) = test_gpu() else { return };
        let size = Size::new(245, 131).unwrap();
        let crop = Rect {
            x: 7,
            y: 4,
            width: 229,
            height: 119,
        };
        let frame = || RawFrame {
            mosaic: CfaImage::new(
                Plane::from_fn(size, |x, y| {
                    let (fx, fy) = (x as f32 / 245., y as f32 / 131.);
                    (0.02 + 0.9 * fx * fx + 0.3 * (fy * 9.).sin().abs())
                        * [0.8, 0.5, 0.35][BayerPattern::Rggb.channel(x, y)]
                }),
                BayerPattern::Rggb,
            )
            .unwrap(),
            crop,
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
        let (mut samples, mut differ) = (0, 0);
        for name in ["gdwi", "half"] {
            let options = DevelopOptions {
                algorithm: vkraw_core::algorithms::configure(
                    vkraw_core::algorithms::lookup(name).unwrap(),
                    &[],
                )
                .unwrap(),
                white_balance: vkraw_core::color::camera::WhiteBalance::Gains([2.1, 1., 1.6]),
                highlight: Arc::new(vkraw_core::highlight::OFF),
                crop: CropMode::Default,
                ..Default::default()
            };
            for (profile, matrix) in [(Profile::Hq, 1), (Profile::P4444Xq, 9)] {
                let target = Arc::new(VideoTarget::new(
                    Arc::new(Transform {
                        curve: CurveTable::new(Curve::LogC3),
                        cube: Some(cube()),
                    }),
                    &settings(profile, matrix),
                ));
                let half = develop_for_output(frame(), &options, &gpu, Output::Half).unwrap();
                assert!(
                    matches!(half.pixels, DevelopedPixels::RgbHalf(_)),
                    "{name}: half readback"
                );
                let host = convert(&half.pixels, half.crop, &target).unwrap();
                let video = develop_for_output(
                    frame(),
                    &options,
                    &gpu,
                    Output::Video(VideoOutput {
                        target: target.clone(),
                        crop: None,
                    }),
                )
                .unwrap();
                assert_eq!(video.crop, half.crop, "{name}");
                let DevelopedPixels::Video(device) = &video.pixels else {
                    panic!("{name}: expected Y'CbCr codes")
                };
                let what = format!("{name} {profile:?}");
                differ += assert_close(device, &host, &what);
                samples += host.planes.iter().map(|p| p.len() / 2).sum::<usize>();
            }
        }
        eprintln!("{differ} of {samples} codes differ by one");
        assert!(
            differ * 1000 <= samples,
            "{differ} of {samples} codes differ"
        );
    }
    #[test]
    fn nonfinite_colour_is_flagged() {
        let Some(gpu) = test_gpu() else { return };
        let target = VideoTarget::new(
            Arc::new(Transform {
                curve: CurveTable::new(Curve::LogC3),
                cube: None,
            }),
            &settings(Profile::Hq, 1),
        );
        let size = Size::new(9, 3).unwrap();
        let identity = PixelColor::new([1.; 3], [[1., 0., 0.], [0., 1., 0.], [0., 0., 1.]]);
        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let mut planes: [Vec<f32>; 3] = std::array::from_fn(|_| vec![0.18; size.pixels()]);
            planes[1][13] = bad;
            let flags = |crop| {
                video_on_device(
                    &gpu,
                    &planes,
                    size,
                    &identity,
                    Orientation(1),
                    &target,
                    crop,
                )
                .0
            };
            assert_eq!(flags(Rect::full(size)), NONFINITE, "{bad}");
            // Outside the crop, it is never read.
            let crop = Rect {
                x: 0,
                y: 0,
                width: 9,
                height: 1,
            };
            assert_eq!(flags(crop), 0, "{bad}");
        }
    }
    #[test]
    fn the_layout_pads_rows_to_words_and_copies_them_out_tight() {
        let settings = settings(Profile::Hq, 1);
        let transform = Arc::new(Transform {
            curve: CurveTable::new(Curve::LogC3),
            cube: None,
        });
        let target = VideoTarget::new(transform, &settings);
        let crop = Rect {
            x: 1,
            y: 0,
            width: 5,
            height: 2,
        };
        let layout = Layout::new(crop, &target);
        assert_eq!(
            (layout.chroma_width, layout.y_words, layout.c_words),
            (3, 3, 2)
        );
        assert_eq!(layout.bytes(), (1 + 2 * (3 + 2 * 2)) * 4);
        let words: Vec<u32> = [7].into_iter().chain(0..2 * (3 + 4)).collect();
        let (flags, planes) = layout.copy_out(bytemuck::cast_slice(&words));
        assert_eq!(flags, 7);
        let codes = |b: &[u8]| -> Vec<u16> {
            b.as_chunks::<2>()
                .0
                .iter()
                .map(|b| u16::from_le_bytes(*b))
                .collect()
        };
        // Word w holds codes (w, 0): the padded high half of each row's last
        // word is dropped.
        assert_eq!(codes(&planes.planes[0]), [0, 0, 1, 0, 2, 3, 0, 4, 0, 5]);
        assert_eq!(codes(&planes.planes[1]), [6, 0, 7, 8, 0, 9]);
        assert_eq!(codes(&planes.planes[2]), [10, 0, 11, 12, 0, 13]);
    }
}
