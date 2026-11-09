//! Clip frames decoded and developed on the GPU in one submission
//! ([`vkraw_core::backend::ComputeBackend::try_develop_deferred`]): a
//! decoder's adapter records its decode into buffers of the frame's lease
//! (Blackmagic RAW: [`crate::braw`], normalized in place by a kernel as the
//! host normalizes them; ProRes RAW at a decoder downscale level:
//! [`crate::prores_raw`], looked up in a table of the host's values), and [`VulkanBackend::read_rgb`]'s tail (lateral
//! CA with a known solve, colour, orientation and half rounding) follows, so
//! only the output is read back.
//!
//! The host normalizes with an f32 division, which GPUs do not round
//! correctly (Vulkan allows 2.5 ulp), so the output equals the host develop's
//! to that precision rather than bit for bit.
use crate::{VulkanBackend, arena::Request, gpu, lateral_ca, output};
use anyhow::Result;
use vkraw_core::{
    backend::{DecodeJob, GpuDeveloped, Output},
    color::processing::PixelColor,
    image::{Orientation, Size},
    lateral_ca::Correction,
    postfilter::{PostFilter, RgbPostFilter},
    trace::Route,
    transfer::BuiltinTransfer,
};

/// Bytes of the tail's parameter blocks beyond those
/// [`lateral_ca::device_bytes`] counts: the output stage's and the
/// normalization's.
const PARAMETERS: u64 = 512;
const WORKGROUP: u32 = 256;

pub(crate) struct Pipelines {
    layout: wgpu::BindGroupLayout,
    normalize: wgpu::ComputePipeline,
}
impl Pipelines {
    fn new(device: &wgpu::Device) -> Self {
        use gpu::Binding::{Uniform, Write};
        let layout = gpu::layout(device, "decoded", &[Write, Uniform]);
        let [normalize] = gpu::pipelines(
            device,
            &layout,
            "decoded",
            include_str!("decoded.wgsl"),
            ["normalize"],
        );
        Self { layout, normalize }
    }
}

/// The post-filter of a deferred develop as the device runs it: the filter
/// and the built-in curve of its transfer. None (outer) when the transfer
/// has no device program, so the frame develops on the host.
pub(crate) fn device_post(
    post: Option<RgbPostFilter>,
) -> Option<Option<(PostFilter, BuiltinTransfer)>> {
    match post {
        None => Some(None),
        Some(post) => Some(Some((post.filter, post.transfer.builtin()?))),
    }
}

/// Bytes the tail of a deferred develop of a frame of `size`, whose f32
/// planes are `plane` bytes each, takes after the decode: the post-filter's
/// scratch plane with `post`, the lateral CA correction's workspace with
/// `lateral`, then for half output the packed planes and their readback, or
/// the three f32 planes' readback, preceded when `turned` by the planes
/// turned to the output orientation.
pub(crate) fn tail_bytes(
    size: Size,
    plane: u64,
    half: bool,
    turned: bool,
    lateral: bool,
    post: bool,
) -> Option<u64> {
    let lateral = match lateral {
        true => u64::try_from(lateral_ca::device_bytes(size, false)?).ok()?,
        false => 0,
    };
    // The scratch plane, its taps and the transfer's dimensions.
    let post = match post {
        true => plane.checked_add(PARAMETERS)?,
        false => 0,
    };
    let output = match half {
        true => output::packed_bytes(size).checked_mul(2)?,
        false if turned => plane
            .checked_mul(3)?
            .checked_add(output::oriented_bytes(size))?,
        false => plane.checked_mul(3)?,
    };
    lateral
        .checked_add(post)?
        .checked_add(output)?
        .checked_add(PARAMETERS)
}

/// The larger [`tail_bytes`] of half and turned f32 output, for a budget
/// planned before the sample type and orientation are known.
pub(crate) fn largest_tail(size: Size, plane: u64, lateral: bool, post: bool) -> Option<u64> {
    let half = tail_bytes(size, plane, true, false, lateral, post)?;
    Some(half.max(tail_bytes(size, plane, false, true, lateral, post)?))
}

/// What a deferred develop asks of the tail: the output's orientation,
/// colour, sample type, lateral CA correction and post-filter.
pub(crate) struct Develop<'a> {
    pub orientation: Orientation,
    pub color: &'a PixelColor,
    pub output: Output,
    pub correction: Option<Correction>,
    /// The post-filter and the curve it runs in, right after the decode.
    pub post: Option<(PostFilter, BuiltinTransfer)>,
}
impl Develop<'_> {
    /// Whether the output is packed to half floats on the GPU: half output
    /// whose packed planes fit one binding; beyond it the host rounds, as
    /// for a demosaic.
    pub(crate) fn half(&self, size: Size, limits: &wgpu::Limits) -> bool {
        self.output.half_fallback()
            && output::packed_bytes(size)
                <= u64::from(limits.max_storage_buffer_binding_size).min(limits.max_buffer_size)
    }
    /// The movie target and the crop of the turned frame the GPU converts
    /// to Y'CbCr: video output whose codes fit one binding; beyond it the
    /// half pack and the host convert, as for a demosaic.
    pub(crate) fn video(
        &self,
        size: Size,
        limits: &wgpu::Limits,
    ) -> Option<(
        &vkraw_core::prores::encode::VideoTarget,
        vkraw_core::image::Rect,
    )> {
        let Output::Video(vkraw_core::backend::VideoOutput { target, crop }) = &self.output else {
            return None;
        };
        let crop = crop.unwrap_or(vkraw_core::image::Rect::full(
            self.orientation.output_size(size),
        ));
        crate::video::fits(target, crop, limits).then_some((&**target, crop))
    }
    /// [`tail_bytes`] of this develop for planes of `size`, `plane` bytes
    /// each.
    /// None also when f32 output to turn exceeds one binding: the turned
    /// planes share one buffer, so such a frame develops on the host.
    pub(crate) fn tail_bytes(&self, size: Size, plane: u64, limits: &wgpu::Limits) -> Option<u64> {
        if let Some((target, crop)) = self.video(size, limits) {
            let lateral = match self.correction {
                Some(_) => u64::try_from(lateral_ca::device_bytes(size, false)?).ok()?,
                None => 0,
            };
            let post = match self.post {
                Some(_) => plane.checked_add(PARAMETERS)?,
                None => 0,
            };
            // The codes and their readback, and the tables.
            let codes = crate::video::Layout::new(crop, target).bytes();
            return lateral
                .checked_add(post)?
                .checked_add(codes.checked_mul(2)?)?
                .checked_add(crate::video::table_bytes(target))?
                .checked_add(PARAMETERS);
        }
        let half = self.half(size, limits);
        let turned = self.orientation != Orientation::IDENTITY;
        let binding = u64::from(limits.max_storage_buffer_binding_size).min(limits.max_buffer_size);
        if turned && !half && output::oriented_bytes(size) > binding {
            return None;
        }
        tail_bytes(
            size,
            plane,
            half,
            turned,
            self.correction.is_some(),
            self.post.is_some(),
        )
    }
}

/// What a decoder's adapter recorded before the tail: which of its buffers
/// hold the red, green and blue planes, normalized as the host normalizes
/// them, the bytes it uploaded and the tiles its decode skipped.
pub(crate) struct Recorded {
    pub planes: [usize; 3],
    pub uploaded: usize,
    pub skipped_tiles: usize,
}

impl VulkanBackend {
    /// One deferred develop under `owner`'s lease of `budget` bytes: the
    /// buffers of `requests` taken through the lease, `record` recording
    /// the decoder's work into them, then the tail on the planes it names
    /// (each of `size`, `plane` bytes), in one submission; only the output
    /// is read back, waited for and copied without the GPU lock. f32
    /// output is turned to the orientation on the GPU too.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn run_deferred(
        &self,
        owner: &'static str,
        requests: &[Request],
        budget: u64,
        (size, plane): (Size, u64),
        develop: Develop<'_>,
        record: impl FnOnce(
            &crate::State,
            &mut wgpu::CommandEncoder,
            &[wgpu::Buffer],
        ) -> Result<Recorded>,
        route: &mut Route,
    ) -> Result<GpuDeveloped> {
        use crate::{Epilogue, Tail};
        use std::time::Instant;
        let half = develop.half(size, &self.limits);
        let lateral = develop
            .correction
            .clone()
            .map(|correction| -> Result<_> {
                Ok(lateral_ca::Lateral {
                    rect: vkraw_core::lateral_ca::analysis(correction.area, size)?,
                    correction,
                    native_log: false,
                })
            })
            .transpose()?;
        let guard = self.lock_state(owner);
        let state: &crate::State = &guard;
        let mut frame =
            crate::profile::Frame::new(self, route.timing, crate::profile::QUERY_CAPACITY);
        frame.lock_wait(guard.wait());
        let lease = self.open_lease(state, owner, budget)?;
        frame.profile.processed_pixels = size.pixels();
        {
            // The tail's helpers take their buffers through the frame's
            // lease and add to its record, as in a demosaic.
            let mut held = state.borrow_mut();
            held.frame = Some(lease);
            held.profile = Some(frame);
        }
        // Admission cannot prevent another process consuming VRAM between the
        // check and the allocation: balance both scopes on every return path.
        self.device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
        self.device.push_error_scope(wgpu::ErrorFilter::Validation);
        let recorded = (|| -> Result<(crate::Readback, usize)> {
            let recording = Instant::now();
            let buffers: Vec<wgpu::Buffer> = requests
                .iter()
                .map(|r| self.workspace_buffer(state, r.label, r.bytes, r.usage))
                .collect();
            let mut encoder = self
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some(owner) });
            self.begin_profiled_encoder(state, &mut encoder);
            let stage = self.profile_stage_started(state, &mut encoder, || owner.into());
            let Recorded {
                planes,
                uploaded,
                skipped_tiles,
            } = record(state, &mut encoder, &buffers)?;
            self.profile_stage_finished(state, &mut encoder, stage);
            self.profile(state, |frame| frame.uploaded(recording, uploaded));
            let planes = planes.map(|i| &buffers[i]);
            if let Some((filter, curve)) = develop.post {
                self.filter_linear(state, &mut encoder, planes, size, plane, filter, curve);
            }
            let tail = Tail {
                transfer: None,
                post: None,
                lateral,
                mosaic: None,
                resident: None,
                orientation: develop.orientation,
                // As close to the host's develop as the decode allows.
                epilogue: match develop.video(size, &self.limits) {
                    Some((target, crop)) => Epilogue::Video {
                        color: develop.color,
                        unfused: true,
                        target,
                        crop,
                    },
                    None => Epilogue::Color {
                        color: develop.color,
                        half,
                        unfused: true,
                        keep: develop.output == Output::Gpu,
                    },
                },
            };
            let readback = self.read_rgb(state, encoder, planes, size, plane, tail)?;
            Ok((readback, skipped_tiles))
        })();
        let validation = pollster::block_on(self.device.pop_error_scope());
        let allocation = pollster::block_on(self.device.pop_error_scope());
        let recorded = match allocation.or(validation) {
            Some(error) => Err(anyhow::Error::new(error).context(owner)),
            None => recorded,
        };
        let lease = state.borrow_mut().frame.take();
        // Invariant: put in place above, before the recording.
        let mut frame = state
            .borrow_mut()
            .profile
            .take()
            .expect("the frame's record is in place");
        let ((readback, skipped_tiles), lease) = match (recorded, lease) {
            (Ok(recorded), Some(lease)) => (recorded, lease),
            (recorded, lease) => {
                let error = recorded
                    .err()
                    .unwrap_or_else(|| anyhow::anyhow!("GPU frame lease missing"));
                // A frame the decoder refuses fails before anything is
                // submitted, so its buffers are untouched; after any other
                // failure they are dropped.
                if let Some(lease) = lease {
                    if crate::classify(&error) == crate::Failure::Frame {
                        self.restore_lease(state, lease, None);
                    } else {
                        drop(lease);
                    }
                }
                self.publish(state);
                return Err(error);
            }
        };
        self.publish(state);
        drop(guard);
        let output = readback.finish(self, &mut frame);
        #[cfg(test)]
        let output = output.and_then(|output| self.hooks.fault().map(|()| output));
        let counts = lease.counts();
        let guard = self.lock_state(owner);
        frame.lock_wait(guard.wait());
        let state: &crate::State = &guard;
        if crate::keeps_buffers(&output) {
            self.restore_lease(state, lease, None);
        } else {
            drop(lease);
        }
        self.publish(state);
        if output.is_ok() {
            route.gpu = Some(frame.detail());
        }
        self.finish_profile(state, counts, frame);
        drop(guard);
        let developed = output?.developed()?;
        Ok(GpuDeveloped {
            developed,
            skipped_tiles,
        })
    }

    /// [`vkraw_core::backend::ComputeBackend::try_develop_deferred`] for
    /// each decoder this backend decodes.
    pub(crate) fn gpu_develop_deferred(
        &self,
        job: &DecodeJob,
        develop: Develop<'_>,
        route: &mut Route,
    ) -> Result<Option<GpuDeveloped>> {
        match job {
            DecodeJob::Braw {
                coefficients,
                scale,
                params,
                crop,
                black,
                white,
                ..
            } => self.develop_braw_deferred(
                coefficients,
                params,
                *crop,
                *scale,
                (*black, *white),
                develop,
                None,
                route,
            ),
            // A mosaic's develop parks it and gathers its tiles instead.
            DecodeJob::ProResRawMosaic { .. } => Ok(None),
            DecodeJob::ProResRawLevel {
                packet,
                scale,
                table,
                size,
                stride,
            } => self.develop_prores_raw_level(
                packet,
                *scale,
                table,
                (*size, *stride),
                develop,
                route,
            ),
        }
    }

    /// The GPU bytes a deferred develop of `job` to planes of `size` leases,
    /// at most: as its develop plans them, with the larger tail. None when
    /// the job is not developed this way or does not fit.
    pub(crate) fn deferred_budget(
        &self,
        job: &DecodeJob,
        size: Size,
        lateral: bool,
        post: bool,
    ) -> Option<u64> {
        match job {
            DecodeJob::Braw {
                coefficients,
                scale,
                params,
                crop,
                ..
            } => {
                let tail = largest_tail(size, braw_rs::gpu::rgb_plane_bytes(*crop), lateral, post)?;
                self.braw_deferred_budget(coefficients, params, *crop, *scale, tail)
            }
            DecodeJob::ProResRawMosaic { .. } => None,
            DecodeJob::ProResRawLevel {
                packet,
                scale,
                size,
                ..
            } => {
                let header = proresraw_rs::parse_header(packet).ok()?;
                let tail = largest_tail(*size, size.pixels() as u64 * 4, lateral, post)?;
                self.prores_level_plan(&header, packet.len(), *scale, *size, tail)
                    .map(|(_, budget)| budget)
            }
        }
    }

    /// Record the post-filter of linear `planes` of `size`, `bytes` each, in
    /// `curve`: encode, filter, decode, as the host's
    /// [`RgbPostFilter::apply`].
    #[allow(clippy::too_many_arguments)]
    fn filter_linear(
        &self,
        state: &crate::State,
        encoder: &mut wgpu::CommandEncoder,
        planes: [&wgpu::Buffer; 3],
        size: Size,
        bytes: u64,
        filter: PostFilter,
        curve: BuiltinTransfer,
    ) {
        let transfer = (curve != BuiltinTransfer::Linear).then(|| crate::transfer::Frame {
            curve,
            parameters: self.workspace_upload(
                state,
                "post-filter transfer dimensions",
                bytemuck::cast_slice(&[size.width as u32, size.height as u32, 0u32, 0u32]),
                wgpu::BufferUsages::UNIFORM,
            ),
        });
        for plane in planes {
            self.forward_transfer(state, encoder, plane, size, transfer.as_ref());
        }
        self.dispatch_post_filter(state, encoder, planes, size, bytes, filter);
        if let Some(transfer) = &transfer {
            for plane in planes {
                self.dispatch_transfer(state, encoder, plane, transfer, size, true);
            }
        }
    }
    /// Record the normalization of `planes`, each of `pixels` samples, to
    /// `(v − black) / (white − black)` into `encoder`.
    pub(crate) fn dispatch_normalize(
        &self,
        state: &crate::State,
        encoder: &mut wgpu::CommandEncoder,
        planes: [&wgpu::Buffer; 3],
        pixels: usize,
        (black, white): (f32, f32),
    ) -> Result<()> {
        let count = u32::try_from(pixels)?;
        let range = white - black;
        anyhow::ensure!(
            range.is_finite() && range > 0. && white > 0.,
            "invalid normalization scale"
        );
        if black == 0. && range == 1. {
            return Ok(());
        }
        let groups = count.div_ceil(WORKGROUP);
        let gx = groups.min(self.limits.max_compute_workgroups_per_dimension);
        let gy = groups.div_ceil(gx);
        let parameters = self.workspace_upload(
            state,
            "normalize parameters",
            bytemuck::cast_slice(&[count, gx * WORKGROUP, black.to_bits(), range.to_bits()]),
            wgpu::BufferUsages::UNIFORM,
        );
        let pipelines = self.decoded.get_or_init(|| Pipelines::new(&self.device));
        for plane in planes {
            let bindings = gpu::group(
                self,
                state,
                &pipelines.layout,
                "normalize",
                &[plane, &parameters],
            );
            gpu::dispatch(
                encoder,
                "normalize",
                &pipelines.normalize,
                &bindings,
                &[],
                [gx, gy],
            );
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use vkraw_core::color::processing::PixelColor;

    /// F32 output to turn needs its three planes in one binding; beyond it
    /// the develop is declined for the host, while half and stored-orientation
    /// output are planned as before.
    #[test]
    fn turned_float_output_beyond_one_binding_is_declined() {
        let size = Size::new(64, 32).unwrap();
        let plane = size.pixels() as u64 * 4;
        let limits = wgpu::Limits {
            // One plane fits, three do not.
            max_storage_buffer_binding_size: 2 * plane as u32,
            ..Default::default()
        };
        let color = PixelColor {
            gains: [1.; 3],
            matrix: [[1., 0., 0.], [0., 1., 0.], [0., 0., 1.]],
        };
        let develop = |orientation, output| Develop {
            orientation,
            color: &color,
            output,
            correction: None,
            post: None,
        };
        let turned = Orientation(6);
        assert_eq!(
            develop(turned, Output::Float).tail_bytes(size, plane, &limits),
            None
        );
        assert!(
            develop(Orientation::IDENTITY, Output::Float)
                .tail_bytes(size, plane, &limits)
                .is_some()
        );
        assert!(
            develop(turned, Output::Half)
                .tail_bytes(size, plane, &limits)
                .is_some()
        );
    }
}
