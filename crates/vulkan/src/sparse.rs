//! The tiles of a parked mosaic, or of a deferred frame's parked RGB, a
//! highlight method reads
//! ([`vkraw_core::backend::ComputeBackend::try_gather_tiles`],
//! [`vkraw_core::backend::ComputeBackend::try_gather_rgb_tiles`]): one
//! submission marks the tiles holding a sample above its threshold and
//! reads back the bit mask; the host grows it; a second submission copies
//! only the grown tiles out. The parked block is claimed for each and
//! parked again, so the frame's develop still claims it.
use crate::{VulkanBackend, arena, gpu};
use anyhow::{Context, Result};
use std::time::Duration;
use vkraw_core::{
    backend::{HotTiles, Resident, RgbHotTiles},
    image::{Linear, Plane, RgbImage, Size},
    trace::Route,
};

/// A parked block the tile passes read: its tag, its bytes, the frame's
/// size and tiles, its planes (1 for a mosaic, 3 for RGB) from `offset`
/// words on, and the thresholds (a mosaic's by 2×2 phase, RGB's by plane).
struct Source {
    tag: arena::Tag,
    bytes: u64,
    size: Size,
    tile: usize,
    planes: u32,
    offset: u32,
    thresholds: [f32; 4],
}

const OWNER: &str = "highlight tiles";
const WORKGROUP: u32 = 256;

pub(crate) struct Pipelines {
    layout: wgpu::BindGroupLayout,
    mark: wgpu::ComputePipeline,
    gather: wgpu::ComputePipeline,
}
impl Pipelines {
    fn new(device: &wgpu::Device) -> Self {
        use gpu::Binding::{Read, Uniform, Write};
        let layout = gpu::layout(device, "tiles", &[Read, Write, Read, Write, Uniform]);
        let [mark, gather] = gpu::pipelines(
            device,
            &layout,
            "tiles",
            include_str!("tiles.wgsl"),
            ["mark", "gather"],
        );
        Self {
            layout,
            mark,
            gather,
        }
    }
}

impl VulkanBackend {
    /// [`vkraw_core::backend::ComputeBackend::try_gather_tiles`]: None when
    /// the parked mosaic is gone (claimed elsewhere or evicted) or a buffer
    /// exceeds the device's limits.
    pub(crate) fn gpu_gather_tiles(
        &self,
        resident: &Resident,
        tiles: &HotTiles,
        route: &mut Route,
    ) -> Result<Option<Plane>> {
        let size = tiles.size;
        let (width, height, tile) = (size.width, size.height, tiles.tile);
        let grid = (width.div_ceil(tile), height.div_ceil(tile));
        let count = grid.0 * grid.1;
        let mask_bytes = (count.div_ceil(32) * 4) as u64;
        let plane = size.pixels() as u64 * 4;
        let source = Source {
            tag: crate::resident::tag(resident.frame(), plane, true),
            bytes: plane,
            size,
            tile,
            planes: 1,
            offset: 0,
            thresholds: tiles.thresholds,
        };
        let Some(mask) = self.tiles_pass(&source, None, mask_bytes, route)? else {
            return Ok(None);
        };
        let mask: Vec<u32> = bytemuck::cast_slice(&mask).to_vec();
        let list = vkraw_core::backend::grown_tiles(&mask, grid, tiles.grow);
        let mut samples = vec![0f32; size.pixels()];
        if !list.is_empty() {
            let bytes = (list.len() * tile * tile * 4) as u64;
            let Some(gathered) = self.tiles_pass(&source, Some(&list), bytes, route)? else {
                return Ok(None);
            };
            let gathered: &[f32] = bytemuck::cast_slice(&gathered);
            for (k, &t) in list.iter().enumerate() {
                let (tx, ty) = (t as usize % grid.0, t as usize / grid.0);
                let source = &gathered[k * tile * tile..(k + 1) * tile * tile];
                for ly in 0..tile {
                    let y = ty * tile + ly;
                    if y >= height {
                        break;
                    }
                    let x0 = tx * tile;
                    let n = tile.min(width - x0);
                    samples[y * width + x0..y * width + x0 + n]
                        .copy_from_slice(&source[ly * tile..ly * tile + n]);
                }
            }
        }
        Plane::new(size, samples).map(Some)
    }

    /// [`vkraw_core::backend::ComputeBackend::try_gather_rgb_tiles`]: the
    /// three planes of each listed tile, the rest zero; None when the
    /// parked RGB is gone or a buffer exceeds the device's limits.
    pub(crate) fn gpu_gather_rgb_tiles(
        &self,
        resident: &Resident,
        tiles: &RgbHotTiles,
        route: &mut Route,
    ) -> Result<Option<RgbImage<Linear>>> {
        let size = tiles.size;
        let (width, height, tile) = (size.width, size.height, tiles.tile);
        let grid = tiles.grid();
        let mask_bytes = ((grid.0 * grid.1).div_ceil(32) * 4) as u64;
        let block = crate::output::oriented_bytes(size);
        let [r, g, b] = tiles.thresholds;
        let source = Source {
            tag: crate::resident::rgb_tag(resident.frame(), block),
            bytes: block,
            size,
            tile,
            planes: 3,
            // Past the turn's flags word.
            offset: 1,
            thresholds: [r, g, b, f32::INFINITY],
        };
        let Some(mask) = self.tiles_pass(&source, None, mask_bytes, route)? else {
            return Ok(None);
        };
        let mask: Vec<u32> = bytemuck::cast_slice(&mask).to_vec();
        let list = vkraw_core::backend::grown_tiles(&mask, grid, tiles.grow);
        let mut planes = [0; 3].map(|_| vec![0f32; size.pixels()]);
        if !list.is_empty() {
            let area = tile * tile;
            let bytes = (3 * list.len() * area * 4) as u64;
            let Some(gathered) = self.tiles_pass(&source, Some(&list), bytes, route)? else {
                return Ok(None);
            };
            let gathered: &[f32] = bytemuck::cast_slice(&gathered);
            for (c, samples) in planes.iter_mut().enumerate() {
                let gathered = &gathered[c * list.len() * area..(c + 1) * list.len() * area];
                for (k, &t) in list.iter().enumerate() {
                    let (tx, ty) = (t as usize % grid.0, t as usize / grid.0);
                    let source = &gathered[k * area..(k + 1) * area];
                    let x0 = tx * tile;
                    let n = tile.min(width - x0);
                    for ly in 0..tile.min(height - ty * tile) {
                        let y = ty * tile + ly;
                        samples[y * width + x0..y * width + x0 + n]
                            .copy_from_slice(&source[ly * tile..ly * tile + n]);
                    }
                }
            }
        }
        let [r, g, b] = planes.map(|samples| Plane::new(size, samples));
        RgbImage::from_planes([r?, g?, b?]).map(Some)
    }

    /// One pass over the parked mosaic: with no `list`, the tile mask; with
    /// one, the listed tiles. Returns the `bytes` read back, or None when
    /// the parked mosaic cannot be claimed or a buffer exceeds a limit.
    fn tiles_pass(
        &self,
        source: &Source,
        list: Option<&[u32]>,
        bytes: u64,
        route: &mut Route,
    ) -> Result<Option<Vec<u8>>> {
        use wgpu::BufferUsages as U;
        let size = source.size;
        let plane = source.bytes;
        let limits = &self.limits;
        let binding = u64::from(limits.max_storage_buffer_binding_size).min(limits.max_buffer_size);
        let list_bytes = list.map_or(4, |l| (l.len() * 4) as u64);
        if [plane, bytes, list_bytes].iter().any(|&b| b > binding) {
            return Ok(None);
        }
        let tag = source.tag;
        let guard = self.lock_state(OWNER);
        let state: &crate::State = &guard;
        let mut frame = crate::profile::Frame::new(self, route.timing, 0);
        frame.lock_wait(guard.wait());
        let mut lease = self.open_lease(state, OWNER, plane + 2 * bytes + list_bytes + 64)?;
        let claimed = state
            .borrow_mut()
            .arena
            .claim(&mut lease, tag, U::STORAGE | U::COPY_SRC);
        let Some(mosaic) = claimed else {
            self.restore_lease(state, lease, None);
            self.publish(state);
            return Ok(None);
        };
        frame.profile.claim_bytes += plane as usize;
        let mut buffer = |label, bytes: u64, usage| {
            state
                .borrow_mut()
                .arena
                .buffer(&mut lease, label, bytes.max(4), usage)
        };
        let out = buffer(
            "highlight tiles out",
            bytes,
            U::STORAGE | U::COPY_SRC | U::COPY_DST,
        );
        let listed = buffer("highlight tiles list", list_bytes, U::STORAGE | U::COPY_DST);
        let readback = buffer("highlight tiles readback", bytes, U::COPY_DST | U::MAP_READ);
        let items = source.planes as usize
            * match list {
                None => size.pixels(),
                Some(l) => l.len() * source.tile * source.tile,
            };
        let items = u32::try_from(items)?;
        let groups = items.div_ceil(WORKGROUP).max(1);
        let gx = groups.min(limits.max_compute_workgroups_per_dimension);
        let gy = groups.div_ceil(gx);
        let mut words: [u32; 12] = [
            u32::try_from(size.width)?,
            u32::try_from(size.height)?,
            u32::try_from(source.tile)?,
            u32::try_from(size.width.div_ceil(source.tile))?,
            u32::try_from(list.map_or(0, <[u32]>::len))?,
            gx * WORKGROUP,
            source.planes,
            source.offset,
            0,
            0,
            0,
            0,
        ];
        for (w, t) in words[8..].iter_mut().zip(source.thresholds) {
            *w = t.to_bits();
        }
        let uniform = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("highlight tiles parameters"),
            size: 48,
            usage: U::UNIFORM | U::COPY_DST,
            mapped_at_creation: false,
        });
        self.queue
            .write_buffer(&uniform, 0, bytemuck::cast_slice(&words));
        if let Some(list) = list {
            self.queue
                .write_buffer(&listed, 0, bytemuck::cast_slice(list));
        }
        let pipelines = self.sparse.get_or_init(|| Pipelines::new(&self.device));
        let bindings = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("highlight tiles"),
            layout: &pipelines.layout,
            entries: &[
                (0, &mosaic),
                (1, &out),
                (2, &listed),
                (3, &out),
                (4, &uniform),
            ]
            .map(|(binding, buffer)| wgpu::BindGroupEntry {
                binding,
                resource: buffer.as_entire_binding(),
            }),
        });
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some(OWNER) });
        let pipeline = match list {
            None => {
                encoder.clear_buffer(&out, 0, None);
                &pipelines.mark
            }
            Some(_) => &pipelines.gather,
        };
        gpu::dispatch(&mut encoder, OWNER, pipeline, &bindings, &[], [gx, gy]);
        encoder.copy_buffer_to_buffer(&out, 0, &readback, 0, bytes.max(4));
        let submission = self.queue.submit([encoder.finish()]);
        let (tx, mapped) = std::sync::mpsc::sync_channel(1);
        readback
            .slice(..bytes.max(4))
            .map_async(wgpu::MapMode::Read, move |result| {
                let _ = tx.send(result);
            });
        let waited = (|| -> Result<Vec<u8>> {
            self.device.poll(wgpu::PollType::Wait {
                submission_index: Some(submission),
                timeout: Some(Duration::from_secs(60)),
            })?;
            mapped
                .recv_timeout(Duration::from_secs(1))
                .context("highlight tiles readback timeout")??;
            let data = readback.slice(..bytes).get_mapped_range().to_vec();
            readback.unmap();
            Ok(data)
        })();
        // The mosaic as it was parked, for the next claim.
        let parked = waited.is_ok().then_some((&mosaic, tag));
        self.restore_lease(state, lease, parked);
        self.publish(state);
        let data = waited?;
        route.gpu = Some(frame.detail());
        route.ran_on_gpu();
        Ok(Some(data))
    }
}
