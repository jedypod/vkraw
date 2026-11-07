//! The tiles of a parked mosaic a highlight method reads
//! ([`vkraw_core::backend::ComputeBackend::try_gather_tiles`]): one
//! submission marks the tiles holding a sample above its phase's threshold
//! and reads back the bit mask; the host grows it; a second submission
//! copies only the grown tiles out. The parked mosaic is claimed for each
//! and parked again, so the frame's demosaic still claims it.
use crate::{VulkanBackend, gpu};
use anyhow::{Context, Result};
use std::time::Duration;
use vkraw_core::{
    backend::{HotTiles, Resident},
    image::Plane,
    trace::Route,
};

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

/// The tiles of a `tiles_x` × `tiles_y` grid whose bit `mask` sets, grown by
/// `grow` tiles each way, in index order.
fn grown(mask: &[u32], (tiles_x, tiles_y): (usize, usize), grow: usize) -> Vec<u32> {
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
        let Some(mask) = self.tiles_pass(resident, tiles, None, mask_bytes, route)? else {
            return Ok(None);
        };
        let mask: Vec<u32> = bytemuck::cast_slice(&mask).to_vec();
        let list = grown(&mask, grid, tiles.grow);
        let mut samples = vec![0f32; size.pixels()];
        if !list.is_empty() {
            let bytes = (list.len() * tile * tile * 4) as u64;
            let Some(gathered) = self.tiles_pass(resident, tiles, Some(&list), bytes, route)?
            else {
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

    /// One pass over the parked mosaic: with no `list`, the tile mask; with
    /// one, the listed tiles. Returns the `bytes` read back, or None when
    /// the parked mosaic cannot be claimed or a buffer exceeds a limit.
    fn tiles_pass(
        &self,
        resident: &Resident,
        tiles: &HotTiles,
        list: Option<&[u32]>,
        bytes: u64,
        route: &mut Route,
    ) -> Result<Option<Vec<u8>>> {
        use wgpu::BufferUsages as U;
        let size = tiles.size;
        let plane = size.pixels() as u64 * 4;
        let limits = &self.limits;
        let binding = u64::from(limits.max_storage_buffer_binding_size).min(limits.max_buffer_size);
        let list_bytes = list.map_or(4, |l| (l.len() * 4) as u64);
        if [plane, bytes, list_bytes].iter().any(|&b| b > binding) {
            return Ok(None);
        }
        let tag = crate::resident::tag(resident.frame(), plane, true);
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
        let items = match list {
            None => size.pixels(),
            Some(l) => l.len() * tiles.tile * tiles.tile,
        };
        let items = u32::try_from(items)?;
        let groups = items.div_ceil(WORKGROUP).max(1);
        let gx = groups.min(limits.max_compute_workgroups_per_dimension);
        let gy = groups.div_ceil(gx);
        let mut words: [u32; 12] = [
            u32::try_from(size.width)?,
            u32::try_from(size.height)?,
            u32::try_from(tiles.tile)?,
            u32::try_from(size.width.div_ceil(tiles.tile))?,
            u32::try_from(list.map_or(0, <[u32]>::len))?,
            gx * WORKGROUP,
            0,
            0,
            0,
            0,
            0,
            0,
        ];
        for (w, t) in words[8..].iter_mut().zip(tiles.thresholds) {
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

#[cfg(test)]
mod tests {
    use super::grown;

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
