//! Time moving one f32 plane across the bus, for 24 MP and 52.7 MP planes:
//! (a) `queue.write_buffer` into a storage buffer, submitted and waited on;
//! (b) a persistent `MAP_WRITE | COPY_SRC` staging buffer, mapped, filled by
//! a parallel chunked copy, unmapped and copied into the storage buffer on
//! the GPU; (c) the readback path: a GPU copy into a `MAP_READ` buffer,
//! mapped and copied out by `readback::copy_plane`; and, to tell wgpu's
//! per-call staging allocation from its single-threaded copy, (d)
//! `queue.write_buffer_with` filled by the same parallel copy. Each runs
//! once to warm up, then `runs` times (default 9); min and median are
//! reported.
//!
//! `cargo run --release -p vkraw-vulkan --example bus -- [runs]`
use anyhow::Context;
use rayon::prelude::*;
use std::time::Instant;

#[path = "../src/readback.rs"]
#[allow(dead_code)]
mod readback;

/// The readback's chunk, in samples.
const CHUNK: usize = 256 * 1024;

struct Gpu {
    device: wgpu::Device,
    queue: wgpu::Queue,
}
impl Gpu {
    fn new() -> anyhow::Result<(Self, String)> {
        pollster::block_on(async {
            let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor {
                backends: vkraw_vulkan::api()?.into(),
                ..Default::default()
            });
            let adapter = instance
                .request_adapter(&wgpu::RequestAdapterOptions {
                    power_preference: wgpu::PowerPreference::HighPerformance,
                    force_fallback_adapter: false,
                    compatible_surface: None,
                })
                .await
                .context("no GPU adapter")?;
            let info = adapter.get_info();
            let (device, queue) = adapter
                .request_device(&wgpu::DeviceDescriptor {
                    label: Some("bus"),
                    required_limits: adapter.limits(),
                    memory_hints: wgpu::MemoryHints::MemoryUsage,
                    ..Default::default()
                })
                .await?;
            let name = format!("{} ({})", info.name, info.driver_info);
            Ok((Self { device, queue }, name))
        })
    }
    fn buffer(&self, label: &str, bytes: u64, usage: wgpu::BufferUsages) -> wgpu::Buffer {
        self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(label),
            size: bytes,
            usage,
            mapped_at_creation: false,
        })
    }
    fn wait(&self, submission: wgpu::SubmissionIndex) -> anyhow::Result<()> {
        self.device.poll(wgpu::PollType::Wait {
            submission_index: Some(submission),
            timeout: None,
        })?;
        Ok(())
    }
    fn map(&self, buffer: &wgpu::Buffer, mode: wgpu::MapMode) -> anyhow::Result<()> {
        let (tx, rx) = std::sync::mpsc::sync_channel(1);
        buffer.slice(..).map_async(mode, move |result| {
            let _ = tx.send(result);
        });
        self.device.poll(wgpu::PollType::Wait {
            submission_index: None,
            timeout: None,
        })?;
        Ok(rx.recv()??)
    }
    fn copy(&self, source: &wgpu::Buffer, destination: &wgpu::Buffer) -> anyhow::Result<()> {
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
        encoder.copy_buffer_to_buffer(source, 0, destination, 0, source.size());
        self.wait(self.queue.submit([encoder.finish()]))
    }
}

/// The three paths for one plane size, with the buffers they keep.
struct Paths<'a> {
    gpu: &'a Gpu,
    plane: &'a [f32],
    storage: wgpu::Buffer,
    staging: wgpu::Buffer,
    download: wgpu::Buffer,
}
impl Paths<'_> {
    fn write_buffer(&self) -> anyhow::Result<()> {
        let gpu = self.gpu;
        gpu.queue
            .write_buffer(&self.storage, 0, bytemuck::cast_slice(self.plane));
        gpu.wait(gpu.queue.submit([]))
    }
    fn fill(&self, destination: &mut [u8]) {
        destination
            .par_chunks_mut(CHUNK * 4)
            .zip(self.plane.par_chunks(CHUNK))
            .for_each(|(destination, source)| {
                destination.copy_from_slice(bytemuck::cast_slice(source))
            });
    }
    fn write_buffer_with(&self) -> anyhow::Result<()> {
        let gpu = self.gpu;
        let size = wgpu::BufferSize::new(self.storage.size()).context("empty plane")?;
        let mut view = gpu
            .queue
            .write_buffer_with(&self.storage, 0, size)
            .context("write_buffer_with failed")?;
        self.fill(&mut view);
        drop(view);
        gpu.wait(gpu.queue.submit([]))
    }
    /// The staged upload; returns the parallel fill's share in ms.
    fn staged(&self) -> anyhow::Result<f64> {
        let gpu = self.gpu;
        gpu.map(&self.staging, wgpu::MapMode::Write)?;
        let start = Instant::now();
        self.fill(&mut self.staging.slice(..).get_mapped_range_mut());
        let fill = start.elapsed().as_secs_f64() * 1000.;
        self.staging.unmap();
        gpu.copy(&self.staging, &self.storage)?;
        Ok(fill)
    }
    fn readback(&self) -> anyhow::Result<Vec<f32>> {
        let gpu = self.gpu;
        gpu.copy(&self.storage, &self.download)?;
        gpu.map(&self.download, wgpu::MapMode::Read)?;
        let (data, _) = readback::copy_plane(&self.download.slice(..).get_mapped_range());
        self.download.unmap();
        Ok(data)
    }
}

fn summary(mut times: Vec<f64>) -> (f64, f64) {
    times.sort_by(f64::total_cmp);
    (times[0], times[times.len() / 2])
}
fn timed<T>(f: impl FnOnce() -> anyhow::Result<T>) -> anyhow::Result<(f64, T)> {
    let start = Instant::now();
    let value = f()?;
    Ok((start.elapsed().as_secs_f64() * 1000., value))
}

fn main() -> anyhow::Result<()> {
    let runs = std::env::args()
        .nth(1)
        .map_or(Ok(9), |v| v.parse::<usize>())?;
    anyhow::ensure!(runs > 0, "runs must be positive");
    let (gpu, name) = Gpu::new()?;
    eprintln!("{name}; {runs} runs after one warm-up");
    println!("megapixels,mb,path,min_ms,median_ms,min_gb_s,fill_median_ms");
    for samples in [24_000_000_usize, 52_700_000] {
        let bytes = (samples * 4) as u64;
        let plane: Vec<f32> = (0..samples).map(|i| (i % 65_521) as f32).collect();
        use wgpu::BufferUsages as U;
        let paths = Paths {
            gpu: &gpu,
            plane: &plane,
            storage: gpu.buffer("storage", bytes, U::STORAGE | U::COPY_DST | U::COPY_SRC),
            staging: gpu.buffer("staging", bytes, U::MAP_WRITE | U::COPY_SRC),
            download: gpu.buffer("download", bytes, U::MAP_READ | U::COPY_DST),
        };
        paths.write_buffer()?;
        paths.write_buffer_with()?;
        anyhow::ensure!(
            paths.readback()? == plane,
            "write_buffer_with changed the plane"
        );
        paths.staged()?;
        anyhow::ensure!(
            paths.readback()? == plane,
            "the staged upload changed the plane"
        );
        let mut times = [Vec::new(), Vec::new(), Vec::new(), Vec::new()];
        let mut fills = Vec::new();
        for _ in 0..runs {
            times[0].push(timed(|| paths.write_buffer())?.0);
            let (ms, fill) = timed(|| paths.staged())?;
            times[1].push(ms);
            fills.push(fill);
            times[2].push(timed(|| paths.readback())?.0);
            times[3].push(timed(|| paths.write_buffer_with())?.0);
        }
        let fill = summary(fills).1;
        for (path, times) in ["write_buffer", "staged", "readback", "write_buffer_with"]
            .into_iter()
            .zip(times)
        {
            let (min, median) = summary(times);
            let fill = if path == "staged" {
                format!("{fill:.1}")
            } else {
                String::new()
            };
            println!(
                "{:.1},{:.0},{path},{min:.1},{median:.1},{:.2},{fill}",
                samples as f64 / 1e6,
                bytes as f64 / 1e6,
                bytes as f64 / min / 1e6,
            );
        }
    }
    Ok(())
}
