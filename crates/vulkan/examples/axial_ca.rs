//! Wall time of the axial CA pass on the GPU at default settings, against the
//! host pass of `cargo bench -p vkraw-core --bench axial_ca`. The GPU call is
//! timed whole (upload, passes, noise download, readback), and with a
//! radius-1 spill-only setting, whose passes are trivial, as the floor that
//! the transfers and submissions cost. The host pass runs once to compare
//! the results. `VKRAW_AXIAL_CA_BENCH_FRAME` names a Bayer raw to decode;
//! without it a synthetic 24 MP mosaic with edges and noise is used.
//! `VKRAW_AXIAL_CA_BENCH_RUNS` sets the timed runs (default 5).
//!
//! `cargo run --release -p vkraw-vulkan --example axial_ca`
use std::time::{Duration, Instant};
use vkraw_core::{
    axial_ca::{self, Mode, Settings},
    backend::ComputeBackend,
    image::{BayerPattern, CfaImage, Linear, Plane, Rect, Size},
    raw,
};
use vkraw_vulkan::VulkanBackend;

/// A 6000×4000 RGGB mosaic: discs and bars of different colours on a
/// gradient, channels blurred differently, with photon-like noise. The same
/// frame as the core bench's.
fn synthetic() -> (CfaImage<Linear>, [f32; 3], Rect) {
    let size = Size::new(6000, 4000).expect("valid size");
    let plane = Plane::from_fn(size, |x, y| {
        let (fx, fy) = (x as f32, y as f32);
        let c = BayerPattern::Rggb.channel(x, y);
        let soft = [3., 1., 5.][c];
        let edge = |d: f32| 0.5 + 0.5 * (d / soft).tanh();
        let cell = 256.;
        let (cx, cy) = (
            fx.rem_euclid(cell) - cell / 2.,
            fy.rem_euclid(cell) - cell / 2.,
        );
        let disc = edge(80. - cx.hypot(cy));
        let bar = edge(12. - (fx.rem_euclid(97.) - 48.).abs());
        let tint = [0.9, 1., 0.6][c];
        let base = 0.02 + 0.1 * fx / 6000.;
        let v = base + tint * (0.7 * disc + 0.2 * bar);
        let h = (x as u32).wrapping_mul(0x9E37_79B1) ^ (y as u32).wrapping_mul(0x85EB_CA77);
        let h = h ^ (h >> 15);
        let n = (h.wrapping_mul(0x2C1B_3C6D) >> 8) as f32 / (1 << 24) as f32 - 0.5;
        (v * (1. + 0.03 * n)).min(1.)
    });
    let mosaic = CfaImage::new(plane, BayerPattern::Rggb).expect("valid mosaic");
    (mosaic, [1.; 3], Rect::full(size))
}

fn time(
    runs: usize,
    mut f: impl FnMut() -> anyhow::Result<()>,
) -> anyhow::Result<(Duration, Duration)> {
    f()?; // warm-up: pipelines and the pool
    let mut t = Vec::with_capacity(runs);
    for _ in 0..runs {
        let start = Instant::now();
        f()?;
        t.push(start.elapsed());
    }
    t.sort();
    Ok((t[0], t[runs / 2]))
}

fn report(what: &str, size: Size, (min, median): (Duration, Duration)) {
    let mp = size.pixels() as f64 / 1e6;
    let ms = |d: Duration| d.as_secs_f64() * 1e3;
    println!(
        "{what:<14} {}x{} ({mp:.1} MP): min {:.0} ms ({:.1} ms/MP), median {:.0} ms ({:.1} ms/MP)",
        size.width,
        size.height,
        ms(min),
        ms(min) / mp,
        ms(median),
        ms(median) / mp
    );
}

fn main() -> anyhow::Result<()> {
    let runs = std::env::var("VKRAW_AXIAL_CA_BENCH_RUNS")
        .ok()
        .map(|v| v.parse())
        .transpose()?
        .unwrap_or(5usize)
        .max(1);
    let gpu = match VulkanBackend::new() {
        Ok(gpu) => gpu,
        Err(error) => {
            println!("no Vulkan adapter, skipping: {error:#}");
            return Ok(());
        }
    };
    let (mosaic, clipping, active) = match std::env::var_os("VKRAW_AXIAL_CA_BENCH_FRAME") {
        Some(path) => {
            let frame = raw::load(path.as_ref())?;
            println!("frame {}", path.to_string_lossy());
            (frame.mosaic, frame.clipping, frame.active_area)
        }
        None => {
            println!("frame synthetic");
            synthetic()
        }
    };
    let size = mosaic.size();
    let settings = Settings::default();
    let bytes = gpu
        .axial_ca_bytes(size, &settings)
        .ok_or_else(|| anyhow::anyhow!("the GPU declines this frame"))?;
    println!(
        "adapter {}, pool {:.0} MB ({:.1} bytes per mosaic pixel)",
        gpu.name(),
        bytes as f64 / 1e6,
        bytes as f64 / size.pixels() as f64
    );
    let call = |settings: &Settings| -> anyhow::Result<Plane> {
        gpu.try_axial_ca_mosaic(&mosaic, clipping, settings, &mut Default::default())?
            .map(|(plane, _)| plane)
            .ok_or_else(|| anyhow::anyhow!("the GPU declines this frame"))
    };
    let t = time(runs, || {
        std::hint::black_box(call(&settings)?);
        Ok(())
    })?;
    report("gpu both", size, t);
    let floor = Settings {
        radius: 1.,
        mode: Mode::Spill,
        sharp_gate: false,
    };
    let t = time(runs, || {
        std::hint::black_box(call(&floor)?);
        Ok(())
    })?;
    report("gpu floor", size, t);
    let start = Instant::now();
    let host = axial_ca::correct_mosaic(&mosaic, clipping, &settings)?;
    println!(
        "host both      one run: {:.0} ms",
        start.elapsed().as_secs_f64() * 1e3
    );
    let gpu_out = call(&settings)?;
    // Over the active area: the optical-black margin of a real frame holds
    // signed noise about zero, which the pass rewrites arbitrarily on both
    // routes and which no output keeps.
    let log = |x: f32| x.signum() * (1. + x.abs() * 1024.).log2();
    let (mut sum, mut max, mut count) = (0f64, 0f32, 0usize);
    for y in active.y..active.y + active.height {
        for x in active.x..active.x + active.width {
            let i = y * size.width + x;
            let d = (log(gpu_out.data()[i]) - log(host.data()[i])).abs();
            sum += f64::from(d);
            max = max.max(d);
            count += 1;
        }
    }
    println!(
        "gpu against host over the active area: mean {:.2e} max {:.2e} stops",
        sum / count as f64,
        max
    );
    Ok(())
}
