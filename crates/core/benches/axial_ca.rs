//! Wall time of the axial CA pass at default settings, on both routes:
//! `correct_mosaic` on a Bayer mosaic and `correct` on that mosaic
//! demosaiced. `VKRAW_AXIAL_CA_BENCH_FRAME` names a Bayer raw to decode;
//! without it a synthetic 24 MP mosaic with edges and noise is used.
//! `VKRAW_AXIAL_CA_BENCH_RUNS` sets the timed runs (default 5).
//!
//! `cargo bench -p vkraw-core --bench axial_ca`
use std::time::{Duration, Instant};

// The allocator the command line and the GUI use: the pass allocates
// whole planes, so the allocator is part of what is measured.
#[global_allocator]
static GLOBAL: mimalloc::MiMalloc = mimalloc::MiMalloc;
use vkraw_core::{
    algorithms::DWI,
    axial_ca::{self, Settings},
    backend::DemosaicAlgorithm,
    image::{BayerPattern, CfaImage, Linear, Plane, Size},
    raw, transfer,
};

/// A 6000×4000 RGGB mosaic: discs and bars of different colours on a
/// gradient, channels blurred differently, with photon-like noise.
fn synthetic() -> (CfaImage<Linear>, [f32; 3]) {
    let size = Size::new(6000, 4000).expect("valid size");
    let plane = Plane::from_fn(size, |x, y| {
        let (fx, fy) = (x as f32, y as f32);
        let c = BayerPattern::Rggb.channel(x, y);
        // Each channel sees a different edge softness.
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
        // Deterministic hash noise, about 1 % of the signal.
        let h = (x as u32).wrapping_mul(0x9E37_79B1) ^ (y as u32).wrapping_mul(0x85EB_CA77);
        let h = h ^ (h >> 15);
        let n = (h.wrapping_mul(0x2C1B_3C6D) >> 8) as f32 / (1 << 24) as f32 - 0.5;
        (v * (1. + 0.03 * n)).min(1.)
    });
    let mosaic = CfaImage::new(plane, BayerPattern::Rggb).expect("valid mosaic");
    (mosaic, [1.; 3])
}

fn time(runs: usize, mut f: impl FnMut() -> Duration) -> (Duration, Duration) {
    f(); // warm-up
    let mut t: Vec<Duration> = (0..runs).map(|_| f()).collect();
    t.sort();
    (t[0], t[runs / 2])
}

fn report(route: &str, size: Size, (min, median): (Duration, Duration)) {
    let mp = size.pixels() as f64 / 1e6;
    let ms = |d: Duration| d.as_secs_f64() * 1e3;
    println!(
        "{route:<8} {}x{} ({mp:.1} MP): min {:.0} ms ({:.1} ms/MP), median {:.0} ms ({:.1} ms/MP)",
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
    let (mosaic, clipping) = match std::env::var_os("VKRAW_AXIAL_CA_BENCH_FRAME") {
        Some(path) => {
            let frame = raw::load(path.as_ref())?;
            println!("frame {}", path.to_string_lossy());
            (frame.mosaic, frame.clipping)
        }
        None => {
            println!("frame synthetic");
            synthetic()
        }
    };
    println!("threads {}", rayon::current_num_threads());
    let settings = Settings::default();
    let size = mosaic.size();
    let t = time(runs, || {
        let start = Instant::now();
        let out = axial_ca::correct_mosaic(&mosaic, clipping, &settings).expect("mosaic route");
        let elapsed = start.elapsed();
        std::hint::black_box(out);
        elapsed
    });
    report("mosaic", size, t);
    let rgb = DWI.run_cpu(&transfer::encode_bayer(mosaic, &transfer::LINEAR))?;
    let t = time(runs, || {
        let input = rgb.clone();
        let start = Instant::now();
        let out = axial_ca::correct(input, &transfer::LINEAR, Some(clipping), &settings)
            .expect("demosaiced route");
        let elapsed = start.elapsed();
        std::hint::black_box(out);
        elapsed
    });
    report("rgb", size, t);
    Ok(())
}
