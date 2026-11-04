//! RHI's admission bound against measured heap use: the peak above the
//! decoded frame while restoring must stay below `scratch_bytes`.
//! A counting global allocator sees every thread of this test binary; the
//! single test keeps measurements from overlapping.
//!
//! Set `VKRAW_RHI_MEMORY_RAWS` to raw files separated by `:` to also check
//! real frames (Bayer and X-Trans).
use peak_alloc::PeakAlloc;
use vkraw_core::{
    backend::CpuBackend,
    highlight::{HighlightReconstruction, RHI},
    image::{BayerPattern, CfaImage, CfaPattern, Linear, Plane, Rect, Size, XTransPattern},
    raw,
};

#[global_allocator]
static ALLOCATOR: PeakAlloc = PeakAlloc;

/// Heap peak above the starting level while `f` runs. A reallocation counts
/// its old and new blocks together, which only overstates the peak.
fn peak(f: impl FnOnce()) -> usize {
    let base = ALLOCATOR.current_usage();
    ALLOCATOR.reset_peak_usage();
    f();
    ALLOCATOR.peak_usage().saturating_sub(base)
}

/// Restore `image` and return (measured peak, admission bound). One worker
/// thread: the bound allows one dense exact-solve matrix per worker, which on
/// a many-thread host would hide under-counting elsewhere.
fn measure(image: &CfaImage<Linear>, area: Rect, clipping: [f32; 3]) -> (usize, usize) {
    rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .build()
        .unwrap()
        .install(|| measure_here(image, area, clipping))
}
fn measure_here(image: &CfaImage<Linear>, area: Rect, clipping: [f32; 3]) -> (usize, usize) {
    let bound = RHI.scratch_bytes(image, area, clipping).unwrap();
    let mut work = CfaImage::<Linear>::new(
        Plane::new(image.size(), image.samples().to_vec()).unwrap(),
        image.pattern,
    )
    .unwrap();
    let used = peak(|| {
        RHI.apply_cfa(
            &mut work,
            area,
            clipping,
            [1.; 3],
            &vkraw_core::highlight::Solver::new(&CpuBackend),
        )
        .unwrap()
        .unwrap();
    });
    (used, bound)
}

fn scenes(size: Size, pattern: CfaPattern) -> Vec<(&'static str, CfaImage<Linear>)> {
    let image = |f: &(dyn Fn(usize, usize, usize) -> f32 + Sync)| {
        CfaImage::<Linear>::new(
            Plane::from_fn(size, |x, y| f(x, y, pattern.channel(x, y))),
            pattern,
        )
        .unwrap()
    };
    vec![
        (
            "sparse",
            image(&|x, y, _| if x % 31 < 5 && y % 29 < 5 { 1. } else { 0.5 }),
        ),
        (
            "block",
            image(&|x, y, c| {
                if (100..500).contains(&x) && (60..330).contains(&y) {
                    1.
                } else {
                    [0.4, 0.5, 0.3][c]
                }
            }),
        ),
        (
            "lights",
            image(&|x, y, c| {
                let (fx, fy) = (x as f32, y as f32);
                let base = 0.25 + 0.12 * (0.07 * fx + c as f32).sin() * (0.05 * fy).cos();
                let tint = [1., 0.8, 0.6][c];
                let small = x % 37 < 7 && y % 31 < 6;
                let large = (60..300).contains(&x) && (50..250).contains(&y);
                (base * tint * if small || large { 6. } else { 1. }).min(1.)
            }),
        ),
        (
            "green only",
            image(&|x, y, c| {
                let level = 0.6 + 0.6 * ((x as f32 / 90.).sin() * (y as f32 / 70.).cos()).abs();
                if c == 1 { level.min(1.) } else { 0.5 * level }
            }),
        ),
    ]
}

#[test]
fn measured_peaks_stay_below_the_admission_bound() {
    // Warm up the thread pool and allocator before measuring.
    let size = Size::new(613, 409).unwrap();
    let fuji = XTransPattern::from_name("GBGGRGRGRBGBGBGGRGGRGGBGBGBRGRGRGGBG").unwrap();
    let warm = &scenes(size, BayerPattern::Rggb.into())[0].1;
    measure(warm, Rect::full(size), [1.; 3]);
    let mut patterns: Vec<CfaPattern> = BayerPattern::ALL.into_iter().map(Into::into).collect();
    patterns.extend(
        (0..36)
            .step_by(5)
            .map(|p| CfaPattern::from(fuji.shifted(p % 6, p / 6))),
    );
    for pattern in patterns {
        for (name, image) in scenes(size, pattern) {
            let (used, bound) = measure(&image, Rect::full(size), [1.; 3]);
            eprintln!(
                "RHI_MEMORY {:?} {name}: peak {used} bound {bound} ({:.2}x)",
                pattern.kind(),
                bound as f64 / used.max(1) as f64
            );
            assert!(used <= bound, "{pattern:?} {name}: {used} > {bound}");
        }
    }
    let Some(paths) = std::env::var_os("VKRAW_RHI_MEMORY_RAWS") else {
        return;
    };
    for path in std::env::split_paths(&paths) {
        let frame = raw::load(&path).unwrap();
        let (used, bound) = measure(&frame.mosaic, frame.active_area, frame.clipping);
        eprintln!(
            "RHI_MEMORY {} {:?}: peak {used} bound {bound} ({:.2}x)",
            path.display(),
            frame.mosaic.pattern.kind(),
            bound as f64 / used.max(1) as f64
        );
        assert!(used <= bound, "{}: {used} > {bound}", path.display());
    }
}
