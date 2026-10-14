//! Sequential, phase-correct halo tiles shared by all compute backends.
use crate::{
    backend::{ComputeBackend, DemosaicAlgorithm, ResourceEstimate},
    image::{BayerImage, Interpolation, Linear, Plane, RgbImage, Size},
};
use anyhow::{Context, Result, ensure};

/// Fixed cost of one tile in demosaiced pixels: allocation, copies and, on a
/// device, upload, dispatch and readback. Measured at 24.5 MP across MHC, DWI,
/// GDWI, MLRI and RI: 28k–56k pixels of each algorithm's throughput on an
/// RTX 3060 and 8k–82k with 16 host threads, where small tiles parallelize
/// poorly. One bound serves every backend.
const TILE_OVERHEAD_PIXELS: usize = 65_536;
/// Extra work tiling may add before a frame is better served by waiting for
/// memory or failing with its real requirement: seven frames' worth, or this
/// many pixels for small frames whose absolute cost stays negligible. Slow
/// tiles still beat failing; 36-pixel MLRI interiors ran 675 times slower.
const SMALL_FRAME_SLACK_PIXELS: usize = 4 * 1024 * 1024;

fn processed_axis(length: usize, interior: usize, halo: usize) -> usize {
    (0..length)
        .step_by(interior)
        .map(|start| {
            start
                .saturating_add(interior)
                .min(length)
                .saturating_add(halo)
                .min(length)
                - start.saturating_sub(halo)
        })
        .sum()
}

#[derive(Debug, Clone, Copy)]
pub struct TileLayout {
    pub image_size: Size,
    pub interior: Size,
    pub halo: usize,
}
impl TileLayout {
    pub fn new(image_size: Size, interior: Size, halo: usize) -> Result<Self> {
        Size::new(image_size.width, image_size.height)?;
        Size::new(interior.width, interior.height)?;
        ensure!(
            image_size.width >= 2 && image_size.height >= 2,
            "Bayer images must be at least 2x2"
        );
        // Even a radius-zero algorithm needs a 2x2 Bayer tile at narrow edges.
        let layout = Self {
            image_size,
            interior,
            halo: halo.max(1),
        };
        layout.maximum_source_size()?;
        Ok(layout)
    }
    pub fn maximum_source_size(self) -> Result<Size> {
        let extra = self.halo.checked_mul(2).context("tile halo overflow")?;
        Size::new(
            self.interior
                .width
                .checked_add(extra)
                .context("tile width overflow")?
                .min(self.image_size.width),
            self.interior
                .height
                .checked_add(extra)
                .context("tile height overflow")?
                .min(self.image_size.height),
        )
    }
    pub fn processed_pixels(self) -> usize {
        processed_axis(self.image_size.width, self.interior.width, self.halo)
            * processed_axis(self.image_size.height, self.interior.height, self.halo)
    }
    pub fn tile_count(self) -> usize {
        self.image_size.width.div_ceil(self.interior.width)
            * self.image_size.height.div_ceil(self.interior.height)
    }
    /// Halo work plus fixed per-tile overhead, in demosaiced pixels.
    pub fn cost(self) -> usize {
        self.processed_pixels()
            .saturating_add(self.tile_count().saturating_mul(TILE_OVERHEAD_PIXELS))
    }
    /// Whether tiling stays within the bounded slowdown over one full frame.
    /// Tiles below this would run many times slower than waiting for memory.
    pub fn is_efficient(self) -> bool {
        let pixels = self.image_size.pixels();
        self.cost() <= pixels.saturating_add(pixels.saturating_mul(7).max(SMALL_FRAME_SLACK_PIXELS))
    }
    pub fn render<I: Sync, O>(
        self,
        input: &BayerImage<I>,
        mut render: impl FnMut(&BayerImage<I>) -> Result<RgbImage<O>>,
    ) -> Result<RgbImage<O>> {
        let layout = Self::new(self.image_size, self.interior, self.halo)?;
        ensure!(
            input.size() == self.image_size,
            "tile layout does not match input"
        );
        let size = layout.image_size;
        let mut output: [Plane; 3] = std::array::from_fn(|_| {
            Plane::new(size, vec![0.; size.pixels()]).expect("validated output size")
        });
        for y in (0..size.height).step_by(layout.interior.height) {
            for x in (0..size.width).step_by(layout.interior.width) {
                let end_x = x.saturating_add(layout.interior.width).min(size.width);
                let end_y = y.saturating_add(layout.interior.height).min(size.height);
                let (left, top) = (x.saturating_sub(layout.halo), y.saturating_sub(layout.halo));
                let right = end_x.saturating_add(layout.halo).min(size.width);
                let bottom = end_y.saturating_add(layout.halo).min(size.height);
                let tile_size = Size::new(right - left, bottom - top)?;
                // Clamp only at real image edges. Reflections inside the tile
                // cannot reach a copied interior unless they are real borders.
                let tile = BayerImage::new(
                    Plane::from_fn(tile_size, |tx, ty| {
                        input.samples()[(top + ty) * size.width + left + tx]
                    }),
                    input.pattern.shifted(left, top),
                )?;
                let rgb = render(&tile).with_context(|| format!("tile interior ({x}, {y})"))?;
                ensure!(
                    rgb.size() == tile_size,
                    "backend returned wrong tile dimensions"
                );
                for (destination, source) in output.iter_mut().zip(rgb.planes()) {
                    for row in y..end_y {
                        let start = (row - top) * tile_size.width + x - left;
                        destination.data_mut()[row * size.width + x..row * size.width + end_x]
                            .copy_from_slice(&source.data()[start..start + end_x - x]);
                    }
                }
            }
        }
        let rgb = RgbImage::from_planes(output)?;
        rgb.ensure_finite()?;
        Ok(rgb)
    }
}

/// Tile widths to search: even column partitions, then powers of two for very
/// small interiors, without a fixed 2048-pixel performance ceiling.
fn candidate_widths(size: Size, max_side: usize) -> Vec<usize> {
    let mut widths: Vec<_> = (1..=64.min(size.width))
        .map(|n| size.width.div_ceil(n).min(max_side))
        .collect();
    let mut narrow = size.width.min(max_side);
    while narrow > 1 {
        widths.push(narrow);
        narrow = narrow.div_ceil(2);
    }
    widths.push(1);
    widths.sort_unstable();
    widths.dedup();
    widths
}

/// Full-frame f32 mosaic and RGB, which every working set includes.
pub(crate) const FRAME_BUFFER_BYTES_PER_PIXEL: usize = 16;

enum Plan {
    Full(usize),
    Tiles(TileLayout, usize),
}
impl Plan {
    fn working_bytes(&self) -> usize {
        match *self {
            Self::Full(bytes) | Self::Tiles(_, bytes) => bytes,
        }
    }
}

/// Limit demosaic workspace, including the full host mosaic/RGB, to the
/// allowance left by raw/codec admission. Native algorithms retain precision.
pub struct MemoryLimitedBackend<'a> {
    pub inner: &'a dyn ComputeBackend,
    pub workspace_limit: usize,
}
impl MemoryLimitedBackend<'_> {
    fn plan(&self, size: Size, algorithm: &dyn DemosaicAlgorithm) -> Result<Plan> {
        ensure!(
            self.inner.supports(algorithm),
            "{} does not support {}",
            self.inner.name(),
            algorithm.name()
        );
        let full = self.inner.working_bytes(size, algorithm)?;
        if full <= self.workspace_limit && self.inner.validate_frame(size, algorithm).is_ok() {
            return Ok(Plan::Full(full));
        }
        match self.tile_plan(
            size,
            algorithm,
            self.workspace_limit,
            size.width.max(size.height),
        ) {
            Ok(plan) => Ok(plan),
            // Nothing fits: report the smallest efficient requirement, so
            // admission states the real floor rather than the untiled frame.
            // Running it still fails the workspace check.
            Err(_) if full > self.workspace_limit => Ok(self
                .smallest_tiles(size, algorithm)?
                .filter(|plan| plan.working_bytes() < full)
                .unwrap_or(Plan::Full(full))),
            Err(error) => Err(error),
        }
    }
    /// The efficient layout with the least workspace, ignoring the limit.
    fn smallest_tiles(
        &self,
        size: Size,
        algorithm: &dyn DemosaicAlgorithm,
    ) -> Result<Option<Plan>> {
        let Some(halo) = algorithm.tiling_radius() else {
            return Ok(None);
        };
        let host = size
            .pixels()
            .checked_mul(FRAME_BUFFER_BYTES_PER_PIXEL)
            .context("tiled host workspace overflow")?;
        let mut best: Option<Plan> = None;
        for width in candidate_widths(size, size.width.max(size.height)) {
            // Taller strips are more efficient: find the shortest efficient one.
            let efficient = |height| -> Result<bool> {
                Ok(TileLayout::new(size, Size::new(width, height)?, halo)?.is_efficient())
            };
            if !efficient(size.height)? {
                continue;
            }
            let (mut lo, mut hi) = (1, size.height);
            while lo < hi {
                let height = lo + (hi - lo) / 2;
                if efficient(height)? {
                    hi = height;
                } else {
                    lo = height + 1;
                }
            }
            let layout = TileLayout::new(size, Size::new(width, lo)?, halo)?;
            let source = layout.maximum_source_size()?;
            if source.pixels() >= size.pixels()
                || self.inner.validate_frame(source, algorithm).is_err()
            {
                continue;
            }
            let bytes = host
                .checked_add(self.inner.working_bytes(source, algorithm)?)
                .context("tiled workspace overflow")?;
            if best
                .as_ref()
                .is_none_or(|plan| bytes < plan.working_bytes())
            {
                best = Some(Plan::Tiles(layout, bytes));
            }
        }
        Ok(best)
    }
    fn tile_plan(
        &self,
        size: Size,
        algorithm: &dyn DemosaicAlgorithm,
        limit: usize,
        max_side: usize,
    ) -> Result<Plan> {
        let halo = algorithm
            .tiling_radius()
            .with_context(|| format!("{} has no validated tiling support", algorithm.name()))?;
        let host = size
            .pixels()
            .checked_mul(FRAME_BUFFER_BYTES_PER_PIXEL)
            .context("tiled host workspace overflow")?;
        let fits = |width, height| -> Result<Option<Plan>> {
            let layout = TileLayout::new(size, Size::new(width, height)?, halo)?;
            let source = layout.maximum_source_size()?;
            let bytes = host
                .checked_add(self.inner.working_bytes(source, algorithm)?)
                .context("tiled workspace overflow")?;
            Ok((source.pixels() < size.pixels()
                && bytes <= limit
                && self.inner.validate_frame(source, algorithm).is_ok())
            .then_some(Plan::Tiles(layout, bytes)))
        };
        let mut best = None;
        let mut score = usize::MAX;
        // Search column counts, then find the tallest admitted strip. Balanced
        // row partitions avoid a tiny final tile. Taller strips are cheaper,
        // so the tallest fit is each width's best.
        for width in candidate_widths(size, max_side) {
            let (mut lo, mut hi) = (1, size.height.min(max_side));
            let mut admitted = 0;
            while lo <= hi {
                let height = lo + (hi - lo) / 2;
                if fits(width, height)?.is_some() {
                    admitted = height;
                    lo = height + 1;
                } else {
                    hi = height - 1;
                }
            }
            if admitted == 0 {
                continue;
            }
            let height = size.height.div_ceil(size.height.div_ceil(admitted));
            if let Some(plan @ Plan::Tiles(layout, _)) = fits(width, height)?
                && layout.is_efficient()
                && layout.cost() < score
            {
                score = layout.cost();
                best = Some(plan);
            }
        }
        best.with_context(|| format!("{} cannot fit full host images and efficient {halo}-pixel halo tiles within workspace limit {limit}", algorithm.name()))
    }
}
impl ComputeBackend for MemoryLimitedBackend<'_> {
    fn solve_laplacian(
        &self,
        system: &crate::laplacian::Hierarchy,
        budget: crate::laplacian::Budget,
    ) -> Result<Vec<f32>> {
        self.inner.solve_laplacian(system, budget)
    }
    fn supports_transfer(
        &self,
        algorithm: &dyn DemosaicAlgorithm,
        curve: &dyn crate::transfer::DemosaicTransfer,
    ) -> bool {
        self.inner.supports_transfer(algorithm, curve)
    }
    fn try_demosaic_with_transfer(
        &self,
        algorithm: &dyn DemosaicAlgorithm,
        input: &BayerImage<Linear>,
        curve: &dyn crate::transfer::DemosaicTransfer,
    ) -> Result<Option<RgbImage<Linear>>> {
        if !self.inner.supports_transfer(algorithm, curve) {
            return Ok(None);
        }
        let plan = self.plan(input.size(), algorithm)?;
        ensure!(
            plan.working_bytes() <= self.workspace_limit,
            "frame workspace {} exceeds workspace limit {}",
            plan.working_bytes(),
            self.workspace_limit
        );
        match self.run_plan(algorithm, input, plan, |tile| {
            self.inner
                .try_demosaic_with_transfer(algorithm, tile, curve)?
                .ok_or_else(|| TransferUnavailable.into())
        }) {
            Ok(rgb) => Ok(Some(rgb)),
            Err(error) if error.downcast_ref::<TransferUnavailable>().is_some() => Ok(None),
            Err(error) => Err(error),
        }
    }
    /// Whole frames only: a tiled frame keeps the f32 path.
    fn try_develop_half(
        &self,
        algorithm: &dyn DemosaicAlgorithm,
        input: &BayerImage<Linear>,
        curve: &dyn crate::transfer::DemosaicTransfer,
        color: &crate::color::processing::PixelColor,
    ) -> Result<Option<crate::image::HalfRgbImage>> {
        if !self.inner.supports_transfer(algorithm, curve) {
            return Ok(None);
        }
        match self.plan(input.size(), algorithm)? {
            Plan::Full(_) => self.inner.try_develop_half(algorithm, input, curve, color),
            Plan::Tiles(..) => Ok(None),
        }
    }
    fn name(&self) -> &'static str {
        self.inner.name()
    }
    fn supports(&self, algorithm: &dyn DemosaicAlgorithm) -> bool {
        self.inner.supports(algorithm)
    }
    fn working_bytes(&self, size: Size, algorithm: &dyn DemosaicAlgorithm) -> Result<usize> {
        Ok(self.plan(size, algorithm)?.working_bytes())
    }
    fn resources(&self, size: Size, algorithm: &dyn DemosaicAlgorithm) -> Result<ResourceEstimate> {
        match self.plan(size, algorithm)? {
            Plan::Full(_) => self.inner.resources(size, algorithm),
            Plan::Tiles(layout, _) => {
                let source = layout.maximum_source_size()?;
                let inner = self.inner.resources(source, algorithm)?;
                Ok(ResourceEstimate {
                    host_bytes: size.pixels() * FRAME_BUFFER_BYTES_PER_PIXEL,
                    workspace_bytes: inner.host_bytes + inner.workspace_bytes,
                    device_bytes: inner.device_bytes,
                })
            }
        }
    }
    fn release_workspace(&self) {
        self.inner.release_workspace();
    }
    fn demosaic(
        &self,
        algorithm: &dyn DemosaicAlgorithm,
        input: &BayerImage<Interpolation>,
    ) -> Result<RgbImage<Interpolation>> {
        let plan = self.plan(input.size(), algorithm)?;
        ensure!(
            plan.working_bytes() <= self.workspace_limit,
            "frame workspace {} exceeds workspace limit {}",
            plan.working_bytes(),
            self.workspace_limit
        );
        self.run_plan(algorithm, input, plan, |tile| {
            self.inner.demosaic(algorithm, tile)
        })
    }
}

impl MemoryLimitedBackend<'_> {
    /// Force a reduced GPU attempt after an allocation failure. Automatic
    /// backends call this before disabling the GPU and retrying the same input
    /// on CPU, without enlarging the original frame's reservation.
    pub fn retry_tiled_with_transfer(
        &self,
        algorithm: &dyn DemosaicAlgorithm,
        input: &BayerImage<Linear>,
        curve: &dyn crate::transfer::DemosaicTransfer,
    ) -> Result<RgbImage<Linear>> {
        let limit = self
            .workspace_limit
            .min(self.inner.working_bytes(input.size(), algorithm)?);
        let plan = self.tile_plan(
            input.size(),
            algorithm,
            limit,
            input.size().width.max(input.size().height).div_ceil(2),
        )?;
        self.run_plan(algorithm, input, plan, |tile| {
            self.inner
                .try_demosaic_with_transfer(algorithm, tile, curve)?
                .ok_or_else(|| TransferUnavailable.into())
        })
    }
    pub fn retry_tiled(
        &self,
        algorithm: &dyn DemosaicAlgorithm,
        input: &BayerImage<Interpolation>,
    ) -> Result<RgbImage<Interpolation>> {
        let limit = self
            .workspace_limit
            .min(self.inner.working_bytes(input.size(), algorithm)?);
        let plan = self.tile_plan(
            input.size(),
            algorithm,
            limit,
            input.size().width.max(input.size().height).div_ceil(2),
        )?;
        self.run_plan(algorithm, input, plan, |tile| {
            self.inner.demosaic(algorithm, tile)
        })
    }
    fn run_plan<I: Sync, O>(
        &self,
        algorithm: &dyn DemosaicAlgorithm,
        input: &BayerImage<I>,
        plan: Plan,
        mut render: impl FnMut(&BayerImage<I>) -> Result<RgbImage<O>>,
    ) -> Result<RgbImage<O>> {
        let limit = plan.working_bytes().min(self.workspace_limit);
        let mut next_side = input.size().width.max(input.size().height).div_ceil(2);
        let mut current = plan;
        loop {
            let previous_pixels = match &current {
                Plan::Full(_) => input.size().pixels(),
                Plan::Tiles(layout, _) => layout.maximum_source_size()?.pixels(),
            };
            let result = match current {
                Plan::Full(_) => render(input),
                Plan::Tiles(layout, _) => {
                    next_side = layout
                        .interior
                        .width
                        .max(layout.interior.height)
                        .div_ceil(2);
                    layout.render(input, &mut render)
                }
            };
            match result {
                Ok(rgb) => return Ok(rgb),
                Err(error)
                    if self.inner.is_memory_error(&error)
                        && algorithm.tiling_radius().is_some() =>
                {
                    self.inner.release_workspace();
                    let Ok(smaller) = self.tile_plan(input.size(), algorithm, limit, next_side)
                    else {
                        return Err(error);
                    };
                    // No retry can allocate more than the admitted workspace.
                    if let Plan::Tiles(layout, _) = &smaller
                        && layout.maximum_source_size()?.pixels() >= previous_pixels
                    {
                        return Err(error);
                    }
                    current = smaller;
                    next_side = next_side.div_ceil(2);
                }
                Err(error) => return Err(error),
            }
        }
    }
}

#[derive(Debug)]
struct TransferUnavailable;
impl std::fmt::Display for TransferUnavailable {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("backend requested host transfer fallback")
    }
}
impl std::error::Error for TransferUnavailable {}

#[cfg(test)]
mod geometry_tests {
    use super::*;
    use crate::algorithms::ARI;
    struct DeviceLimit;
    impl ComputeBackend for DeviceLimit {
        fn name(&self) -> &'static str {
            "geometry-test"
        }
        fn supports(&self, _: &dyn DemosaicAlgorithm) -> bool {
            true
        }
        fn working_bytes(&self, size: Size, _: &dyn DemosaicAlgorithm) -> Result<usize> {
            Ok(size.pixels() * 236)
        }
        fn validate_frame(&self, size: Size, _: &dyn DemosaicAlgorithm) -> Result<()> {
            ensure!(size.pixels() <= 12_000_000, "device cap");
            Ok(())
        }
        fn demosaic(
            &self,
            _: &dyn DemosaicAlgorithm,
            _: &BayerImage<Interpolation>,
        ) -> Result<RgbImage<Interpolation>> {
            unreachable!("geometry only")
        }
    }
    #[test]
    fn constrained_tiles_exceed_2048_and_reduce_halo_work() {
        let size = Size::new(6064, 4042).unwrap();
        let limited = MemoryLimitedBackend {
            inner: &DeviceLimit,
            workspace_limit: 4 * 1024 * 1024 * 1024,
        };
        let Plan::Tiles(layout, _) = limited.plan(size, &ARI).unwrap() else {
            panic!("device cap requires tiles")
        };
        assert!(layout.interior.width > 2048 || layout.interior.height > 2048);
        assert!(layout.maximum_source_size().unwrap().pixels() <= 12_000_000);
        let old = TileLayout::new(
            size,
            Size::new(2048, 2048).unwrap(),
            ARI.tiling_radius().unwrap(),
        )
        .unwrap();
        assert!(layout.processed_pixels() < old.processed_pixels());
        assert_eq!(old.tile_count(), 6);
    }
    #[test]
    fn workspace_too_small_for_efficient_tiles_is_not_tiled() {
        let size = Size::new(6064, 4042).unwrap();
        let host = size.pixels() * 16;
        let source = |side: usize| DeviceLimit.working_bytes(Size::new(side, side).unwrap(), &ARI);
        // Room for ~100-pixel sources only, against ARI's 320-pixel halo:
        // many times the halo work and thousands of dispatches. Admission
        // must see the frame as too large, needing its smallest efficient
        // tiles rather than the untiled frame.
        let tiny = MemoryLimitedBackend {
            inner: &DeviceLimit,
            workspace_limit: host + source(100).unwrap(),
        };
        let Plan::Tiles(floor, needed) = tiny.plan(size, &ARI).unwrap() else {
            panic!("report the smallest efficient tiles")
        };
        assert!(floor.is_efficient());
        assert!(needed > tiny.workspace_limit);
        assert!(needed < DeviceLimit.working_bytes(size, &ARI).unwrap());
        assert_eq!(tiny.working_bytes(size, &ARI).unwrap(), needed);
        let input = BayerImage::new(
            Plane::new(size, vec![0.5; size.pixels()]).unwrap(),
            crate::image::BayerPattern::Rggb,
        )
        .unwrap();
        assert!(tiny.demosaic(&ARI, &input).is_err());
        // The reported floor is sufficient on its own.
        let floor = MemoryLimitedBackend {
            inner: &DeviceLimit,
            workspace_limit: needed,
        };
        assert!(
            matches!(floor.plan(size, &ARI).unwrap(), Plan::Tiles(_, bytes) if bytes <= needed)
        );
        let roomy = MemoryLimitedBackend {
            inner: &DeviceLimit,
            workspace_limit: host + source(3400).unwrap(),
        };
        let Plan::Tiles(layout, bytes) = roomy.plan(size, &ARI).unwrap() else {
            panic!("efficient tiles fit")
        };
        assert!(bytes <= roomy.workspace_limit);
        assert!(layout.is_efficient());
        assert!(layout.cost() < size.pixels() * 8);
    }
    #[test]
    fn small_frames_may_use_many_tiles() {
        let size = Size::new(101, 99).unwrap();
        let layout = TileLayout::new(size, Size::new(20, 20).unwrap(), 3).unwrap();
        assert_eq!(layout.tile_count(), 30);
        assert!(layout.is_efficient());
        // Halo work and per-tile overhead rule out 64-pixel MLRI tiles,
        // measured at 31 times the 24.5 MP full-frame GPU time; 128-pixel
        // tiles (10 times) remain a slow alternative to failing.
        let large = Size::new(6064, 4042).unwrap();
        let layout = TileLayout::new(large, Size::new(64, 64).unwrap(), 27).unwrap();
        assert!(!layout.is_efficient());
        let layout = TileLayout::new(large, Size::new(128, 128).unwrap(), 27).unwrap();
        assert!(layout.is_efficient());
    }
}
