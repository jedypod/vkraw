//! Sequential, phase-correct halo tiles shared by all compute backends.
use crate::{
    backend::{ComputeBackend, DemosaicAlgorithm},
    image::{BayerImage, Interpolation, Plane, RgbImage, Size},
};
use anyhow::{Context, Result, ensure};

const MAX_INTERIOR: usize = 2048;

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
    pub fn render(
        self,
        input: &BayerImage<Interpolation>,
        mut render: impl FnMut(&BayerImage<Interpolation>) -> Result<RgbImage<Interpolation>>,
    ) -> Result<RgbImage<Interpolation>> {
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
        match self.tile_plan(size, algorithm, self.workspace_limit, MAX_INTERIOR) {
            Ok(plan) => Ok(plan),
            // Preserve ordinary admission errors when even the smallest halo
            // and full-size host images cannot fit the pipeline budget.
            Err(_) if full > self.workspace_limit => Ok(Plan::Full(full)),
            Err(error) => Err(error),
        }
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
            .checked_mul(16)
            .context("tiled host workspace overflow")?;
        let mut width = size.width.min(max_side);
        let mut height = size.height.min(max_side);
        loop {
            let layout = TileLayout::new(size, Size::new(width, height)?, halo)?;
            let source = layout.maximum_source_size()?;
            let bytes = host
                .checked_add(self.inner.working_bytes(source, algorithm)?)
                .context("tiled workspace overflow")?;
            if source.pixels() < size.pixels()
                && bytes <= limit
                && self.inner.validate_frame(source, algorithm).is_ok()
            {
                return Ok(Plan::Tiles(layout, bytes));
            }
            ensure!(
                width > 1 || height > 1,
                "{} cannot fit full host images and its {halo}-pixel halo within workspace limit {limit}",
                algorithm.name()
            );
            if width >= height && width > 1 {
                width = width.div_ceil(2);
            } else {
                height = height.div_ceil(2);
            }
        }
    }
}
impl ComputeBackend for MemoryLimitedBackend<'_> {
    fn name(&self) -> &'static str {
        self.inner.name()
    }
    fn supports(&self, algorithm: &dyn DemosaicAlgorithm) -> bool {
        self.inner.supports(algorithm)
    }
    fn working_bytes(&self, size: Size, algorithm: &dyn DemosaicAlgorithm) -> Result<usize> {
        Ok(self.plan(size, algorithm)?.working_bytes())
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
        self.run_plan(algorithm, input, plan)
    }
}

impl MemoryLimitedBackend<'_> {
    /// Force a reduced GPU attempt after an allocation failure. Automatic
    /// backends call this before disabling the GPU and retrying the same input
    /// on CPU, without enlarging the original frame's reservation.
    pub fn retry_tiled(
        &self,
        algorithm: &dyn DemosaicAlgorithm,
        input: &BayerImage<Interpolation>,
    ) -> Result<RgbImage<Interpolation>> {
        let limit = self
            .workspace_limit
            .min(self.inner.working_bytes(input.size(), algorithm)?);
        let plan = self.tile_plan(input.size(), algorithm, limit, MAX_INTERIOR)?;
        self.run_plan(algorithm, input, plan)
    }
    fn run_plan(
        &self,
        algorithm: &dyn DemosaicAlgorithm,
        input: &BayerImage<Interpolation>,
        plan: Plan,
    ) -> Result<RgbImage<Interpolation>> {
        let limit = plan.working_bytes().min(self.workspace_limit);
        let mut next_side = MAX_INTERIOR;
        let mut current = plan;
        loop {
            let previous_pixels = match &current {
                Plan::Full(_) => input.size().pixels(),
                Plan::Tiles(layout, _) => layout.maximum_source_size()?.pixels(),
            };
            let result = match current {
                Plan::Full(_) => self.inner.demosaic(algorithm, input),
                Plan::Tiles(layout, _) => {
                    eprintln!(
                        "{} {} tiling: {}x{} interiors, {} pixel halo",
                        self.inner.name(),
                        algorithm.name(),
                        layout.interior.width,
                        layout.interior.height,
                        layout.halo
                    );
                    next_side = layout
                        .interior
                        .width
                        .max(layout.interior.height)
                        .div_ceil(2);
                    layout.render(input, |tile| self.inner.demosaic(algorithm, tile))
                }
            };
            match result {
                Ok(rgb) => return Ok(rgb),
                Err(error)
                    if self.inner.is_memory_error(&error)
                        && algorithm.tiling_radius().is_some() =>
                {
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
