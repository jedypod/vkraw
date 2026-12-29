//! Sequential, phase-correct halo tiles shared by all compute backends.
use crate::{
    backend::{ComputeBackend, DemosaicAlgorithm, Developed, Output, ResourceEstimate},
    color::processing::PixelColor,
    image::{CfaImage, HalfRgbImage, Interpolation, Linear, Plane, RgbImage, Size},
    trace,
    transfer::DemosaicTransfer,
};
use anyhow::{Context, Result, ensure};
use rayon::prelude::*;

mod cost;
pub use cost::TileCost;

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
    pub fn cost(self, model: TileCost) -> usize {
        model.layout_cost(self.processed_pixels(), self.tile_count())
    }
    /// Whether tiling stays within the bounded slowdown over one full frame.
    /// Tiles below this would run many times slower than waiting for memory.
    pub fn is_efficient(self, model: TileCost) -> bool {
        model.is_efficient(self.cost(model), self.image_size.pixels())
    }
    /// Each tile's source rectangle (interior plus halo, clamped at real
    /// image edges) and its interior, in image coordinates.
    fn tiles(self) -> impl Iterator<Item = Tile> {
        let size = self.image_size;
        (0..size.height)
            .step_by(self.interior.height)
            .flat_map(move |y| {
                (0..size.width)
                    .step_by(self.interior.width)
                    .map(move |x| (x, y))
            })
            .map(move |(x, y)| {
                let end_x = x.saturating_add(self.interior.width).min(size.width);
                let end_y = y.saturating_add(self.interior.height).min(size.height);
                let left = x.saturating_sub(self.halo);
                let top = y.saturating_sub(self.halo);
                Tile {
                    interior: (x, y, end_x, end_y),
                    left,
                    top,
                    width: end_x.saturating_add(self.halo).min(size.width) - left,
                    height: end_y.saturating_add(self.halo).min(size.height) - top,
                }
            })
    }
    /// Render tiles in turn and assemble their interiors. `planes` receives
    /// the source tile and returns its full-tile output planes.
    fn assemble<I: Sync, T: Copy + Default + Send + Sync>(
        self,
        input: &CfaImage<I>,
        mut planes: impl FnMut(CfaImage<I>) -> Result<[Vec<T>; 3]>,
    ) -> Result<[Vec<T>; 3]> {
        let layout = Self::new(self.image_size, self.interior, self.halo)?;
        ensure!(
            input.size() == self.image_size,
            "tile layout does not match input"
        );
        let width = layout.image_size.width;
        let mut output: [Vec<T>; 3] =
            std::array::from_fn(|_| vec![T::default(); layout.image_size.pixels()]);
        for tile in layout.tiles() {
            let (x, y, end_x, end_y) = tile.interior;
            let size = Size::new(tile.width, tile.height)?;
            // Clamp only at real image edges. Reflections inside the tile
            // cannot reach a copied interior unless they are real borders.
            let mut samples = vec![0.; size.pixels()];
            samples
                .par_chunks_mut(tile.width)
                .enumerate()
                .for_each(|(row, destination)| {
                    let start = (tile.top + row) * width + tile.left;
                    destination.copy_from_slice(&input.samples()[start..start + tile.width]);
                });
            let source = CfaImage::new(
                Plane::new(size, samples)?,
                input.pattern.shifted(tile.left, tile.top),
            )?;
            let rendered = planes(source).with_context(|| format!("tile interior ({x}, {y})"))?;
            ensure!(
                rendered.iter().all(|p| p.len() == size.pixels()),
                "backend returned wrong tile dimensions"
            );
            for (destination, source) in output.iter_mut().zip(&rendered) {
                destination[y * width..end_y * width]
                    .par_chunks_mut(width)
                    .enumerate()
                    .for_each(|(row, destination)| {
                        let start = (y + row - tile.top) * tile.width + x - tile.left;
                        destination[x..end_x].copy_from_slice(&source[start..start + end_x - x]);
                    });
            }
        }
        Ok(output)
    }
    pub fn render<I: Sync, O>(
        self,
        input: &CfaImage<I>,
        mut render: impl FnMut(&CfaImage<I>) -> Result<RgbImage<O>>,
    ) -> Result<RgbImage<O>> {
        let rgb = self.render_checked(input, |tile| render(&tile))?;
        rgb.ensure_finite()?;
        Ok(rgb)
    }
    /// [`Self::render`] for tiles whose samples were already checked finite.
    fn render_checked<I: Sync, O>(
        self,
        input: &CfaImage<I>,
        mut render: impl FnMut(CfaImage<I>) -> Result<RgbImage<O>>,
    ) -> Result<RgbImage<O>> {
        let planes = self.assemble(input, |tile| {
            let size = tile.size();
            let rgb = render(tile)?;
            ensure!(rgb.size() == size, "backend returned wrong tile dimensions");
            Ok(rgb.into_planes().map(Plane::into_data))
        })?;
        let size = self.image_size;
        RgbImage::from_planes(planes.map(|p| Plane::new(size, p).expect("tile output")))
    }
    /// [`Self::render`] for tiles already rounded to binary16.
    pub fn render_half<I: Sync>(
        self,
        input: &CfaImage<I>,
        mut render: impl FnMut(CfaImage<I>) -> Result<HalfRgbImage>,
    ) -> Result<HalfRgbImage> {
        let planes = self.assemble(input, |tile| {
            let size = tile.size();
            let half = render(tile)?;
            ensure!(
                half.size() == size,
                "backend returned wrong tile dimensions"
            );
            Ok(half.into_planes())
        })?;
        HalfRgbImage::new(self.image_size, planes)
    }
}

/// One tile: its source rectangle and the interior it contributes.
struct Tile {
    interior: (usize, usize, usize, usize),
    left: usize,
    top: usize,
    width: usize,
    height: usize,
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
pub const FRAME_BUFFER_BYTES_PER_PIXEL: usize = 16;
/// Full-frame f32 mosaic and binary16 RGB, for half tiles.
pub(crate) const HALF_FRAME_BUFFER_BYTES_PER_PIXEL: usize = 10;

/// What tiles assemble: f32 RGB, or binary16 RGB with the pointwise colour
/// step applied per tile.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TileOutput {
    F32,
    Half,
}
impl TileOutput {
    /// The full-frame mosaic plus the assembled output.
    fn frame_bytes_per_pixel(self) -> usize {
        match self {
            Self::F32 => FRAME_BUFFER_BYTES_PER_PIXEL,
            Self::Half => HALF_FRAME_BUFFER_BYTES_PER_PIXEL,
        }
    }
}

/// How a frame is developed: whole, or in tiles, with the workspace it needs.
/// Admission sizes frames by these plans, and fallback executors run them.
#[derive(Clone, Copy, Debug)]
pub enum Plan {
    Full(usize),
    Tiles(TileLayout, usize, TileOutput),
}

struct Planned<'a> {
    backend: &'a dyn ComputeBackend,
    plan: Plan,
}
impl Plan {
    pub fn working_bytes(&self) -> usize {
        match *self {
            Self::Full(bytes) | Self::Tiles(_, bytes, _) => bytes,
        }
    }
}

/// Which backend route a plan is sized for.
#[derive(Clone, Copy)]
enum Route<'c> {
    /// [`ComputeBackend::demosaic`], including fallbacks on the same input.
    Generic,
    /// The transfer route alone; its fallbacks re-plan.
    Transfer(&'c dyn DemosaicTransfer),
}
impl Route<'_> {
    fn working_bytes(
        self,
        backend: &dyn ComputeBackend,
        size: Size,
        algorithm: &dyn DemosaicAlgorithm,
    ) -> Result<usize> {
        match self {
            Self::Generic => backend.working_bytes(size, algorithm),
            Self::Transfer(curve) => backend.transfer_working_bytes(size, algorithm, curve),
        }
    }
}

/// Limit demosaic workspace, including the full host mosaic and output, to
/// the allowance left by raw/codec admission. Native algorithms retain
/// precision.
pub struct MemoryLimitedBackend<'a> {
    pub inner: &'a dyn ComputeBackend,
    /// Whole frames and f32 tiles: mosaic, f32 RGB and backend workspace.
    pub workspace_limit: usize,
    /// When set, half output that does not fit whole is developed by
    /// [`ComputeBackend::try_develop`] in tiles that write binary16 RGB:
    /// the mosaic, half RGB and tile workspace must fit this allowance.
    pub half_tiles: Option<usize>,
    /// The curve frames are developed through. Resource queries then size
    /// tiles for the inner backend's transfer route, which may be cheaper
    /// than its generic route; a fallback always fits the same allowance.
    pub transfer: Option<&'a dyn DemosaicTransfer>,
    /// Set when the develop is cancelled: [`ComputeBackend::checkpoint`]
    /// then fails, between the develop's stages and between tiles.
    pub cancel: Option<&'a std::sync::atomic::AtomicBool>,
}
impl<'a> MemoryLimitedBackend<'a> {
    pub fn new(inner: &'a dyn ComputeBackend, workspace_limit: usize) -> Self {
        Self {
            inner,
            workspace_limit,
            half_tiles: None,
            transfer: None,
            cancel: None,
        }
    }
}
impl<'a> MemoryLimitedBackend<'a> {
    fn limit(&self, output: TileOutput) -> usize {
        match output {
            TileOutput::F32 => self.workspace_limit,
            TileOutput::Half => self.half_tiles.unwrap_or(self.workspace_limit),
        }
    }
    fn route(&self) -> Route<'a> {
        self.transfer.map_or(Route::Generic, Route::Transfer)
    }
    /// Whether frames of this size write half-float tiles, so their frame
    /// buffers are the mosaic and binary16 RGB.
    pub fn writes_half_tiles(&self, size: Size, algorithm: &dyn DemosaicAlgorithm) -> Result<bool> {
        Ok(matches!(
            self.plan(size, algorithm, self.half_tiles.is_some(), self.route())?,
            Plan::Tiles(_, _, TileOutput::Half)
        ))
    }
    fn plan(
        &self,
        size: Size,
        algorithm: &dyn DemosaicAlgorithm,
        half: bool,
        route: Route,
    ) -> Result<Plan> {
        Ok(self.plan_resolved(size, algorithm, half, route)?.plan)
    }
    fn plan_resolved(
        &self,
        size: Size,
        algorithm: &dyn DemosaicAlgorithm,
        half: bool,
        route: Route,
    ) -> Result<Planned<'a>> {
        ensure!(
            self.inner.supports(algorithm),
            "{} does not support {}",
            self.inner.name(),
            algorithm.name()
        );
        let output = if half && self.half_tiles.is_some() {
            TileOutput::Half
        } else {
            TileOutput::F32
        };
        let limit = self.limit(output);
        let generic = self.inner.working_bytes(size, algorithm)?;
        let full = route.working_bytes(self.inner, size, algorithm)?;
        let floor_for = |backend: &dyn ComputeBackend, untiled: usize, output| -> Result<Plan> {
            Ok(self
                .smallest_tiles_for(backend, size, algorithm, output)?
                .filter(|plan| plan.working_bytes() < untiled)
                .unwrap_or(Plan::Full(untiled)))
        };
        // A cheaper transfer route is taken only when its generic fallback,
        // re-planned after a device failure, still fits the same allowance:
        // whole frames fall back to f32 work, half tiles to host half tiles.
        let floor = |output| -> Result<Plan> {
            match self.inner.fallback_backend() {
                Some(fb) => match self.smallest_tiles_for(self.inner, size, algorithm, output)? {
                    Some(plan) if plan.working_bytes() < generic => Ok(plan),
                    _ => floor_for(fb, fb.working_bytes(size, algorithm)?, output),
                },
                None => floor_for(self.inner, generic, output),
            }
        };
        let fallback_fits = |output| -> Result<bool> {
            Ok(full >= generic || floor(output)?.working_bytes() <= self.limit(output))
        };
        if full <= self.workspace_limit
            && self.inner.validate_frame(size, algorithm).is_ok()
            && fallback_fits(TileOutput::F32)?
        {
            return Ok(Planned {
                backend: self.inner,
                plan: Plan::Full(full),
            });
        }
        let primary_tiles = Self::tile_plan_for(
            self.inner,
            size,
            algorithm,
            limit,
            output,
            route,
            size.width.max(size.height),
        );
        if let Ok(plan) = primary_tiles
            && fallback_fits(output)?
        {
            return Ok(Planned {
                backend: self.inner,
                plan,
            });
        }
        let Some(fb) = self.inner.fallback_backend() else {
            return match primary_tiles {
                // Nothing workable fits: report the smallest efficient requirement
                // of the fallback route, so admission states the real floor rather
                // than the untiled frame. Running it still fails the workspace check.
                Ok(_) => Ok(Planned {
                    backend: self.inner,
                    plan: floor(output)?,
                }),
                Err(_) if full > limit => Ok(Planned {
                    backend: self.inner,
                    plan: floor(output)?,
                }),
                Err(error) => Err(error),
            };
        };
        // Primary device limits rejected both whole-frame and every efficient
        // device tile (for example, live VRAM is exhausted). Plan for the host
        // fallback route instead of failing against the host workspace limit.
        if generic <= self.workspace_limit && fb.validate_frame(size, algorithm).is_ok() {
            return Ok(Planned {
                backend: self.inner,
                plan: Plan::Full(generic),
            });
        }
        let fb_full = fb.working_bytes(size, algorithm)?;
        if fb_full <= self.workspace_limit && fb.validate_frame(size, algorithm).is_ok() {
            return Ok(Planned {
                backend: fb,
                plan: Plan::Full(fb_full),
            });
        }
        match Self::tile_plan_for(
            fb,
            size,
            algorithm,
            limit,
            output,
            Route::Generic,
            size.width.max(size.height),
        ) {
            Ok(plan) => Ok(Planned { backend: fb, plan }),
            Err(_) if fb_full > limit => Ok(Planned {
                backend: fb,
                plan: floor_for(fb, fb_full, output)?,
            }),
            Err(error) => Err(error),
        }
    }
    /// The efficient layout with the least generic-route workspace, ignoring
    /// the limit.
    #[cfg(test)]
    fn smallest_tiles(
        &self,
        size: Size,
        algorithm: &dyn DemosaicAlgorithm,
        output: TileOutput,
    ) -> Result<Option<Plan>> {
        self.smallest_tiles_for(self.inner, size, algorithm, output)
    }
    fn smallest_tiles_for(
        &self,
        backend: &dyn ComputeBackend,
        size: Size,
        algorithm: &dyn DemosaicAlgorithm,
        output: TileOutput,
    ) -> Result<Option<Plan>> {
        let Some(halo) = algorithm.descriptor().halo else {
            return Ok(None);
        };
        let model = TileCost::DEFAULT;
        let host = size
            .pixels()
            .checked_mul(output.frame_bytes_per_pixel())
            .context("tiled host workspace overflow")?;
        let mut best: Option<Plan> = None;
        for width in candidate_widths(size, size.width.max(size.height)) {
            // Taller strips are more efficient: find the shortest efficient one.
            let efficient = |height| -> Result<bool> {
                Ok(TileLayout::new(size, Size::new(width, height)?, halo)?.is_efficient(model))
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
                || backend.validate_frame(source, algorithm).is_err()
            {
                continue;
            }
            let bytes = host
                .checked_add(backend.working_bytes(source, algorithm)?)
                .context("tiled workspace overflow")?;
            if best
                .as_ref()
                .is_none_or(|plan| bytes < plan.working_bytes())
            {
                best = Some(Plan::Tiles(layout, bytes, output));
            }
        }
        Ok(best)
    }
    fn tile_plan_for(
        backend: &dyn ComputeBackend,
        size: Size,
        algorithm: &dyn DemosaicAlgorithm,
        limit: usize,
        output: TileOutput,
        route: Route,
        max_side: usize,
    ) -> Result<Plan> {
        let halo = algorithm
            .descriptor()
            .halo
            .with_context(|| format!("{} has no validated tiling support", algorithm.name()))?;
        let model = TileCost::DEFAULT;
        let host = size
            .pixels()
            .checked_mul(output.frame_bytes_per_pixel())
            .context("tiled host workspace overflow")?;
        let fits = |width, height| -> Result<Option<Plan>> {
            let layout = TileLayout::new(size, Size::new(width, height)?, halo)?;
            let source = layout.maximum_source_size()?;
            let bytes = host
                .checked_add(route.working_bytes(backend, source, algorithm)?)
                .context("tiled workspace overflow")?;
            Ok((source.pixels() < size.pixels()
                && bytes <= limit
                && backend.validate_frame(source, algorithm).is_ok())
            .then_some(Plan::Tiles(layout, bytes, output)))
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
            if let Some(plan @ Plan::Tiles(layout, ..)) = fits(width, height)?
                && layout.is_efficient(model)
                && layout.cost(model) < score
            {
                score = layout.cost(model);
                best = Some(plan);
            }
        }
        best.with_context(|| format!("{} cannot fit full host images and efficient {halo}-pixel halo tiles within workspace limit {limit}", algorithm.name()))
    }
    /// Plan for the f32 entry points, which never write half tiles.
    fn f32_plan_resolved(
        &self,
        size: Size,
        algorithm: &dyn DemosaicAlgorithm,
        route: Route,
    ) -> Result<Planned<'a>> {
        let planned = self.plan_resolved(size, algorithm, false, route)?;
        ensure!(
            planned.plan.working_bytes() <= self.workspace_limit,
            "frame workspace {} exceeds workspace limit {}",
            planned.plan.working_bytes(),
            self.workspace_limit
        );
        Ok(planned)
    }
    /// Tiles for [`ComputeBackend::try_develop`]. Each tile finishes its
    /// colour, and binary16 rounding for half tiles, as it completes: on the
    /// device where the inner backend can, otherwise on the host. A tile the
    /// inner backend's transfer route declines falls back to host demosaic,
    /// unless that costs more than the plan allowed: the caller then re-plans.
    #[allow(clippy::too_many_arguments)]
    fn develop_tiles(
        &self,
        backend: &dyn ComputeBackend,
        algorithm: &dyn DemosaicAlgorithm,
        input: &CfaImage<Linear>,
        curve: &dyn DemosaicTransfer,
        color: &PixelColor,
        plan: Plan,
        plan_route: Route,
        route: &mut trace::Route,
    ) -> Result<Developed> {
        let Plan::Tiles(layout, bytes, output) = plan else {
            anyhow::bail!("tiled output is assembled from tiles");
        };
        let limit = self.limit(output);
        ensure!(
            bytes <= limit,
            "frame workspace {bytes} exceeds workspace limit {limit}"
        );
        let source = layout.maximum_source_size()?;
        let planned = plan_route.working_bytes(backend, source, algorithm)?;
        let develop_output = match output {
            TileOutput::F32 => Output::Float,
            TileOutput::Half => Output::Half,
        };
        let tiles = Tiles::default();
        let timing = route.timing;
        let render = |tile: CfaImage<Linear>| -> Result<Developed> {
            self.checkpoint()?;
            let mut fused = trace::Route::timed(timing);
            if let Some(developed) = backend.try_develop_resident(
                algorithm,
                &tile,
                curve,
                color,
                develop_output.clone(),
                None,
                &mut fused,
            )? {
                tiles.add(fused);
                return Ok(developed);
            }
            let mut transfer = trace::Route::timed(timing);
            Ok(Developed::Rgb(
                match backend.try_demosaic_with_transfer(algorithm, &tile, curve, &mut transfer)? {
                    Some(mut rgb) => {
                        tiles.add(transfer.after(fused));
                        color.apply(&mut rgb)?;
                        rgb
                    }
                    None => {
                        ensure!(
                            backend.working_bytes(source, algorithm)? <= planned,
                            BackendChanged
                        );
                        let encoded = crate::transfer::encode_bayer(tile, curve);
                        let mut host = trace::Route::timed(timing);
                        let rgb = backend.demosaic_routed(algorithm, &encoded, &mut host)?;
                        tiles.add(host.after(transfer.after(fused)));
                        color.apply_encoded(rgb, curve)?
                    }
                },
            ))
        };
        let developed = self.run_plan(
            backend,
            algorithm,
            input.size(),
            plan,
            plan_route,
            |layout| {
                let layout = layout.context("tiled output is assembled from tiles")?;
                tiles.reset();
                Ok(match output {
                    TileOutput::F32 => Developed::Rgb(layout.render_checked(input, |tile| {
                        match render(tile)? {
                            Developed::Rgb(rgb) => Ok(rgb),
                            Developed::Half(_) => anyhow::bail!("f32 tile returned half samples"),
                            Developed::Gpu(_) => anyhow::bail!("f32 tile stayed on the GPU"),
                            Developed::Video(_) => anyhow::bail!("f32 tile became Y'CbCr"),
                        }
                    })?),
                    TileOutput::Half => Developed::Half(
                        layout.render_half(input, |tile| render(tile)?.into_half())?,
                    ),
                })
            },
        )?;
        *route = tiles.route();
        Ok(developed)
    }
}
/// Where a frame's tiles ran, one route per tile, for the last attempt.
#[derive(Default)]
struct Tiles(std::cell::RefCell<Option<trace::Route>>);
impl Tiles {
    fn add(&self, tile: trace::Route) {
        let mut tiles = self.0.borrow_mut();
        *tiles = Some(match tiles.take() {
            Some(route) => route.join(tile),
            None => tile,
        });
    }
    /// Start a new attempt.
    fn reset(&self) {
        self.0.take();
    }
    fn route(&self) -> trace::Route {
        self.0.take().unwrap_or_default().tiled()
    }
}
impl ComputeBackend for MemoryLimitedBackend<'_> {
    fn checkpoint(&self) -> Result<()> {
        let cancelled = self
            .cancel
            .is_some_and(|cancel| cancel.load(std::sync::atomic::Ordering::Relaxed));
        ensure!(!cancelled, crate::scheduling::Cancelled);
        Ok(())
    }
    /// The axial CA pass is a standalone call on the whole mosaic, outside the
    /// demosaic's tiles and allowance.
    fn try_axial_ca_mosaic(
        &self,
        mosaic: &CfaImage<Linear>,
        clipping: [f32; 3],
        settings: &crate::axial_ca::Settings,
        route: &mut trace::Route,
    ) -> Result<Option<(crate::image::Plane, Option<crate::backend::Resident>)>> {
        self.inner
            .try_axial_ca_mosaic(mosaic, clipping, settings, route)
    }
    fn axial_ca_bytes(&self, size: Size, settings: &crate::axial_ca::Settings) -> Option<usize> {
        self.inner.axial_ca_bytes(size, settings)
    }
    /// A whole frame in the device's own lease, admitted by the device,
    /// outside the demosaic's allowance.
    fn try_develop_braw(
        &self,
        sample: &[u8],
        params: &braw_rs::reconstruct::CameraParams,
        crop: braw_rs::reconstruct::Rect,
        route: &mut trace::Route,
    ) -> Result<Option<crate::backend::DecoderPlanes>> {
        self.inner.try_develop_braw(sample, params, crop, route)
    }
    fn develops_deferred(&self) -> bool {
        self.inner.develops_deferred()
    }
    fn develops_sparse(&self) -> bool {
        self.inner.develops_sparse()
    }
    /// Whole frames in the device's own leases.
    fn try_park_mosaic(
        &self,
        job: crate::backend::MosaicJob<'_>,
        sampling: Option<&crate::backend::ClipSampling>,
        route: &mut trace::Route,
    ) -> Result<Option<crate::backend::ParkedMosaic>> {
        self.inner.try_park_mosaic(job, sampling, route)
    }
    fn try_gather_tiles(
        &self,
        resident: &crate::backend::Resident,
        tiles: &crate::backend::HotTiles,
        route: &mut trace::Route,
    ) -> Result<Option<crate::image::Plane>> {
        self.inner.try_gather_tiles(resident, tiles, route)
    }
    fn develops_sparse_rgb(&self) -> bool {
        self.inner.develops_sparse_rgb()
    }
    /// Whole frames in the device's own leases, as the deferred develop.
    fn try_park_rgb(
        &self,
        job: &crate::backend::DecodeJob,
        orientation: crate::image::Orientation,
        route: &mut trace::Route,
    ) -> Result<Option<crate::backend::ParkedRgb>> {
        self.inner.try_park_rgb(job, orientation, route)
    }
    fn try_gather_rgb_tiles(
        &self,
        resident: &crate::backend::Resident,
        tiles: &crate::backend::RgbHotTiles,
        route: &mut trace::Route,
    ) -> Result<Option<crate::image::RgbImage<crate::image::Linear>>> {
        self.inner.try_gather_rgb_tiles(resident, tiles, route)
    }
    fn try_develop_parked_rgb(
        &self,
        resident: &crate::backend::Resident,
        image: &crate::image::RgbImage<crate::image::Linear>,
        color: &PixelColor,
        output: Output,
        correction: Option<crate::lateral_ca::Correction>,
        post: Option<crate::postfilter::RgbPostFilter>,
        route: &mut trace::Route,
    ) -> Result<Option<crate::backend::GpuDeveloped>> {
        self.inner
            .try_develop_parked_rgb(resident, image, color, output, correction, post, route)
    }
    /// A whole frame in the device's own lease.
    fn try_decode_mosaic(
        &self,
        job: crate::backend::MosaicJob<'_>,
        route: &mut trace::Route,
    ) -> Result<Option<crate::backend::DecodedMosaic>> {
        self.inner.try_decode_mosaic(job, route)
    }
    /// A whole frame in the device's own lease, as the Blackmagic RAW decode.
    fn try_develop_deferred(
        &self,
        job: &crate::backend::DecodeJob,
        orientation: crate::image::Orientation,
        color: &PixelColor,
        output: Output,
        correction: Option<crate::lateral_ca::Correction>,
        post: Option<crate::postfilter::RgbPostFilter>,
        route: &mut trace::Route,
    ) -> Result<Option<crate::backend::GpuDeveloped>> {
        self.inner
            .try_develop_deferred(job, orientation, color, output, correction, post, route)
    }
    fn solve_laplacian(
        &self,
        system: &crate::laplacian::Hierarchy,
        budget: crate::laplacian::Budget,
        route: &mut trace::Route,
    ) -> Result<Vec<f32>> {
        self.inner.solve_laplacian(system, budget, route)
    }

    fn supports_transfer(
        &self,
        algorithm: &dyn DemosaicAlgorithm,
        curve: &dyn DemosaicTransfer,
    ) -> bool {
        self.inner.supports_transfer(algorithm, curve)
    }
    fn try_demosaic_with_transfer(
        &self,
        algorithm: &dyn DemosaicAlgorithm,
        input: &CfaImage<Linear>,
        curve: &dyn DemosaicTransfer,
        route: &mut trace::Route,
    ) -> Result<Option<RgbImage<Linear>>> {
        if !self.inner.supports_transfer(algorithm, curve) {
            return Ok(None);
        }
        let planned = self.f32_plan_resolved(input.size(), algorithm, Route::Transfer(curve))?;
        if !planned.backend.supports_transfer(algorithm, curve) {
            return Ok(None);
        }
        match self.transfer_with_backend(
            planned.backend,
            planned.plan,
            algorithm,
            input,
            curve,
            route,
        ) {
            Ok(rgb) => Ok(Some(rgb)),
            // The caller re-plans the host route with its own costs.
            Err(error) if error.downcast_ref::<TransferUnavailable>().is_some() => Ok(None),
            Err(error) => Err(error),
        }
    }
    fn try_develop(
        &self,
        algorithm: &dyn DemosaicAlgorithm,
        input: &CfaImage<Linear>,
        curve: &dyn DemosaicTransfer,
        color: &PixelColor,
        output: Output,
    ) -> Result<Option<Developed>> {
        self.try_develop_resident(
            algorithm,
            input,
            curve,
            color,
            output,
            None,
            &mut trace::Route::default(),
        )
    }
    /// Whole frames use the inner backend's fused path, if any, with the
    /// GPU copy `resident` names. Tiles finish each tile's colour, and
    /// binary16 rounding for half tiles, as it completes.
    fn try_develop_resident(
        &self,
        algorithm: &dyn DemosaicAlgorithm,
        input: &CfaImage<Linear>,
        curve: &dyn DemosaicTransfer,
        color: &PixelColor,
        output: Output,
        resident: Option<&crate::backend::Resident>,
        route: &mut trace::Route,
    ) -> Result<Option<Developed>> {
        let half = output.half_fallback();
        // A device failure mid-frame changes the inner backend's costs; plan
        // once more for the host route within the same allowance.
        for retry in [false, true] {
            let plan_route = if retry {
                Route::Generic
            } else {
                Route::Transfer(curve)
            };
            let planned = self.plan_resolved(input.size(), algorithm, half, plan_route)?;
            match planned.plan {
                Plan::Full(bytes) => {
                    // A whole frame over the limit is only a reported floor:
                    // the f32 path fails it with the workspace check.
                    if retry
                        || bytes > self.workspace_limit
                        || !planned.backend.supports_transfer(algorithm, curve)
                    {
                        return Ok(None);
                    }
                    return planned.backend.try_develop_resident(
                        algorithm, input, curve, color, output, resident, route,
                    );
                }
                // Tiles upload the host's samples, which a sparse frame
                // does not have in full.
                Plan::Tiles(..) if resident.is_some_and(crate::backend::Resident::is_sparse) => {
                    return Err(crate::backend::SparseDeclined.into());
                }
                Plan::Tiles(..) => match self.develop_tiles(
                    planned.backend,
                    algorithm,
                    input,
                    curve,
                    color,
                    planned.plan,
                    plan_route,
                    route,
                ) {
                    Err(error) if !retry && error.downcast_ref::<BackendChanged>().is_some() => {}
                    result => return result.map(Some),
                },
            }
        }
        unreachable!("the second attempt returns")
    }
    /// Whole frames only: the measurement needs the whole analysis
    /// rectangle, so a frame that does not fit takes the host route.
    fn try_develop_lateral_ca(
        &self,
        algorithm: &dyn DemosaicAlgorithm,
        input: &CfaImage<Linear>,
        curve: &dyn DemosaicTransfer,
        color: &PixelColor,
        output: Output,
        correction: crate::lateral_ca::Correction,
        route: &mut trace::Route,
    ) -> Result<Option<Developed>> {
        let size = input.size();
        let Some(extra) = self.inner.lateral_ca_bytes(size, algorithm, curve) else {
            return Ok(None);
        };
        let bytes = self
            .inner
            .transfer_working_bytes(size, algorithm, curve)?
            .saturating_add(extra);
        if bytes > self.workspace_limit || self.inner.validate_frame(size, algorithm).is_err() {
            return Ok(None);
        }
        self.inner
            .try_develop_lateral_ca(algorithm, input, curve, color, output, correction, route)
    }
    fn lateral_ca_bytes(
        &self,
        size: Size,
        algorithm: &dyn DemosaicAlgorithm,
        curve: &dyn DemosaicTransfer,
    ) -> Option<usize> {
        self.inner.lateral_ca_bytes(size, algorithm, curve)
    }
    /// Whole frames only, as [`Self::mosaic_lateral_ca_bytes`] promised.
    fn try_develop_mosaic_lateral_ca(
        &self,
        algorithm: &dyn DemosaicAlgorithm,
        input: &CfaImage<Linear>,
        curve: &dyn DemosaicTransfer,
        color: &PixelColor,
        output: Output,
        correction: &crate::lateral_ca::mosaic::MosaicCorrection,
        route: &mut trace::Route,
    ) -> Result<Option<Developed>> {
        if self
            .mosaic_lateral_ca_bytes(input.size(), algorithm, curve)
            .is_none()
        {
            return Ok(None);
        }
        self.inner.try_develop_mosaic_lateral_ca(
            algorithm, input, curve, color, output, correction, route,
        )
    }
    /// The inner backend's, when the whole frame with it fits the allowance:
    /// the correction does not run per tile, so a frame that would tile is
    /// corrected on the host in its highlight stage instead.
    fn mosaic_lateral_ca_bytes(
        &self,
        size: Size,
        algorithm: &dyn DemosaicAlgorithm,
        curve: &dyn DemosaicTransfer,
    ) -> Option<usize> {
        let extra = self.inner.mosaic_lateral_ca_bytes(size, algorithm, curve)?;
        let bytes = self
            .inner
            .transfer_working_bytes(size, algorithm, curve)
            .ok()?
            .saturating_add(extra);
        (bytes <= self.workspace_limit && self.inner.validate_frame(size, algorithm).is_ok())
            .then_some(extra)
    }
    fn name(&self) -> &'static str {
        self.inner.name()
    }
    fn supports(&self, algorithm: &dyn DemosaicAlgorithm) -> bool {
        self.inner.supports(algorithm)
    }
    fn working_bytes(&self, size: Size, algorithm: &dyn DemosaicAlgorithm) -> Result<usize> {
        Ok(self
            .plan(size, algorithm, self.half_tiles.is_some(), self.route())?
            .working_bytes())
    }
    fn resources(&self, size: Size, algorithm: &dyn DemosaicAlgorithm) -> Result<ResourceEstimate> {
        let planned =
            self.plan_resolved(size, algorithm, self.half_tiles.is_some(), self.route())?;
        match planned.plan {
            Plan::Full(_) => planned.backend.resources(size, algorithm),
            Plan::Tiles(layout, _, output) => {
                let source = layout.maximum_source_size()?;
                let inner = planned.backend.resources(source, algorithm)?;
                Ok(ResourceEstimate {
                    host_bytes: size.pixels() * output.frame_bytes_per_pixel(),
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
        input: &CfaImage<Interpolation>,
    ) -> Result<RgbImage<Interpolation>> {
        self.demosaic_routed(algorithm, input, &mut trace::Route::default())
    }
    fn demosaic_routed(
        &self,
        algorithm: &dyn DemosaicAlgorithm,
        input: &CfaImage<Interpolation>,
        route: &mut trace::Route,
    ) -> Result<RgbImage<Interpolation>> {
        let planned = self.f32_plan_resolved(input.size(), algorithm, Route::Generic)?;
        self.demosaic_with_backend(planned.backend, planned.plan, algorithm, input, route)
    }
}

impl MemoryLimitedBackend<'_> {
    /// Tiles for a frame the inner backend could not fit whole: the
    /// tallest efficient tiles within this allowance and the device's live
    /// limits, each side at most half the frame's. `curve` selects the
    /// transfer route. Executors run the plan with the `*_with` methods.
    pub fn retry_plan(
        &self,
        size: Size,
        algorithm: &dyn DemosaicAlgorithm,
        curve: Option<&dyn DemosaicTransfer>,
    ) -> Result<Plan> {
        self.retry_route_plan(
            size,
            algorithm,
            curve.map_or(Route::Generic, Route::Transfer),
        )
    }
    /// [`ComputeBackend::try_develop`] by `plan`, each tile coloured as it
    /// completes.
    pub fn develop_with(
        &self,
        plan: Plan,
        algorithm: &dyn DemosaicAlgorithm,
        input: &CfaImage<Linear>,
        curve: &dyn DemosaicTransfer,
        color: &PixelColor,
        route: &mut trace::Route,
    ) -> Result<Developed> {
        self.develop_tiles(
            self.inner,
            algorithm,
            input,
            curve,
            color,
            plan,
            Route::Transfer(curve),
            route,
        )
    }
    /// [`ComputeBackend::try_demosaic_with_transfer`] by `plan`.
    pub fn transfer_with(
        &self,
        plan: Plan,
        algorithm: &dyn DemosaicAlgorithm,
        input: &CfaImage<Linear>,
        curve: &dyn DemosaicTransfer,
        route: &mut trace::Route,
    ) -> Result<RgbImage<Linear>> {
        self.transfer_with_backend(self.inner, plan, algorithm, input, curve, route)
    }
    fn transfer_with_backend(
        &self,
        backend: &dyn ComputeBackend,
        plan: Plan,
        algorithm: &dyn DemosaicAlgorithm,
        input: &CfaImage<Linear>,
        curve: &dyn DemosaicTransfer,
        route: &mut trace::Route,
    ) -> Result<RgbImage<Linear>> {
        let tiles = Tiles::default();
        let mut whole = None;
        let timing = route.timing;
        let rgb = self.run_plan(
            backend,
            algorithm,
            input.size(),
            plan,
            Route::Transfer(curve),
            |layout| {
                tiles.reset();
                let render = |tile: &CfaImage<Linear>| {
                    let mut part = trace::Route::timed(timing);
                    let rgb = backend
                        .try_demosaic_with_transfer(algorithm, tile, curve, &mut part)?
                        .ok_or(TransferUnavailable)?;
                    tiles.add(part);
                    Ok(rgb)
                };
                match layout {
                    None => {
                        let mut part = trace::Route::timed(timing);
                        let rgb = backend
                            .try_demosaic_with_transfer(algorithm, input, curve, &mut part)?
                            .ok_or(TransferUnavailable)?;
                        whole = Some(part);
                        Ok(rgb)
                    }
                    Some(layout) => layout.render(input, render),
                }
            },
        )?;
        *route = whole.unwrap_or_else(|| tiles.route());
        Ok(rgb)
    }
    /// [`ComputeBackend::demosaic`] by `plan`.
    pub fn demosaic_with(
        &self,
        plan: Plan,
        algorithm: &dyn DemosaicAlgorithm,
        input: &CfaImage<Interpolation>,
        route: &mut trace::Route,
    ) -> Result<RgbImage<Interpolation>> {
        self.demosaic_with_backend(self.inner, plan, algorithm, input, route)
    }
    fn demosaic_with_backend(
        &self,
        backend: &dyn ComputeBackend,
        plan: Plan,
        algorithm: &dyn DemosaicAlgorithm,
        input: &CfaImage<Interpolation>,
        route: &mut trace::Route,
    ) -> Result<RgbImage<Interpolation>> {
        let tiles = Tiles::default();
        let mut whole = None;
        let timing = route.timing;
        let rgb = self.run_plan(
            backend,
            algorithm,
            input.size(),
            plan,
            Route::Generic,
            |layout| match layout {
                None => {
                    let mut part = trace::Route::timed(timing);
                    let rgb = backend.demosaic_routed(algorithm, input, &mut part)?;
                    whole = Some(part);
                    Ok(rgb)
                }
                Some(layout) => {
                    tiles.reset();
                    layout.render(input, |tile| {
                        let mut part = trace::Route::timed(timing);
                        let rgb = backend.demosaic_routed(algorithm, tile, &mut part)?;
                        tiles.add(part);
                        Ok(rgb)
                    })
                }
            },
        )?;
        *route = whole.unwrap_or_else(|| tiles.route());
        Ok(rgb)
    }
    fn retry_route_plan(
        &self,
        size: Size,
        algorithm: &dyn DemosaicAlgorithm,
        route: Route,
    ) -> Result<Plan> {
        let limit = self
            .workspace_limit
            .min(route.working_bytes(self.inner, size, algorithm)?);
        Self::tile_plan_for(
            self.inner,
            size,
            algorithm,
            limit,
            TileOutput::F32,
            route,
            size.width.max(size.height).div_ceil(2),
        )
    }
    /// Run `attempt` with the whole frame (`None`) or a tile layout, retrying
    /// smaller tiles after a backend memory failure.
    fn run_plan<T>(
        &self,
        backend: &dyn ComputeBackend,
        algorithm: &dyn DemosaicAlgorithm,
        size: Size,
        plan: Plan,
        route: Route,
        mut attempt: impl FnMut(Option<TileLayout>) -> Result<T>,
    ) -> Result<T> {
        let output = match plan {
            Plan::Tiles(_, _, output) => output,
            Plan::Full(_) => TileOutput::F32,
        };
        let limit = plan.working_bytes().min(self.limit(output));
        let mut next_side = size.width.max(size.height).div_ceil(2);
        let mut current = plan;
        loop {
            let previous_pixels = match &current {
                Plan::Full(_) => size.pixels(),
                Plan::Tiles(layout, ..) => layout.maximum_source_size()?.pixels(),
            };
            let result = match current {
                Plan::Full(_) => attempt(None),
                Plan::Tiles(layout, ..) => {
                    next_side = layout
                        .interior
                        .width
                        .max(layout.interior.height)
                        .div_ceil(2);
                    attempt(Some(layout))
                }
            };
            match result {
                Ok(rgb) => return Ok(rgb),
                Err(error)
                    if backend.is_memory_error(&error) && algorithm.descriptor().halo.is_some() =>
                {
                    backend.release_workspace();
                    let Ok(smaller) = Self::tile_plan_for(
                        backend, size, algorithm, limit, output, route, next_side,
                    ) else {
                        return Err(error);
                    };
                    // No retry can allocate more than the admitted workspace.
                    if let Plan::Tiles(layout, ..) = &smaller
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

/// The inner backend switched to a costlier route mid-frame.
#[derive(Debug)]
struct BackendChanged;
impl std::fmt::Display for BackendChanged {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("backend fell back to a route this tile plan cannot afford")
    }
}
impl std::error::Error for BackendChanged {}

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
    use crate::backend::{DemosaicAlgorithm, Descriptor};
    use crate::image::CfaKind;
    use crate::transfer::DemosaicTransfer;
    /// A wide-halo algorithm, so efficient tiles are much larger than the halo.
    struct WideHalo;
    static WIDE: WideHalo = WideHalo;
    impl DemosaicAlgorithm for WideHalo {
        fn name(&self) -> &'static str {
            "wide-halo"
        }
        fn descriptor(&self) -> Descriptor {
            Descriptor {
                halo: Some(320),
                scratch_bytes_per_pixel: 384,
                cfa: CfaKind::Bayer,
                device: None,
                downsample: 1,
                linear: false,
            }
        }
        fn run_cpu(&self, _: &CfaImage<Interpolation>) -> Result<RgbImage<Interpolation>> {
            unreachable!("geometry only")
        }
    }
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
            _: &CfaImage<Interpolation>,
        ) -> Result<RgbImage<Interpolation>> {
            unreachable!("geometry only")
        }
    }
    #[test]
    fn constrained_tiles_exceed_2048_and_reduce_halo_work() {
        let size = Size::new(6064, 4042).unwrap();
        let limited = MemoryLimitedBackend::new(&DeviceLimit, 4 * 1024 * 1024 * 1024);
        let Plan::Tiles(layout, ..) = limited.plan(size, &WIDE, false, Route::Generic).unwrap()
        else {
            panic!("device cap requires tiles")
        };
        assert!(layout.interior.width > 2048 || layout.interior.height > 2048);
        assert!(layout.maximum_source_size().unwrap().pixels() <= 12_000_000);
        let old = TileLayout::new(
            size,
            Size::new(2048, 2048).unwrap(),
            WIDE.descriptor().halo.unwrap(),
        )
        .unwrap();
        assert!(layout.processed_pixels() < old.processed_pixels());
        assert_eq!(old.tile_count(), 6);
    }
    #[test]
    fn workspace_too_small_for_efficient_tiles_is_not_tiled() {
        let size = Size::new(6064, 4042).unwrap();
        let host = size.pixels() * 16;
        let source = |side: usize| DeviceLimit.working_bytes(Size::new(side, side).unwrap(), &WIDE);
        // Room for ~100-pixel sources only, against a 320-pixel halo:
        // many times the halo work and thousands of dispatches. Admission
        // must see the frame as too large, needing its smallest efficient
        // tiles rather than the untiled frame.
        let tiny = MemoryLimitedBackend::new(&DeviceLimit, host + source(100).unwrap());
        let Plan::Tiles(floor, needed, _) = tiny.plan(size, &WIDE, false, Route::Generic).unwrap()
        else {
            panic!("report the smallest efficient tiles")
        };
        assert!(floor.is_efficient(TileCost::DEFAULT));
        assert!(needed > tiny.workspace_limit);
        assert!(needed < DeviceLimit.working_bytes(size, &WIDE).unwrap());
        assert_eq!(tiny.working_bytes(size, &WIDE).unwrap(), needed);
        let input = CfaImage::new(
            Plane::new(size, vec![0.5; size.pixels()]).unwrap(),
            crate::image::BayerPattern::Rggb,
        )
        .unwrap();
        assert!(tiny.demosaic(&WIDE, &input).is_err());
        // The reported floor is sufficient on its own.
        let floor = MemoryLimitedBackend::new(&DeviceLimit, needed);
        assert!(
            matches!(floor.plan(size, &WIDE, false, Route::Generic).unwrap(), Plan::Tiles(_, bytes, _) if bytes <= needed)
        );
        let roomy = MemoryLimitedBackend::new(&DeviceLimit, host + source(3400).unwrap());
        let Plan::Tiles(layout, bytes, _) = roomy.plan(size, &WIDE, false, Route::Generic).unwrap()
        else {
            panic!("efficient tiles fit")
        };
        assert!(bytes <= roomy.workspace_limit);
        assert!(layout.is_efficient(TileCost::DEFAULT));
        assert!(layout.cost(TileCost::DEFAULT) < size.pixels() * 8);
    }
    /// A device whose transfer route costs half its generic route, which
    /// includes a host fallback.
    struct CheapTransfer;
    impl ComputeBackend for CheapTransfer {
        fn name(&self) -> &'static str {
            "cheap-transfer"
        }
        fn supports(&self, _: &dyn DemosaicAlgorithm) -> bool {
            true
        }
        fn supports_transfer(&self, _: &dyn DemosaicAlgorithm, _: &dyn DemosaicTransfer) -> bool {
            true
        }
        fn working_bytes(&self, size: Size, _: &dyn DemosaicAlgorithm) -> Result<usize> {
            Ok(size.pixels() * 240)
        }
        fn transfer_working_bytes(
            &self,
            size: Size,
            _: &dyn DemosaicAlgorithm,
            _: &dyn DemosaicTransfer,
        ) -> Result<usize> {
            Ok(size.pixels() * 120)
        }
        fn demosaic(
            &self,
            _: &dyn DemosaicAlgorithm,
            _: &CfaImage<Interpolation>,
        ) -> Result<RgbImage<Interpolation>> {
            unreachable!("geometry only")
        }
    }
    #[test]
    fn transfer_tiles_use_their_route_cost_but_keep_a_fallback() {
        use crate::{algorithms::MLRI, transfer::LOG};
        let size = Size::new(6064, 4042).unwrap();
        let host = size.pixels() * FRAME_BUFFER_BYTES_PER_PIXEL;
        let limited = |workspace_limit, transfer| MemoryLimitedBackend {
            inner: &CheapTransfer,
            workspace_limit,
            half_tiles: None,
            transfer,
            cancel: None,
        };
        let source = |plan: Plan| match plan {
            Plan::Tiles(layout, ..) => layout.maximum_source_size().unwrap().pixels(),
            Plan::Full(_) => size.pixels(),
        };
        let generic_floor = limited(0, None).working_bytes(size, &MLRI).unwrap();
        // The route's own cost buys larger tiles from the same allowance.
        let roomy = host + 120 * 4_000_000;
        let device = limited(roomy, Some(&LOG)).plan(size, &MLRI, false, Route::Transfer(&LOG));
        let fallback = limited(roomy, None).plan(size, &MLRI, false, Route::Generic);
        assert!(source(device.unwrap()) > source(fallback.unwrap()) * 3 / 2);
        // Between the two floors the device route alone would fit, but a
        // device failure could not re-plan efficient host tiles: refuse it,
        // reporting the fallback's floor.
        let smallest = source(
            limited(0, None)
                .smallest_tiles(size, &MLRI, TileOutput::F32)
                .unwrap()
                .unwrap(),
        );
        assert_eq!(generic_floor, host + 240 * smallest);
        let between = limited(host + 180 * smallest, Some(&LOG));
        assert_eq!(between.working_bytes(size, &MLRI).unwrap(), generic_floor);
        assert!(
            limited(generic_floor, Some(&LOG))
                .working_bytes(size, &MLRI)
                .unwrap()
                <= generic_floor
        );
    }
    #[test]
    fn small_frames_may_use_many_tiles() {
        let size = Size::new(101, 99).unwrap();
        let layout = TileLayout::new(size, Size::new(20, 20).unwrap(), 3).unwrap();
        assert_eq!(layout.tile_count(), 30);
        assert!(layout.is_efficient(TileCost::DEFAULT));
        // Halo work and per-tile overhead rule out 64-pixel MLRI tiles,
        // measured at 31 times the 24.5 MP full-frame GPU time; 128-pixel
        // tiles (10 times) remain a slow alternative to failing.
        let large = Size::new(6064, 4042).unwrap();
        let layout = TileLayout::new(large, Size::new(64, 64).unwrap(), 27).unwrap();
        assert!(!layout.is_efficient(TileCost::DEFAULT));
        let layout = TileLayout::new(large, Size::new(128, 128).unwrap(), 27).unwrap();
        assert!(layout.is_efficient(TileCost::DEFAULT));
    }
}
