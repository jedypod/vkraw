//! Extensible highlight reconstruction on the linear mosaic, before demosaic,
//! or on sources stored demosaiced, before white balance.
use crate::{
    backend::{ComputeBackend, Setting},
    image::{CfaImage, CfaKind, Linear, Rect, RgbImage},
    laplacian::{Budget, Hierarchy},
    trace::Route,
};
use anyhow::Result;
use std::sync::{Arc, Mutex, PoisonError};
pub mod clipping;
mod gainmatch;
pub use gainmatch::{GAINMATCH, GainMatch};
pub mod rhi;
pub use rhi::{RHI, Rhi};
/// The image-wide Laplacian solves of one highlight stage, on the develop's
/// backend. It joins where its solves ran, for the frame's highlight step:
/// a method solves from inside its stage, so the route cannot come back
/// through the method. One per stage call, never shared between frames.
pub struct Solver<'a> {
    backend: &'a dyn ComputeBackend,
    /// Whether solves ask for GPU timing.
    timing: bool,
    /// Every solve's route joined; None before the first.
    route: Mutex<Option<Route>>,
}
impl<'a> Solver<'a> {
    pub fn new(backend: &'a dyn ComputeBackend) -> Self {
        Self::timed(backend, false)
    }
    /// A solver whose solves ask the backend for GPU timing when `timing`
    /// is set ([`Route::timing`]).
    pub fn timed(backend: &'a dyn ComputeBackend, timing: bool) -> Self {
        Self {
            backend,
            timing,
            route: Mutex::new(None),
        }
    }
    /// Solve `system` on the backend ([`ComputeBackend::solve_laplacian`]).
    pub fn solve(&self, system: &Hierarchy, budget: Budget) -> Result<Vec<f32>> {
        let mut route = Route::timed(self.timing);
        let solution = self.backend.solve_laplacian(system, budget, &mut route)?;
        let mut joined = self.route.lock().unwrap_or_else(PoisonError::into_inner);
        *joined = Some(match joined.take() {
            Some(earlier) => earlier.join(route),
            None => route,
        });
        Ok(solution)
    }
    /// Where the solves so far ran; a stage without one ran on the CPU.
    pub fn route(&self) -> Route {
        self.route
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone()
            .unwrap_or_default()
    }
}
/// What [`HighlightReconstruction::solve_cfa`] leaves for
/// [`HighlightReconstruction::finish_cfa`].
#[derive(Clone)]
pub struct Repair {
    /// Where each colour's blend ends.
    levels: [f32; 3],
    /// Repaired photosites and their blend weights.
    sites: Arc<Vec<(usize, f32)>>,
}
impl Repair {
    fn new(levels: [f32; 3], sites: Vec<(usize, f32)>) -> Self {
        Self {
            levels,
            sites: Arc::new(sites),
        }
    }
    fn levels(&self) -> [f32; 3] {
        self.levels
    }
    pub(crate) fn sites(&self) -> &[(usize, f32)] {
        &self.sites
    }
    pub(crate) fn bytes(&self) -> usize {
        std::mem::size_of_val(self.sites())
    }
}
pub trait HighlightReconstruction: Send + Sync {
    /// Stable identifier.
    fn name(&self) -> &'static str;
    /// Short presentation name; defaults to the identifier.
    fn label(&self) -> &'static str {
        self.name()
    }
    /// One-sentence summary for choosers and tooltips.
    fn description(&self) -> &'static str {
        ""
    }
    /// Adjustable settings, in the order [`Self::configure`] takes values.
    fn settings(&self) -> &'static [Setting] {
        &[]
    }
    /// This method's current setting values, in [`Self::settings`] order.
    fn setting_values(&self) -> Vec<f64> {
        self.settings().iter().map(|s| s.default).collect()
    }
    /// A configured instance from validated `values` ([`Self::settings`]
    /// order). Registered methods implement it so applications can build
    /// them generically.
    fn configure(&self, _values: &[f64]) -> Result<Method> {
        anyhow::bail!("highlight method {} cannot be configured", self.name())
    }
    /// Whether development should prepare scene-derived clipping references.
    fn uses_clipping(&self) -> bool {
        true
    }
    /// Whether the result depends on the `gains` [`Self::apply_cfa`] and
    /// [`Self::apply_rgb`] receive. When it does not, a white balance edit
    /// can reuse the repaired frame.
    fn uses_white_balance(&self) -> bool {
        true
    }
    /// The fraction of a colour's clip level from which the CFA stage treats
    /// a photosite as clipped and may rewrite it; None when the method has no
    /// CFA stage. Corrections that resample the mosaic ahead of the stage
    /// keep such photosites clipped and never raise others across the level.
    fn cfa_clip_fraction(&self) -> Option<f32> {
        None
    }
    /// Host scratch per photosite that admission reserves for
    /// [`Self::apply_cfa`] before the frame is decoded.
    fn scratch_bytes_per_pixel(&self) -> usize {
        0
    }
    /// Whether the linear CFA stage can run on a `kind` sensor.
    fn supports(&self, kind: CfaKind) -> bool {
        kind == CfaKind::Bayer
    }
    /// The linear CFA stage, before the demosaic transfer. `area` is the
    /// sensor's active area: photosites outside it are not image and must not
    /// inform repairs; methods that work per photosite may ignore it.
    /// `clipping` is in camera space; `gains` are the selected downstream
    /// white balance. `solver` executes image-wide solves. Returns
    /// metadata measured from this frame (such as levels the method
    /// estimated), or None when the method has no CFA stage.
    fn apply_cfa(
        &self,
        _image: &mut CfaImage<Linear>,
        _area: Rect,
        _clipping: [f32; 3],
        _gains: [f32; 3],
        _solver: &Solver<'_>,
    ) -> Result<Option<Vec<(String, String)>>> {
        Ok(None)
    }
    /// The part of [`Self::apply_cfa`] that does not read the gains, for a
    /// method that can resume after it; None otherwise. Followed by
    /// [`Self::finish_cfa`], the two equal one [`Self::apply_cfa`].
    fn solve_cfa(
        &self,
        _image: &mut CfaImage<Linear>,
        _area: Rect,
        _clipping: [f32; 3],
        _solver: &Solver<'_>,
    ) -> Result<Option<Repair>> {
        Ok(None)
    }
    /// The rest of [`Self::apply_cfa`] after [`Self::solve_cfa`] returned
    /// `repair`.
    fn finish_cfa(
        &self,
        _image: &mut CfaImage<Linear>,
        _area: Rect,
        _clipping: [f32; 3],
        _gains: [f32; 3],
        _repair: &Repair,
    ) -> Result<Option<Vec<(String, String)>>> {
        anyhow::bail!("highlight method {} has no solve stage", self.name())
    }
    /// The stage on sources stored demosaiced, in camera space. `clipping`
    /// holds each channel's measured clip ([`clipping::rgb`]), None where the
    /// channel is unclipped. Returns measured metadata, or None when the
    /// method has no RGB stage.
    fn apply_rgb(
        &self,
        _image: &mut RgbImage<Linear>,
        _area: Rect,
        _clipping: [Option<f32>; 3],
        _gains: [f32; 3],
        _solver: &Solver<'_>,
    ) -> Result<Option<Vec<(String, String)>>> {
        Ok(None)
    }
    /// The fraction of a channel's clip level from which [`Self::apply_rgb`]
    /// treats a sample as clipped, when the stage reads only the 32-pixel
    /// tiles holding such samples, grown by two tiles each way, and so can
    /// run on a frame holding only those tiles
    /// ([`Self::apply_rgb_recorded`]); None otherwise.
    fn sparse_rgb_fraction(&self) -> Option<f32> {
        None
    }
    /// [`Self::apply_rgb`], adding to `sites` every sample it writes, as
    /// `channel * pixels + index`, for a method with a
    /// [`Self::sparse_rgb_fraction`].
    fn apply_rgb_recorded(
        &self,
        _image: &mut RgbImage<Linear>,
        _area: Rect,
        _clipping: [Option<f32>; 3],
        _gains: [f32; 3],
        _solver: &Solver<'_>,
        _sites: &mut Vec<usize>,
    ) -> Result<Option<Vec<(String, String)>>> {
        anyhow::bail!("highlight method {} records no RGB sites", self.name())
    }
    /// True when admission should measure [`Self::scratch_bytes`] from the
    /// decoded CFA instead of reserving `scratch_bytes_per_pixel` up front.
    fn measures_scratch(&self) -> bool {
        false
    }
    /// Host scratch of [`Self::apply_cfa`] for this decoded frame
    /// (`measures_scratch`).
    fn scratch_bytes(
        &self,
        _image: &CfaImage<Linear>,
        _area: Rect,
        _clipping: [f32; 3],
    ) -> Result<usize> {
        Ok(0)
    }
    /// Host scratch of [`Self::apply_rgb`] for this decoded RGB source
    /// (`measures_scratch`).
    fn scratch_bytes_rgb(
        &self,
        _image: &RgbImage<Linear>,
        _area: Rect,
        _clipping: [Option<f32>; 3],
    ) -> Result<usize> {
        Ok(0)
    }
    /// Method settings recorded in output metadata.
    fn metadata(&self) -> Vec<(String, String)> {
        Vec::new()
    }
}
#[derive(Clone, Copy, Debug, Default)]
pub struct Off;
pub static OFF: Off = Off;
/// A configured method; RHI and gainmatch carry their own settings.
pub type Method = Arc<dyn HighlightReconstruction>;
pub static REGISTRY: [&dyn HighlightReconstruction; 3] = [&RHI, &GAINMATCH, &OFF];
/// A registered method with default settings.
pub fn lookup(name: &str) -> Result<Method> {
    let method = REGISTRY
        .iter()
        .find(|method| method.name() == name)
        .ok_or_else(|| anyhow::anyhow!("unknown highlight method: {name}"))?;
    method.configure(&method.setting_values())
}
impl HighlightReconstruction for Off {
    fn name(&self) -> &'static str {
        "off"
    }
    fn label(&self) -> &'static str {
        "Off"
    }
    fn description(&self) -> &'static str {
        "No reconstruction: clipped samples are demosaiced as recorded."
    }
    fn configure(&self, values: &[f64]) -> Result<Method> {
        crate::backend::check_settings(self.settings(), values)?;
        Ok(Arc::new(Off))
    }
    fn uses_clipping(&self) -> bool {
        false
    }
    fn uses_white_balance(&self) -> bool {
        false
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        backend::CpuBackend,
        image::{BayerPattern, CfaPattern, Plane, Size, XTransPattern},
    };
    #[test]
    fn every_registered_method_looks_up_by_name() {
        for method in REGISTRY {
            assert_eq!(lookup(method.name()).unwrap().name(), method.name());
        }
        assert!(lookup("missing").is_err());
    }
    #[test]
    fn every_registered_method_configures_from_its_own_defaults() {
        for method in REGISTRY {
            let defaults: Vec<f64> = method.settings().iter().map(|s| s.default).collect();
            assert_eq!(method.setting_values(), defaults, "{}", method.name());
            let configured = method.configure(&defaults).unwrap();
            assert_eq!(configured.name(), method.name());
            assert_eq!(configured.setting_values(), defaults);
            assert!(method.configure(&[f64::NAN; 9]).is_err());
        }
    }
    /// The answer preview caching trusts: a method that ignores the white
    /// balance repairs a clipped frame identically under any gains, and one
    /// that reads it does not.
    #[test]
    fn uses_white_balance_says_whether_gains_change_the_repair() {
        let size = Size::new(96, 96).unwrap();
        let repaired = |method: &dyn HighlightReconstruction, gains| {
            let mut image = CfaImage::<Linear>::new(
                Plane::from_fn(size, |x, y| {
                    let (dx, dy) = (x as f32 - 48., y as f32 - 48.);
                    let shade = [0.5, 0.35, 0.25][(x & 1) + (y & 1)];
                    (shade * (3. - (dx * dx + dy * dy).sqrt() / 12.)).min(1.)
                }),
                BayerPattern::Rggb,
            )
            .unwrap();
            let area = Rect::full(size);
            method
                .apply_cfa(&mut image, area, [1.; 3], gains, &Solver::new(&CpuBackend))
                .unwrap();
            image.samples().to_vec()
        };
        let neutralized = {
            let index = RHI.settings().iter().position(|s| s.id == "neutralize");
            let mut values = RHI.setting_values();
            values[index.unwrap()] = 1.;
            RHI.configure(&values).unwrap()
        };
        assert!(!RHI.uses_white_balance());
        assert!(!OFF.uses_white_balance());
        assert!(GAINMATCH.uses_white_balance());
        assert!(neutralized.uses_white_balance());
        let methods = [
            &RHI as &dyn HighlightReconstruction,
            &OFF,
            &GAINMATCH,
            &*neutralized,
        ];
        for method in methods {
            let same = repaired(method, [2., 1., 1.6]) == repaired(method, [1.5, 1., 2.]);
            assert_eq!(same, !method.uses_white_balance(), "{}", method.name());
        }
    }
    /// The preview's two steps are the export's one, on both sensor kinds
    /// and whether or not the tint runs, and the solve can be reused.
    #[test]
    fn solving_then_finishing_equals_applying() {
        let size = Size::new(96, 96).unwrap();
        let area = Rect::full(size);
        let rhi = |neutralize: f64| {
            let index = RHI.settings().iter().position(|s| s.id == "neutralize");
            let mut values = RHI.setting_values();
            values[index.unwrap()] = neutralize;
            RHI.configure(&values).unwrap()
        };
        let bayer: CfaPattern = BayerPattern::Rggb.into();
        for pattern in [
            bayer,
            XTransPattern::from_name("GBGGRGRGRBGBGBGGRGGRGGBGBGBRGRGRGGBG")
                .unwrap()
                .into(),
        ] {
            let mosaic = || {
                CfaImage::<Linear>::new(
                    Plane::from_fn(size, |x, y| {
                        let (dx, dy) = (x as f32 - 48., y as f32 - 48.);
                        let shade = [0.5, 0.35, 0.25][pattern.channel(x, y)];
                        (shade * (3. - (dx * dx + dy * dy).sqrt() / 12.)).min(1.)
                    }),
                    pattern,
                )
                .unwrap()
            };
            let mut solved = mosaic();
            let repair = rhi(0.)
                .solve_cfa(&mut solved, area, [1.; 3], &Solver::new(&CpuBackend))
                .unwrap()
                .unwrap();
            for (neutralize, gains) in [
                (0., [2., 1., 1.6]),
                (1., [2., 1., 1.6]),
                (1., [1.4, 1., 2.]),
            ] {
                let method = rhi(neutralize);
                let mut applied = mosaic();
                let metadata = method
                    .apply_cfa(
                        &mut applied,
                        area,
                        [1.; 3],
                        gains,
                        &Solver::new(&CpuBackend),
                    )
                    .unwrap();
                let mut finished = solved.clone();
                let finished_metadata = method
                    .finish_cfa(&mut finished, area, [1.; 3], gains, &repair)
                    .unwrap();
                assert!(
                    applied.samples() == finished.samples(),
                    "{neutralize} {gains:?}"
                );
                assert_eq!(metadata, finished_metadata);
            }
        }
        assert!(
            GAINMATCH
                .solve_cfa(
                    &mut CfaImage::new(
                        Plane::new(size, vec![0.5; 96 * 96]).unwrap(),
                        BayerPattern::Rggb
                    )
                    .unwrap(),
                    area,
                    [1.; 3],
                    &Solver::new(&CpuBackend)
                )
                .unwrap()
                .is_none()
        );
    }
}
