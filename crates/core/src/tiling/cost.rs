//! What tiling costs each backend, in demosaiced pixels.
//!
//! Every tile-cost constant lives here. The planner compares layouts by
//! [`TileCost::layout_cost`] and rejects layouts that fail
//! [`TileCost::is_efficient`]; backends choose their model through
//! [`crate::backend::ComputeBackend::tile_cost`].

/// The fixed cost of a tile and how much extra work tiling may add.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TileCost {
    /// Fixed cost of one tile in demosaiced pixels: allocation and copies
    /// and, on a device, upload, dispatch and readback.
    pub overhead_pixels: usize,
    /// Extra work tiling may add before a frame is better served by waiting
    /// for memory or failing with its real requirement, in full frames. Slow
    /// tiles still beat failing; 36-pixel MLRI interiors ran 675 times slower.
    pub extra_frames: usize,
    /// The extra-work allowance for small frames, whose absolute cost stays
    /// negligible even when it exceeds `extra_frames`.
    pub small_frame_slack_pixels: usize,
}

impl TileCost {
    /// Host threads. Measured at 24.5 MP across MHC, DWI, GDWI, MLRI and RI
    /// with 16 threads: one tile cost 8k–82k pixels of each algorithm's
    /// throughput, highest where small tiles parallelize poorly.
    pub const CPU: Self = Self {
        overhead_pixels: 65_536,
        extra_frames: 7,
        small_frame_slack_pixels: 4 * 1024 * 1024,
    };
    /// Vulkan. Measured with the CPU figures on an RTX 3060: one tile cost
    /// 28k–56k pixels. Kept at the CPU bound so automatic fallback re-plans
    /// to the same layouts.
    pub const GPU: Self = Self {
        overhead_pixels: 65_536,
        extra_frames: 7,
        small_frame_slack_pixels: 4 * 1024 * 1024,
    };

    /// Pixels processed, including halos, plus each tile's fixed overhead.
    pub fn layout_cost(self, processed_pixels: usize, tiles: usize) -> usize {
        processed_pixels.saturating_add(tiles.saturating_mul(self.overhead_pixels))
    }
    /// Whether `cost` stays within the bounded slowdown over one full frame
    /// of `frame_pixels`.
    pub fn is_efficient(self, cost: usize, frame_pixels: usize) -> bool {
        let extra = frame_pixels
            .saturating_mul(self.extra_frames)
            .max(self.small_frame_slack_pixels);
        cost <= frame_pixels.saturating_add(extra)
    }
}
