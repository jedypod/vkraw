//! The registered capabilities settings may choose from. Front ends list
//! choices from here, never from their own copies of the identifiers.
use vkraw_core::{
    algorithms,
    backend::DemosaicAlgorithm,
    color::gamut::Gamut,
    encoding::ExrCompression,
    highlight::{self, HighlightReconstruction},
    transfer::{self, DemosaicTransfer},
};

#[derive(Clone, Copy)]
pub struct Registries {
    pub algorithms: &'static [&'static dyn DemosaicAlgorithm],
    pub transfers: &'static [&'static dyn DemosaicTransfer],
    pub highlights: &'static [&'static dyn HighlightReconstruction],
    pub gamuts: &'static [&'static str],
    pub compressions: &'static [ExrCompression],
}
impl Registries {
    /// Everything compiled into vkraw.
    pub const BUILTIN: Self = Self {
        algorithms: &algorithms::REGISTRY,
        transfers: &transfer::REGISTRY,
        highlights: &highlight::REGISTRY,
        gamuts: Gamut::BUILTIN_NAMES,
        compressions: &ExrCompression::ALL,
    };
    pub fn algorithm(&self, id: &str) -> Option<&'static dyn DemosaicAlgorithm> {
        self.algorithms.iter().copied().find(|a| a.name() == id)
    }
    pub fn transfer(&self, id: &str) -> Option<&'static dyn DemosaicTransfer> {
        self.transfers.iter().copied().find(|t| t.name() == id)
    }
    pub fn highlight(&self, id: &str) -> Option<&'static dyn HighlightReconstruction> {
        self.highlights.iter().copied().find(|h| h.name() == id)
    }
}
