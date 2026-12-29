//! Application services shared by the vkraw command line and GUI: typed
//! settings and their descriptions, input discovery, output planning, the
//! frame queue, and coordination of exports and in-memory previews. Nothing
//! here depends on a windowing toolkit.
pub mod backend;
pub mod clip_exposure;
pub mod clip_range;
pub mod clip_solves;
pub mod coordinator;
pub mod discovery;
pub mod display;
pub mod import;
pub mod live_color;
pub mod moltenvk;
pub mod movie;
pub mod naming;
pub mod output;
pub mod persist;
pub mod playback;
pub mod queue;
pub mod registry;
pub mod schema;
pub mod scrub;
pub mod sequence;
pub mod sequence_name;
pub mod settings;
pub mod sidecars;
pub mod stages;
pub mod units;
pub mod view;
pub mod viewer;
pub mod white_balance;

#[cfg(test)]
mod discovery_tests;
#[cfg(test)]
mod output_tests;
#[cfg(test)]
#[path = "../../../tests/support/mlv.rs"]
mod test_mlv;
#[cfg(test)]
#[path = "../../../tests/support/prores_raw.rs"]
mod test_prores_raw;
