//! Camera-native raw development, with file formats isolated in adapters.
//! Processing contracts and algorithms are independent of command-line parsing.
pub mod algorithms;
pub mod axial_ca;
pub mod backend;
pub mod color;
pub mod develop;
pub mod dng;
pub mod encoding;
pub mod framing;
pub mod gpu_status;
pub mod highlight;
pub mod hot_pixels;
pub mod image;
pub mod jpeg;
pub mod laplacian;
pub mod lateral_ca;
pub mod memory;
pub mod postfilter;
pub mod prores;
pub mod raw;
pub mod scheduling;
pub mod source;
pub mod tiling;
pub mod trace;
pub mod transfer;
