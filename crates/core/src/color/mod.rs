//! Scene-linear color math, independent of raw and output codecs.
pub mod camera;
pub mod colorspace;
pub mod cube;
pub mod curve;
pub mod exposure;
pub mod gamut;
pub mod matrix;
pub mod output;
pub mod processing;
pub mod temperature;

/// WGSL for [`curve::CurveTable::apply`] and [`cube::Cube::apply`]: `curve(x)` and
/// `apply_lut(rgb, lut_min, lut_scale, size)`, for shaders that colour output the
/// way the host does. The including shader declares `curve_table` and `lut_at`
/// (see the file's header).
pub const CURVE_LUT_WGSL: &str = include_str!("curve_lut.wgsl");
