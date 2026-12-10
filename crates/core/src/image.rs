//! Validated buffers and explicit linear/interpolation sample domains.
use std::{marker::PhantomData, sync::Arc};

use anyhow::{Result, ensure};
use rayon::prelude::*;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Linear {}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Interpolation {}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Size {
    pub width: usize,
    pub height: usize,
}

impl Size {
    pub fn new(width: usize, height: usize) -> Result<Self> {
        ensure!(width > 0 && height > 0, "image dimensions must be nonzero");
        ensure!(
            width <= i32::MAX as usize && height <= i32::MAX as usize,
            "image dimensions exceed EXR limits"
        );
        width
            .checked_mul(height)
            .and_then(|n| n.checked_mul(24))
            .ok_or_else(|| anyhow::anyhow!("image buffer size overflows"))?;
        Ok(Self { width, height })
    }
    pub fn pixels(self) -> usize {
        self.width * self.height
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BayerPattern {
    Rggb,
    Grbg,
    Gbrg,
    Bggr,
}

impl BayerPattern {
    pub const ALL: [Self; 4] = [Self::Rggb, Self::Grbg, Self::Gbrg, Self::Bggr];
    pub fn channel(self, x: usize, y: usize) -> usize {
        let tile = match self {
            Self::Rggb => [0, 1, 1, 2],
            Self::Grbg => [1, 0, 2, 1],
            Self::Gbrg => [1, 2, 0, 1],
            Self::Bggr => [2, 1, 1, 0],
        };
        tile[(y & 1) * 2 + (x & 1)]
    }
    pub fn shifted(self, x: usize, y: usize) -> Self {
        Self::ALL
            .into_iter()
            .find(|p| (0..2).all(|j| (0..2).all(|i| p.channel(i, j) == self.channel(i + x, j + y))))
            .expect("Bayer translation")
    }
    /// The pattern seen at the origin of a `size` image (anchored at this
    /// pattern) after `orientation` is applied.
    pub fn oriented(self, orientation: Orientation, size: Size) -> Self {
        // Only parity matters; keep at least two samples so flips stay in range.
        let size = Size {
            width: 2 + (size.width & 1),
            height: 2 + (size.height & 1),
        };
        Self::ALL
            .into_iter()
            .find(|p| {
                (0..2).all(|j| {
                    (0..2).all(|i| {
                        let (x, y) = orientation.source_pixel(i, j, size);
                        p.channel(i, j) == self.channel(x, y)
                    })
                })
            })
            .expect("Bayer orientation")
    }
    pub fn name(self) -> &'static str {
        match self {
            Self::Rggb => "RGGB",
            Self::Grbg => "GRBG",
            Self::Gbrg => "GBRG",
            Self::Bggr => "BGGR",
        }
    }
}

/// The Fujifilm X-Trans colour filter array: a 6x6 tile with 20 green, 8 red
/// and 8 blue photosites, every row and column holding all three colours. The
/// tile is stored as it appears at the image origin; `name` is its 36 letters
/// read row by row, the convention of rawler and of the DMODX reference.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct XTransPattern {
    /// Channel (0 red, 1 green, 2 blue) at tile position `y * 6 + x`.
    tile: [u8; 36],
}
impl XTransPattern {
    pub const PERIOD: usize = 6;
    /// `channel(x, y)` gives the channel of each tile position.
    pub fn new(channel: impl Fn(usize, usize) -> usize) -> Result<Self> {
        let mut tile = [0u8; 36];
        for (i, t) in tile.iter_mut().enumerate() {
            let c = channel(i % 6, i / 6);
            ensure!(c < 3, "X-Trans tile has a channel index {c}");
            *t = c as u8;
        }
        let count = |c: u8| tile.iter().filter(|&&t| t == c).count();
        ensure!(
            (count(0), count(1), count(2)) == (8, 20, 8),
            "X-Trans tile must have 8 red, 20 green and 8 blue photosites"
        );
        let holds_all = |line: [u8; 6]| (0..3).all(|c| line.contains(&c));
        ensure!(
            (0..6).all(|y| holds_all(std::array::from_fn(|x| tile[y * 6 + x])))
                && (0..6).all(|x| holds_all(std::array::from_fn(|y| tile[y * 6 + x]))),
            "every row and column of an X-Trans tile holds all three colours"
        );
        Ok(Self { tile })
    }
    /// The tile named by its 36 letters, row by row.
    pub fn from_name(name: &str) -> Result<Self> {
        let letters: Vec<u8> = name.bytes().collect();
        ensure!(
            letters.len() == 36,
            "an X-Trans layout is 36 letters R, G, B"
        );
        Self::new(|x, y| match letters[y * 6 + x] {
            b'R' => 0,
            b'G' => 1,
            b'B' => 2,
            _ => 3,
        })
    }
    pub fn channel(self, x: usize, y: usize) -> usize {
        usize::from(self.tile[(y % 6) * 6 + x % 6])
    }
    /// The pattern seen from `(x, y)` of this one.
    pub fn shifted(self, x: usize, y: usize) -> Self {
        Self {
            tile: std::array::from_fn(|i| self.tile[((i / 6 + y) % 6) * 6 + (i % 6 + x) % 6]),
        }
    }
    /// The pattern at the origin of a `size` image (anchored at this pattern)
    /// after `orientation` is applied. The image is at least 6x6.
    pub fn oriented(self, orientation: Orientation, size: Size) -> Self {
        Self {
            tile: std::array::from_fn(|i| {
                let (x, y) = orientation.source_pixel(i % 6, i / 6, size);
                self.tile[(y % 6) * 6 + x % 6]
            }),
        }
    }
    pub fn name(self) -> String {
        self.tile
            .iter()
            .map(|&c| ['R', 'G', 'B'][usize::from(c)])
            .collect()
    }
}

/// The kind of colour filter array a method or frame has.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CfaKind {
    Bayer,
    XTrans,
}
impl CfaKind {
    pub fn name(self) -> &'static str {
        match self {
            Self::Bayer => "Bayer",
            Self::XTrans => "X-Trans",
        }
    }
}

/// A frame's colour filter array, anchored at the image origin.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CfaPattern {
    Bayer(BayerPattern),
    XTrans(XTransPattern),
}
impl From<BayerPattern> for CfaPattern {
    fn from(p: BayerPattern) -> Self {
        Self::Bayer(p)
    }
}
impl PartialEq<BayerPattern> for CfaPattern {
    fn eq(&self, other: &BayerPattern) -> bool {
        *self == Self::Bayer(*other)
    }
}
impl From<XTransPattern> for CfaPattern {
    fn from(p: XTransPattern) -> Self {
        Self::XTrans(p)
    }
}
impl CfaPattern {
    pub fn kind(self) -> CfaKind {
        match self {
            Self::Bayer(_) => CfaKind::Bayer,
            Self::XTrans(_) => CfaKind::XTrans,
        }
    }
    /// The Bayer layout, if this is a Bayer pattern.
    pub fn bayer(self) -> Option<BayerPattern> {
        match self {
            Self::Bayer(p) => Some(p),
            Self::XTrans(_) => None,
        }
    }
    /// The tile period along each axis: 2 or 6.
    pub fn period(self) -> usize {
        match self {
            Self::Bayer(_) => 2,
            Self::XTrans(_) => XTransPattern::PERIOD,
        }
    }
    pub fn channel(self, x: usize, y: usize) -> usize {
        match self {
            Self::Bayer(p) => p.channel(x, y),
            Self::XTrans(p) => p.channel(x, y),
        }
    }
    pub fn shifted(self, x: usize, y: usize) -> Self {
        match self {
            Self::Bayer(p) => Self::Bayer(p.shifted(x, y)),
            Self::XTrans(p) => Self::XTrans(p.shifted(x, y)),
        }
    }
    pub fn oriented(self, orientation: Orientation, size: Size) -> Self {
        match self {
            Self::Bayer(p) => Self::Bayer(p.oriented(orientation, size)),
            Self::XTrans(p) => Self::XTrans(p.oriented(orientation, size)),
        }
    }
    pub fn name(self) -> String {
        match self {
            Self::Bayer(p) => p.name().into(),
            Self::XTrans(p) => p.name(),
        }
    }
}

/// One channel of samples. Clones share their storage until one is written,
/// so a cached frame costs no copy unless a later stage changes it; a plane
/// nothing else holds is written in place.
#[derive(Debug, Clone)]
pub struct Plane {
    size: Size,
    data: Arc<Vec<f32>>,
}
impl Plane {
    pub fn new(size: Size, data: Vec<f32>) -> Result<Self> {
        ensure!(
            data.len() == size.pixels(),
            "pixel count does not match dimensions"
        );
        Ok(Self {
            size,
            data: Arc::new(data),
        })
    }
    pub fn from_fn(size: Size, f: impl Fn(usize, usize) -> f32 + Sync) -> Self {
        let mut data = vec![0.; size.pixels()];
        data.par_chunks_mut(size.width)
            .enumerate()
            .for_each(|(y, row)| {
                for (x, v) in row.iter_mut().enumerate() {
                    *v = f(x, y);
                }
            });
        Self {
            size,
            data: Arc::new(data),
        }
    }
    /// [`Self::from_fn`] in output orientation: `f` receives source
    /// coordinates in a source of `source` size. Quarter turns visit the
    /// source in cache-sized blocks rather than one column per output row.
    pub fn from_fn_oriented(
        source: Size,
        orientation: Orientation,
        f: impl Fn(usize, usize) -> f32 + Sync,
    ) -> Self {
        let size = orientation.output_size(source);
        if !(5..=8).contains(&orientation.0) {
            return Self::from_fn(size, |x, y| {
                let (sx, sy) = orientation.source_pixel(x, y, source);
                f(sx, sy)
            });
        }
        const BLOCK: usize = 64;
        let mut data = vec![0.; size.pixels()];
        data.par_chunks_mut(size.width * BLOCK)
            .enumerate()
            .for_each(|(band, rows)| {
                let top = band * BLOCK;
                let height = rows.len() / size.width;
                for left in (0..size.width).step_by(BLOCK) {
                    let right = (left + BLOCK).min(size.width);
                    for y in 0..height {
                        for x in left..right {
                            let (sx, sy) = orientation.source_pixel(x, top + y, source);
                            rows[y * size.width + x] = f(sx, sy);
                        }
                    }
                }
            });
        Self {
            size,
            data: Arc::new(data),
        }
    }
    pub fn size(&self) -> Size {
        self.size
    }
    pub fn data(&self) -> &[f32] {
        &self.data
    }
    pub fn data_mut(&mut self) -> &mut [f32] {
        Arc::make_mut(&mut self.data).as_mut_slice()
    }
    pub fn into_data(self) -> Vec<f32> {
        Arc::unwrap_or_clone(self.data)
    }
    pub fn get(&self, x: usize, y: usize) -> f32 {
        self.data[y * self.size.width + x]
    }
    /// The sample at `(x, y)`, mirrored into the plane when outside it.
    #[inline]
    pub fn at(&self, x: isize, y: isize) -> f32 {
        let Size { width, height } = self.size;
        if (x as usize) < width && (y as usize) < height {
            // Inside: negative coordinates wrap to huge unsigned values.
            return self.data[y as usize * width + x as usize];
        }
        self.get(reflect(x, width), reflect(y, height))
    }
    pub fn window(&self, x: usize, y: usize) -> Window<'_> {
        Window {
            plane: self,
            x: x as isize,
            y: y as isize,
        }
    }
}

/// Mirror index `i` into `0..n` keeping a `period` tile phase: the plain
/// reflection moved to the nearest inside index congruent to `i` modulo
/// `period` (inwards on a tie), so every outside photosite copies an inside
/// one of the same colour. Plain reflection keeps a period-2 phase by itself;
/// a period of 6 needs this. `n` is at least `period`.
pub(crate) fn reflect_phase(i: isize, n: usize, period: usize) -> usize {
    debug_assert!(n >= period);
    let q = reflect(i, n) as isize;
    let p = period as isize;
    let mut best = (q, isize::MAX);
    for d in (0..=p - 1).flat_map(|k| [-k, k]) {
        let candidate = q + d;
        if candidate >= 0
            && candidate < n as isize
            && (candidate - i).rem_euclid(p) == 0
            && d.abs() < best.1
        {
            best = (candidate, d.abs());
        }
    }
    best.0 as usize
}
pub(crate) fn reflect(i: isize, n: usize) -> usize {
    if n == 1 {
        return 0;
    }
    let n = n as isize;
    let i = i.rem_euclid(2 * (n - 1));
    (if i < n { i } else { 2 * (n - 1) - i }) as usize
}
/// `row` extended by `r` samples on each side, mirrored as in [`Plane::at`],
/// into `out` of length `row.len() + 2r`.
pub(crate) fn extend_row(row: &[f32], r: usize, out: &mut [f32]) {
    let n = row.len();
    let (left, rest) = out.split_at_mut(r);
    let (middle, right) = rest.split_at_mut(n);
    middle.copy_from_slice(row);
    for (i, o) in left.iter_mut().enumerate() {
        *o = row[reflect(i as isize - r as isize, n)];
    }
    for (i, o) in right.iter_mut().enumerate() {
        *o = row[reflect((n + i) as isize, n)];
    }
}
/// `out[x] = Σ taps[k]·ext[x + k]`, summed from 0 in tap order: a centred
/// filter on a row extended by its radius ([`extend_row`]), accumulated tap
/// by tap so it vectorises along the row.
pub(crate) fn correlate(ext: &[f32], taps: &[f32], out: &mut [f32]) {
    out.fill(0.);
    for (k, t) in taps.iter().enumerate() {
        for (o, s) in out.iter_mut().zip(&ext[k..]) {
            *o += t * s;
        }
    }
}
#[derive(Clone, Copy)]
pub struct Window<'a> {
    plane: &'a Plane,
    x: isize,
    y: isize,
}
impl Window<'_> {
    #[inline]
    pub fn at(self, dx: isize, dy: isize) -> f32 {
        self.plane.at(self.x + dx, self.y + dy)
    }
}

/// A colour filter array mosaic: one sample per photosite, its colour given
/// by `pattern` anchored at the image origin.
#[derive(Debug, Clone)]
pub struct CfaImage<D> {
    pub(crate) plane: Plane,
    pub pattern: CfaPattern,
    domain: PhantomData<D>,
}
impl<D> CfaImage<D> {
    pub fn new(plane: Plane, pattern: impl Into<CfaPattern>) -> Result<Self> {
        let pattern = pattern.into();
        let s = plane.size();
        match pattern {
            CfaPattern::Bayer(_) => ensure!(
                s.width >= 2 && s.height >= 2,
                "Bayer images must be at least 2x2"
            ),
            CfaPattern::XTrans(_) => ensure!(
                s.width >= 6 && s.height >= 6,
                "X-Trans images must be at least 6x6"
            ),
        }
        ensure!(
            plane.data().iter().all(|x| x.is_finite()),
            "nonfinite raw sample"
        );
        Ok(Self {
            plane,
            pattern,
            domain: PhantomData,
        })
    }
    pub fn size(&self) -> Size {
        self.plane.size()
    }
    pub fn samples(&self) -> &[f32] {
        self.plane.data()
    }
    /// Replace every sample outside `active` by the same-colour reflection of
    /// an inside one ([`reflect_phase`]), so interpolation and filtering near
    /// the active area's edge never see the masked border. An active area
    /// smaller than the pattern period is left alone. `wrote` receives the
    /// index of every sample rewritten.
    pub(crate) fn mirror_outside(&mut self, active: Rect, mut wrote: impl FnMut(usize)) {
        let Some([columns, rows]) = self.mirror_folds(active) else {
            return;
        };
        let Size { width, height } = self.size();
        let (right, bottom) = (active.x + active.width, active.y + active.height);
        let data = self.plane.data_mut();
        for y in active.y..bottom {
            let row = &mut data[y * width..(y + 1) * width];
            for x in (0..active.x).chain(right..width) {
                row[x] = row[columns[x]];
                wrote(y * width + x);
            }
        }
        // Whole rows copy from active rows, whose columns are now complete.
        for y in (0..active.y).chain(bottom..height) {
            let source = rows[y];
            data.copy_within(source * width..(source + 1) * width, y * width);
            (y * width..(y + 1) * width).for_each(&mut wrote);
        }
    }
    /// The column inside `active` each column copies under
    /// [`Self::mirror_outside`], and the row each row copies, the same
    /// colour phase reflected about the edge; inside sites copy themselves.
    /// None when it leaves the mosaic as it is.
    pub(crate) fn mirror_folds(&self, active: Rect) -> Option<[Vec<usize>; 2]> {
        let period = self.pattern.period();
        let Size { width, height } = self.size();
        if (active.width == width && active.height == height)
            || active.width < period
            || active.height < period
        {
            return None;
        }
        let fold = |n: usize, origin: usize, extent: usize| -> Vec<usize> {
            (0..n)
                .map(|i| {
                    if (origin..origin + extent).contains(&i) {
                        i
                    } else {
                        origin + reflect_phase(i as isize - origin as isize, extent, period)
                    }
                })
                .collect()
        };
        Some([
            fold(width, active.x, active.width),
            fold(height, active.y, active.height),
        ])
    }
    pub(crate) fn into_domain<T>(self) -> CfaImage<T> {
        CfaImage {
            plane: self.plane,
            pattern: self.pattern,
            domain: PhantomData,
        }
    }
}

/// Half-float RGB planes as IEEE binary16 bit patterns: the samples a
/// half-float EXR stores, produced directly by a device without an f32 pass.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HalfRgbImage {
    size: Size,
    planes: [Vec<u16>; 3],
}
impl HalfRgbImage {
    pub fn new(size: Size, planes: [Vec<u16>; 3]) -> Result<Self> {
        ensure!(
            planes.iter().all(|p| p.len() == size.pixels()),
            "half RGB plane size mismatch"
        );
        Ok(Self { size, planes })
    }
    /// Round each sample to the nearest binary16, ties to even, as EXR half
    /// output does.
    pub fn from_rgb<D>(image: &RgbImage<D>) -> Self {
        Self {
            size: image.size(),
            planes: image.planes.each_ref().map(|p| {
                p.data()
                    .par_iter()
                    .map(|&v| exr::prelude::f16::from_f32(v).to_bits())
                    .collect()
            }),
        }
    }
    pub fn size(&self) -> Size {
        self.size
    }
    pub fn planes(&self) -> &[Vec<u16>; 3] {
        &self.planes
    }
    pub fn into_planes(self) -> [Vec<u16>; 3] {
        self.planes
    }
    pub fn get(&self, x: usize, y: usize) -> [u16; 3] {
        let i = y * self.size.width + x;
        self.planes.each_ref().map(|p| p[i])
    }
}

#[derive(Debug, Clone)]
pub struct RgbImage<D> {
    pub(crate) planes: [Plane; 3],
    domain: PhantomData<D>,
}
impl<D> RgbImage<D> {
    pub fn into_planes(self) -> [Plane; 3] {
        self.planes
    }
    pub fn from_planes(planes: [Plane; 3]) -> Result<Self> {
        ensure!(
            planes.iter().all(|p| p.size() == planes[0].size()),
            "RGB plane size mismatch"
        );
        Ok(Self {
            planes,
            domain: PhantomData,
        })
    }
    pub fn size(&self) -> Size {
        self.planes[0].size()
    }
    pub fn get(&self, x: usize, y: usize) -> [f32; 3] {
        self.planes.each_ref().map(|p| p.get(x, y))
    }
    pub fn planes(&self) -> &[Plane; 3] {
        &self.planes
    }
    pub fn ensure_finite(&self) -> Result<()> {
        ensure!(
            self.planes
                .par_iter()
                .all(|p| p.data().par_iter().all(|v| v.is_finite())),
            "processing produced nonfinite RGB"
        );
        Ok(())
    }
    pub(crate) fn into_domain<T>(self) -> RgbImage<T> {
        RgbImage {
            planes: self.planes,
            domain: PhantomData,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Rect {
    pub x: usize,
    pub y: usize,
    pub width: usize,
    pub height: usize,
}
impl Rect {
    pub fn full(s: Size) -> Self {
        Self {
            x: 0,
            y: 0,
            width: s.width,
            height: s.height,
        }
    }
    pub fn validate(self, s: Size) -> Result<Self> {
        ensure!(
            self.width > 0
                && self.height > 0
                && self.x.checked_add(self.width).is_some_and(|v| v <= s.width)
                && self
                    .y
                    .checked_add(self.height)
                    .is_some_and(|v| v <= s.height),
            "invalid crop rectangle"
        );
        Ok(self)
    }
}

/// EXIF orientations 1–8; mapping is from output back to sensor coordinates.
/// They are the eight symmetries of a rectangle, so user flips and rotations
/// can later compose with the recorded value into another orientation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Orientation(pub u8);

/// User orientation settings. [`Self::resolve`] is the only place that
/// interprets them: recorded metadata first (unless ignored), then any user
/// transforms, which compose with it when they are added.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct OrientOptions {
    /// Write the image as the sensor stored it, ignoring recorded orientation.
    pub ignore_metadata: bool,
}
impl OrientOptions {
    /// The orientation applied at normalize, from the recorded one.
    pub fn resolve(self, recorded: Orientation) -> Orientation {
        if self.ignore_metadata {
            Orientation::IDENTITY
        } else {
            recorded
        }
    }
}

impl Orientation {
    pub const IDENTITY: Self = Self(1);
    /// Whether it turns the frame by 90 degrees (EXIF 5-8), swapping width
    /// and height.
    pub fn transposes(self) -> bool {
        (5..=8).contains(&self.0)
    }
    pub fn output_size(self, s: Size) -> Size {
        if self.transposes() {
            Size {
                width: s.height,
                height: s.width,
            }
        } else {
            s
        }
    }
    pub fn source_pixel(self, x: usize, y: usize, s: Size) -> (usize, usize) {
        let (w, h) = (s.width, s.height);
        match self.0 {
            2 => (w - 1 - x, y),
            3 => (w - 1 - x, h - 1 - y),
            4 => (x, h - 1 - y),
            5 => (y, x),
            6 => (y, h - 1 - x),
            7 => (w - 1 - y, h - 1 - x),
            8 => (w - 1 - y, x),
            _ => (x, y),
        }
    }
    /// The output pixel showing source pixel `(x, y)`: the inverse of
    /// [`Self::source_pixel`]. `s` is the source size.
    pub fn output_pixel(self, x: usize, y: usize, s: Size) -> (usize, usize) {
        let (w, h) = (s.width, s.height);
        match self.0 {
            2 => (w - 1 - x, y),
            3 => (w - 1 - x, h - 1 - y),
            4 => (x, h - 1 - y),
            5 => (y, x),
            6 => (h - 1 - y, x),
            7 => (h - 1 - y, w - 1 - x),
            8 => (y, w - 1 - x),
            _ => (x, y),
        }
    }
    /// The orientation that undoes this one: quarter turns swap, the rest
    /// are their own inverses.
    pub fn inverse(self) -> Self {
        match self.0 {
            6 => Self(8),
            8 => Self(6),
            o => Self(o),
        }
    }
    /// A source rectangle expressed in output coordinates.
    pub fn rect(self, r: Rect, s: Size) -> Rect {
        let (ax, ay) = self.output_pixel(r.x, r.y, s);
        let (bx, by) = self.output_pixel(r.x + r.width - 1, r.y + r.height - 1, s);
        Rect {
            x: ax.min(bx),
            y: ay.min(by),
            width: ax.abs_diff(bx) + 1,
            height: ay.abs_diff(by) + 1,
        }
    }
}

/// The pixel aspect ratio an output declares: the displayed width over the
/// height of one stored pixel, 2 for a 2x anamorphic lens. Pixels are never
/// resampled; the ratio is recorded for the viewer and the EXR header.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub enum PixelAspect {
    /// The ratio the source records, 1 when it records none.
    #[default]
    Auto,
    /// A ratio for sources shot anamorphic that do not record it.
    Custom(f64),
}
impl PixelAspect {
    /// The typed range of a custom ratio.
    pub const RANGE: std::ops::RangeInclusive<f64> = 0.1..=10.;
    /// The ratio of a frame whose source records `recorded` and that was
    /// turned by `applied` at decode. Both the recorded and the custom ratio
    /// describe the sensor as stored, so a quarter turn takes the
    /// reciprocal.
    pub fn resolve(self, recorded: Option<f64>, applied: Orientation) -> f64 {
        let ratio = match self {
            Self::Auto => recorded.unwrap_or(1.),
            Self::Custom(ratio) => ratio,
        };
        if applied.transposes() {
            1. / ratio
        } else {
            ratio
        }
    }
}

/// A pixel aspect ratio as the integer spacing a file header declares
/// (a QuickTime `pasp`, JFIF density): the nearest fraction, horizontal over
/// vertical, with a denominator of at most 1000 (2 → 2:1, 1.333… → 4:3,
/// 1.33 → 133:100).
pub fn aspect_spacing(ratio: f64) -> Result<(u32, u32)> {
    ensure!(
        (1e-3..1e6).contains(&ratio),
        "invalid pixel aspect ratio {ratio}"
    );
    // Continued fraction convergents, kept while the denominator fits.
    let (mut h0, mut k0, mut h1, mut k1) = (0u64, 1u64, 1u64, 0u64);
    let mut x = ratio;
    loop {
        let a = x.floor();
        let (h2, k2) = (a as u64 * h1 + h0, a as u64 * k1 + k0);
        if k2 > 1000 || h2 > u32::MAX as u64 {
            break;
        }
        (h0, k0, h1, k1) = (h1, k1, h2, k2);
        let fraction = x - a;
        if fraction < 1e-9 || (h1 as f64 / k1 as f64 - ratio).abs() < 1e-9 * ratio {
            break;
        }
        x = 1. / fraction;
    }
    Ok((u32::try_from(h1)?, u32::try_from(k1.max(1))?))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn aspect_spacing_is_the_nearest_small_fraction() {
        assert_eq!(aspect_spacing(1.).unwrap(), (1, 1));
        assert_eq!(aspect_spacing(2.).unwrap(), (2, 1));
        assert_eq!(aspect_spacing(4. / 3.).unwrap(), (4, 3));
        assert_eq!(aspect_spacing(1.33).unwrap(), (133, 100));
        assert_eq!(aspect_spacing(0.5).unwrap(), (1, 2));
        let (h, v) = aspect_spacing(std::f64::consts::PI).unwrap();
        assert!(v <= 1000 && (f64::from(h) / f64::from(v) - std::f64::consts::PI).abs() < 1e-6);
        for bad in [0., -1., f64::NAN, f64::INFINITY, 1e-4] {
            assert!(aspect_spacing(bad).is_err(), "{bad}");
        }
    }
    #[test]
    fn pixel_aspect_auto_takes_the_recorded_ratio_and_quarter_turns_invert_it() {
        let upright = Orientation::IDENTITY;
        assert_eq!(PixelAspect::Auto.resolve(None, upright), 1.);
        assert_eq!(PixelAspect::Auto.resolve(Some(2.), upright), 2.);
        assert_eq!(PixelAspect::Custom(1.33).resolve(Some(2.), upright), 1.33);
        assert_eq!(PixelAspect::Custom(1.5).resolve(None, upright), 1.5);
        // Upside down and mirrored keep the ratio; quarter turns invert it.
        for o in 1..=8 {
            let expected = if o >= 5 { 0.5 } else { 2. };
            assert_eq!(
                PixelAspect::Auto.resolve(Some(2.), Orientation(o)),
                expected
            );
            assert_eq!(
                PixelAspect::Custom(2.).resolve(None, Orientation(o)),
                expected
            );
        }
        assert_eq!(PixelAspect::Auto.resolve(None, Orientation(6)), 1.);
    }
    #[test]
    fn cloned_planes_share_storage_until_written() {
        let size = Size::new(4, 2).unwrap();
        let mut original = Plane::from_fn(size, |x, y| (y * 4 + x) as f32);
        let before = original.data().as_ptr();
        original.data_mut()[0] = 9.;
        assert_eq!(original.data().as_ptr(), before, "unshared planes stay put");
        let mut copy = original.clone();
        assert_eq!(copy.data().as_ptr(), before);
        copy.data_mut()[1] = 7.;
        assert_ne!(copy.data().as_ptr(), before);
        assert_eq!(original.data()[..2], [9., 1.]);
        assert_eq!(copy.data()[..2], [9., 7.]);
        let copy = original.clone();
        assert_eq!(copy.into_data()[..2], [9., 1.]);
        assert_eq!(original.into_data()[..2], [9., 1.]);
    }
    #[test]
    fn reflected_borders_preserve_bayer_parity() {
        for n in 2..12 {
            for x in -50..50 {
                assert_eq!(reflect(x, n) % 2, x.rem_euclid(2) as usize);
            }
        }
    }
    #[test]
    fn mirror_outside_fills_the_border_from_same_colour_samples_inside() {
        let size = Size::new(24, 20).unwrap();
        let active = Rect {
            x: 7,
            y: 5,
            width: 13,
            height: 11,
        };
        let fuji = ["GGRGGB", "GGBGGR", "BRGRBG", "GGBGGR", "GGRGGB", "RBGBRG"];
        let xtrans = XTransPattern::new(|x, y| "RGB".find(fuji[y].as_bytes()[x] as char).unwrap());
        for pattern in [
            CfaPattern::from(BayerPattern::Rggb),
            CfaPattern::from(xtrans.unwrap()),
        ] {
            let period = pattern.period();
            let plane = Plane::from_fn(size, |x, y| (x + 100 * y) as f32);
            let mut image = CfaImage::<Linear>::new(plane, pattern).unwrap();
            image.mirror_outside(active, |_| {});
            for y in 0..size.height {
                for x in 0..size.width {
                    let v = image.samples()[y * size.width + x] as usize;
                    let (sx, sy) = (v % 100, v / 100);
                    assert!(
                        (active.x..active.x + active.width).contains(&sx)
                            && (active.y..active.y + active.height).contains(&sy),
                        "({x},{y}) holds an outside sample"
                    );
                    assert_eq!((sx + period - x % period) % period, 0, "({x},{y})");
                    assert_eq!((sy + period - y % period) % period, 0, "({x},{y})");
                }
            }
        }
    }
    #[test]
    fn crops_shift_all_patterns() {
        for p in BayerPattern::ALL {
            for y in 0..3 {
                for x in 0..3 {
                    assert_eq!(p.shifted(x, y).channel(0, 0), p.channel(x, y));
                }
            }
        }
    }
    #[test]
    fn orientation_is_a_bijection() {
        let s = Size::new(3, 2).unwrap();
        for o in 1..=8 {
            let o = Orientation(o);
            let out = o.output_size(s);
            let mut seen = vec![false; 6];
            for y in 0..out.height {
                for x in 0..out.width {
                    let (a, b) = o.source_pixel(x, y, s);
                    assert!(!seen[b * s.width + a]);
                    seen[b * s.width + a] = true;
                }
            }
            assert!(seen.into_iter().all(|v| v));
        }
    }
    #[test]
    fn oriented_patterns_match_every_output_site() {
        for p in BayerPattern::ALL {
            for o in (1..=8).map(Orientation) {
                for (w, h) in [(1, 1), (1, 4), (2, 2), (3, 2), (4, 5), (5, 7)] {
                    let s = Size::new(w, h).unwrap();
                    let q = p.oriented(o, s);
                    let out = o.output_size(s);
                    for y in 0..out.height {
                        for x in 0..out.width {
                            let (a, b) = o.source_pixel(x, y, s);
                            assert_eq!(q.channel(x, y), p.channel(a, b), "{p:?} {o:?} {w}x{h}");
                        }
                    }
                }
            }
        }
    }
    #[test]
    fn output_pixels_and_rects_invert_source_pixels() {
        for (w, h) in [(1, 1), (3, 2), (5, 7), (70, 131)] {
            let s = Size::new(w, h).unwrap();
            for o in (1..=8).map(Orientation) {
                let out = o.output_size(s);
                for y in 0..out.height {
                    for x in 0..out.width {
                        let (a, b) = o.source_pixel(x, y, s);
                        assert_eq!(o.output_pixel(a, b, s), (x, y), "{o:?} {w}x{h}");
                    }
                }
                let r = Rect {
                    x: w / 3,
                    y: h / 4,
                    width: w - w / 3,
                    height: (h - h / 4).max(1),
                };
                let mapped = o.rect(r, s);
                mapped.validate(out).unwrap();
                assert_eq!(o.inverse().rect(mapped, out), r, "{o:?} {w}x{h}");
                let inside = |sx: usize, sy: usize| {
                    sx >= r.x && sx < r.x + r.width && sy >= r.y && sy < r.y + r.height
                };
                for y in 0..out.height {
                    for x in 0..out.width {
                        let (a, b) = o.source_pixel(x, y, s);
                        let mapped_in = x >= mapped.x
                            && x < mapped.x + mapped.width
                            && y >= mapped.y
                            && y < mapped.y + mapped.height;
                        assert_eq!(mapped_in, inside(a, b), "{o:?} {w}x{h}");
                    }
                }
            }
        }
    }
    #[test]
    fn oriented_planes_gather_every_source_pixel() {
        for (w, h) in [(1, 1), (3, 2), (65, 130), (200, 70)] {
            let s = Size::new(w, h).unwrap();
            let value = |x: usize, y: usize| (y * w + x) as f32;
            for o in (1..=8).map(Orientation) {
                let plane = Plane::from_fn_oriented(s, o, value);
                let out = o.output_size(s);
                assert_eq!(plane.size(), out);
                for y in 0..out.height {
                    for x in 0..out.width {
                        let (a, b) = o.source_pixel(x, y, s);
                        assert_eq!(plane.data()[y * out.width + x], value(a, b));
                    }
                }
            }
        }
    }
    #[test]
    fn ignoring_metadata_resolves_to_the_sensor_layout() {
        for o in (1..=8).map(Orientation) {
            assert_eq!(OrientOptions::default().resolve(o), o);
            let ignore = OrientOptions {
                ignore_metadata: true,
            };
            assert_eq!(ignore.resolve(o), Orientation::IDENTITY);
        }
    }
    #[test]
    fn invalid_sizes_and_buffers_fail() {
        assert!(Size::new(0, 2).is_err());
        assert!(Size::new(usize::MAX, 2).is_err());
        assert!(Plane::new(Size::new(2, 2).unwrap(), vec![0.; 3]).is_err());
    }
}

#[cfg(test)]
mod xtrans_tests {
    use super::*;
    const FUJI: &str = "GBGGRGRGRBGBGBGGRGGRGGBGBGBRGRGRGGBG";
    #[test]
    fn the_fujifilm_tile_round_trips_its_name_and_rejects_others() {
        let p = XTransPattern::from_name(FUJI).unwrap();
        assert_eq!(p.name(), FUJI);
        assert_eq!(p.channel(0, 0), 1);
        assert_eq!(p.channel(1, 0), 2);
        assert_eq!(p.channel(4, 0), 0);
        assert_eq!(p.channel(6, 6), p.channel(0, 0));
        assert!(XTransPattern::from_name("RGGB").is_err());
        assert!(XTransPattern::from_name(&"G".repeat(36)).is_err());
    }
    #[test]
    fn shifts_compose_and_orientation_matches_the_moved_image() {
        let p = XTransPattern::from_name(FUJI).unwrap();
        for (x, y) in [(1, 0), (0, 5), (4, 3), (6, 12)] {
            let s = p.shifted(x, y);
            for j in 0..6 {
                for i in 0..6 {
                    assert_eq!(s.channel(i, j), p.channel(i + x, j + y));
                }
            }
        }
        let size = Size::new(13, 8).unwrap();
        for o in 1..=8u8 {
            let orientation = Orientation(o);
            let out = orientation.output_size(size);
            let q = p.oriented(orientation, size);
            for y in 0..out.height {
                for x in 0..out.width {
                    let (sx, sy) = orientation.source_pixel(x, y, size);
                    assert_eq!(
                        q.channel(x, y),
                        p.channel(sx, sy),
                        "orientation {o} at {x},{y}"
                    );
                }
            }
        }
    }
    #[test]
    fn phase_reflection_keeps_the_colour_of_every_outside_index() {
        let p = XTransPattern::from_name(FUJI).unwrap();
        for n in [6, 7, 13, 30] {
            for i in -40..(n as isize + 40) {
                let r = reflect_phase(i, n, 6);
                assert!(r < n);
                assert_eq!(r as isize % 6, i.rem_euclid(6), "n {n} i {i} -> {r}");
                assert_eq!(p.channel(r, 0), p.channel(i.rem_euclid(6) as usize, 0));
                if (0..n as isize).contains(&i) {
                    assert_eq!(r as isize, i);
                }
            }
        }
    }
}
