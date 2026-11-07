// SPDX-License-Identifier: MIT OR Apache-2.0
//! Synthetic single-chunk MLV clips for tests, trimmed from mlvio's test
//! writer: MLVI, RAWI, IDNT, EXPO, WBAL and uncompressed VIDF blocks.
// Each test crate uses a different part of it.
#![allow(dead_code)]
use mlvio::decode::unpack::pack;

pub struct MlvWriter {
    buf: Vec<u8>,
    frames: u32,
}
/// Where a frame window sits in the sensor buffer, and the buffer's active
/// area (y1, x1, y2, x2), as RAWI and VIDF record them.
#[derive(Clone, Copy)]
pub struct Geometry {
    pub crop_pos: (u16, u16),
    pub active_area: [i32; 4],
}
impl MlvWriter {
    /// An MLVI header for an uncompressed RAW clip at `fps_num/fps_den`.
    pub fn new(fps_num: u32, fps_den: u32) -> Self {
        let mut p = Vec::new();
        p.extend_from_slice(&7u64.to_le_bytes()); // fileGuid
        p.extend_from_slice(&0u16.to_le_bytes()); // fileNum
        p.extend_from_slice(&1u16.to_le_bytes()); // fileCount
        p.extend_from_slice(&0u32.to_le_bytes()); // fileFlags
        p.extend_from_slice(&1u16.to_le_bytes()); // videoClass = RAW
        p.extend_from_slice(&0u16.to_le_bytes()); // audioClass
        p.extend_from_slice(&0u32.to_le_bytes()); // videoFrameCount, patched
        p.extend_from_slice(&0u32.to_le_bytes()); // audioFrameCount
        p.extend_from_slice(&fps_num.to_le_bytes());
        p.extend_from_slice(&fps_den.to_le_bytes());
        let mut w = Self {
            buf: Vec::new(),
            frames: 0,
        };
        w.block(*b"MLVI", u64::from_le_bytes(*b"v2.0\0\0\0\0"), &p);
        w
    }
    fn block(&mut self, tag: [u8; 4], timestamp: u64, payload: &[u8]) -> &mut Self {
        self.buf.extend_from_slice(&tag);
        self.buf
            .extend_from_slice(&(16 + payload.len() as u32).to_le_bytes());
        self.buf.extend_from_slice(&timestamp.to_le_bytes());
        self.buf.extend_from_slice(payload);
        self
    }
    /// RAWI for `width` x `height` frames from a `buffer` sized sensor
    /// buffer, RGGB at the active-area origin, identity colour matrix, D65.
    pub fn rawi(
        &mut self,
        (width, height): (u16, u16),
        buffer: (i32, i32),
        bpp: u32,
        (black, white): (i32, i32),
        geometry: Geometry,
    ) -> &mut Self {
        let mut p = Vec::new();
        let i32s = |p: &mut Vec<u8>, values: &[i32]| {
            for v in values {
                p.extend_from_slice(&v.to_le_bytes());
            }
        };
        p.extend_from_slice(&width.to_le_bytes());
        p.extend_from_slice(&height.to_le_bytes());
        p.extend_from_slice(&1u32.to_le_bytes()); // api_version
        p.extend_from_slice(&[0; 4]); // buffer pointer slot
        let pitch = buffer.0 * bpp as i32 / 8;
        i32s(
            &mut p,
            &[
                buffer.1,
                buffer.0,
                pitch,
                pitch * buffer.1,
                bpp as i32,
                black,
                white,
            ],
        );
        let [y1, x1, y2, x2] = geometry.active_area;
        i32s(&mut p, &[0, 0, x2 - x1, y2 - y1]); // crop: the whole active area
        i32s(&mut p, &geometry.active_area);
        i32s(&mut p, &[0, 1]); // exposure_bias
        p.extend_from_slice(&0x0201_0100u32.to_le_bytes()); // RGGB
        i32s(&mut p, &[21]); // calibration_illuminant1
        for r in 0..3 {
            for c in 0..3 {
                i32s(&mut p, &[if r == c { 10000 } else { 0 }, 10000]);
            }
        }
        i32s(&mut p, &[0]); // dynamic_range
        self.block(*b"RAWI", 0, &p)
    }
    /// RAWC with the readout's horizontal and vertical binning and
    /// skipping, `[binning_x, skipping_x, binning_y, skipping_y]`.
    #[allow(dead_code)]
    pub fn rawc(&mut self, readout: [u8; 4]) -> &mut Self {
        let mut p = Vec::new();
        for v in [5568u16, 3708, 100, 0] {
            p.extend_from_slice(&v.to_le_bytes());
        }
        p.extend_from_slice(&readout);
        p.extend_from_slice(&[0; 4]); // offsets
        self.block(*b"RAWC", 0, &p)
    }
    pub fn idnt(&mut self, name: &str, serial: &str) -> &mut Self {
        let mut p = Vec::new();
        p.extend_from_slice(&fixed::<32>(name));
        p.extend_from_slice(&0x8000_0287u32.to_le_bytes());
        p.extend_from_slice(&fixed::<32>(serial));
        self.block(*b"IDNT", 0, &p)
    }
    pub fn expo(&mut self, timestamp: u64, iso: u32, shutter_us: u64) -> &mut Self {
        let mut p = Vec::new();
        for v in [0, iso, iso, 0] {
            p.extend_from_slice(&v.to_le_bytes());
        }
        p.extend_from_slice(&shutter_us.to_le_bytes());
        self.block(*b"EXPO", timestamp, &p)
    }
    /// WBAL with the camera's gains (1024 over the multiplier).
    pub fn wbal(&mut self, timestamp: u64, gains: [u32; 3]) -> &mut Self {
        let mut p = Vec::new();
        for v in [1, 6500, gains[0], gains[1], gains[2], 0, 0] {
            p.extend_from_slice(&v.to_le_bytes());
        }
        self.block(*b"WBAL", timestamp, &p)
    }
    /// An uncompressed frame packed at `bpp`.
    pub fn vidf(
        &mut self,
        timestamp: u64,
        frame_number: u32,
        geometry: Geometry,
        pixels: &[u16],
        bpp: u32,
    ) -> &mut Self {
        let mut data = Vec::new();
        pack(bpp, pixels, &mut data);
        let mut p = Vec::new();
        p.extend_from_slice(&frame_number.to_le_bytes());
        for v in [geometry.crop_pos.0, geometry.crop_pos.1] {
            p.extend_from_slice(&v.to_le_bytes());
        }
        for v in [geometry.crop_pos.0, geometry.crop_pos.1] {
            p.extend_from_slice(&v.to_le_bytes());
        }
        p.extend_from_slice(&0u32.to_le_bytes()); // frameSpace
        p.extend_from_slice(&data);
        self.block(*b"VIDF", timestamp, &p);
        self.frames += 1;
        self
    }
    pub fn finish(mut self) -> Vec<u8> {
        self.buf[36..40].copy_from_slice(&self.frames.to_le_bytes());
        self.buf
    }
}
fn fixed<const N: usize>(s: &str) -> [u8; N] {
    let mut out = [0; N];
    out[..s.len().min(N - 1)].copy_from_slice(&s.as_bytes()[..s.len().min(N - 1)]);
    out
}
/// Write a 16x12 uncompressed 14-bit clip of `frames` frames to `path`.
pub fn write_clip(path: &std::path::Path, frames: u16) {
    let geometry = Geometry {
        crop_pos: (0, 0),
        active_area: [0, 0, 12, 16],
    };
    let mut w = MlvWriter::new(25, 1);
    w.rawi((16, 12), (16, 12), 14, (2048, 15000), geometry)
        .idnt("Canon EOS 5D Mark III", "1")
        .wbal(1, [458, 1024, 600]);
    for f in 0..frames {
        let pixels: Vec<u16> = (0..16 * 12)
            .map(|i| 2048 + (i * 41 + f * 7) % 9000)
            .collect();
        w.vidf(10 + u64::from(f), u32::from(f), geometry, &pixels, 14);
    }
    std::fs::write(path, w.finish()).unwrap();
}
