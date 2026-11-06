//! Blackmagic RAW clips decode through the source front door. The clips are
//! fixture samples in movies written by vkraw's own writer; every test skips
//! without `BRAW_FIXTURES`.
#[path = "../../../tests/support/braw.rs"]
mod braw;
use braw::{fixture, fixtures, write_clip};

/// The movies the tests build are ones braw_rs reads: the `brxq` track, the
/// sample table in frame order and the clip metadata.
#[test]
fn braw_rs_reads_the_test_movies() {
    let Some(dir) = fixtures("braw_rs_reads_the_test_movies") else {
        return;
    };
    let temp = tempfile::tempdir().unwrap();
    for f in [fixture("pocket4k"), fixture("cc6k_c116")] {
        let path = temp.path().join(format!("{}.braw", f.name));
        let sample = write_clip(&dir, &path, f, 3);
        let mut clip = braw_rs::Clip::open(&path).unwrap();
        assert_eq!(&clip.fourcc(), b"brxq");
        assert_eq!(clip.frame_count(), 3);
        assert_eq!(clip.timescale(), f.timescale);
        assert_eq!(clip.sample_duration(2), Some(f.frame_duration));
        for i in 0..3 {
            assert_eq!(clip.read_frame(i).unwrap(), sample, "{} frame {i}", f.name);
        }
        let meta = clip.metadata();
        assert_eq!(meta.camera_type(), Some(f.camera_type));
        assert_eq!(meta.manufacturer(), Some(f.manufacturer));
        assert_eq!(meta.crop_origin(), Some(f.crop_origin));
        assert_eq!(meta.crop_size(), Some(f.crop_size));
        assert_eq!(meta.viewing_bmdgen(), Some(f.viewing_bmdgen));
        assert_eq!(meta.anamorphic(), f.anamorphic);
    }
}
