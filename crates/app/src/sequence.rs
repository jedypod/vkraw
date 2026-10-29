//! Groups of supplied frames: every clip's frames, and stills by filename.
//! Detection never discovers siblings.
use std::{
    collections::BTreeMap,
    ffi::{OsStr, OsString},
    path::{Path, PathBuf},
};

/// A sequence's identity is independent of padding, range and queue ordering.
#[derive(Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct Key {
    pub directory: PathBuf,
    /// A still's name before its number, or a clip's file stem.
    pub prefix: OsString,
    pub extension: OsString,
    /// The frames of one clip file, numbered by their index in it.
    pub clip: bool,
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Member<T> {
    pub number: u64,
    pub padding: usize,
    pub id: T,
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Sequence<T> {
    pub key: Key,
    pub members: Vec<Member<T>>,
}
impl<T> Sequence<T> {
    pub fn label(&self) -> String {
        let first = &self.members[0];
        let last = &self.members[self.members.len() - 1];
        if self.key.clip {
            return format!(
                "{}.{} [{}-{}]",
                self.key.prefix.to_string_lossy(),
                self.key.extension.to_string_lossy(),
                first.number,
                last.number
            );
        }
        format!(
            "{}[{:0width$}-{:0end_width$}].{}",
            self.key.prefix.to_string_lossy(),
            first.number,
            last.number,
            self.key.extension.to_string_lossy(),
            width = first.padding,
            end_width = last.padding
        )
    }
}
/// The fraction of a group's numbered range that must be present for it to
/// be a sequence.
pub const MIN_FILL: f64 = 0.8;
/// Split the final maximal run of ASCII decimal digits, retaining native names.
pub fn parse(path: &Path) -> Option<(Key, u64, usize)> {
    let (prefix, digits) = split_stem(path.file_stem()?)?;
    let number = digits.parse().ok()?;
    Some((
        Key {
            directory: path.parent()?.to_owned(),
            prefix,
            extension: path.extension()?.to_ascii_lowercase(),
            clip: false,
        },
        number,
        digits.len(),
    ))
}
#[cfg(unix)]
fn split_stem(stem: &OsStr) -> Option<(OsString, String)> {
    use std::os::unix::ffi::{OsStrExt, OsStringExt};
    let units = stem.as_bytes();
    let start = units
        .iter()
        .rposition(|b| !b.is_ascii_digit())
        .map_or(0, |i| i + 1);
    if start == units.len() {
        return None;
    }
    let digits = std::str::from_utf8(&units[start..]).ok()?.to_owned();
    Some((OsString::from_vec(units[..start].to_vec()), digits))
}
#[cfg(windows)]
fn split_stem(stem: &OsStr) -> Option<(OsString, String)> {
    use std::os::windows::ffi::{OsStrExt, OsStringExt};
    let units: Vec<_> = stem.encode_wide().collect();
    let start = units
        .iter()
        .rposition(|b| !(48..=57).contains(b))
        .map_or(0, |i| i + 1);
    if start == units.len() {
        return None;
    }
    let digits = String::from_utf16(&units[start..]).ok()?;
    Some((OsString::from_wide(&units[..start]), digits))
}
/// The sequence key of a clip file's frames.
fn clip_key(path: &Path) -> Option<Key> {
    Some(Key {
        directory: path.parent()?.to_owned(),
        prefix: path.file_stem()?.to_owned(),
        extension: path.extension()?.to_ascii_lowercase(),
        clip: true,
    })
}
/// Group `(id, path, clip index)` inputs. A clip's frames always form a
/// sequence numbered by index. Stills need two members, unique numbers and at
/// least [`MIN_FILL`] of the numbered range present; ambiguous aliases and
/// sparsely numbered stills stay ordinary files. Sort numbers numerically,
/// ignoring padding differences and retaining gaps.
pub fn detect<'a, T: Copy>(
    inputs: impl IntoIterator<Item = (T, &'a Path, Option<u32>)>,
) -> Vec<Sequence<T>> {
    let mut groups: BTreeMap<Key, Vec<Member<T>>> = BTreeMap::new();
    for (id, path, index) in inputs {
        let parsed = match index {
            Some(index) => clip_key(path).map(|key| (key, u64::from(index), 0)),
            None => parse(path),
        };
        if let Some((key, number, padding)) = parsed {
            groups.entry(key).or_default().push(Member {
                number,
                padding,
                id,
            });
        }
    }
    groups
        .into_iter()
        .filter_map(|(key, mut members)| {
            members.sort_by_key(|m| m.number);
            if key.clip {
                return Some(Sequence { key, members });
            }
            if members.len() < 2 {
                return None;
            }
            if members.windows(2).any(|w| w[0].number == w[1].number) {
                return None;
            }
            let span = members[members.len() - 1].number - members[0].number + 1;
            if (members.len() as f64) < MIN_FILL * span as f64 {
                return None;
            }
            Some(Sequence { key, members })
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn trailing_digits_allow_any_separator_and_padding() {
        for prefix in ["clip.", "clip_", "clip-", "clip", "clip @ ", "été_"] {
            let a = format!("/shoot/{prefix}000075.DNG");
            let b = format!("/shoot/{prefix}76.dng");
            let (key, n, width) = parse(Path::new(&a)).unwrap();
            assert_eq!((n, width), (75, 6));
            assert_eq!(key, parse(Path::new(&b)).unwrap().0);
            let seqs = detect([(0, Path::new(&b), None), (1, Path::new(&a), None)]);
            assert_eq!(seqs.len(), 1);
            assert_eq!(
                seqs[0].members.iter().map(|m| m.number).collect::<Vec<_>>(),
                [75, 76]
            );
        }
        assert_eq!(
            parse(Path::new("/s/A002_998_20261017_000075.DNG"))
                .unwrap()
                .0
                .prefix,
            "A002_998_20261017_"
        );
        assert!(parse(Path::new("clip12x.dng")).is_none());
        assert!(parse(Path::new("clip18446744073709551616.dng")).is_none());
    }
    #[test]
    fn groups_keep_gaps_and_isolate_folders_prefixes_and_extensions() {
        let paths = [
            "/a/f1.dng",
            "/a/f0002.DNG",
            "/a/f4.dng",
            "/a/f5.dng",
            "/b/f2.dng",
            "/a/x2.dng",
            "/a/f2.nef",
            "/a/plain.dng",
        ];
        let seqs = detect(
            paths
                .iter()
                .enumerate()
                .map(|(id, p)| (id, Path::new(p), None)),
        );
        assert_eq!(seqs.len(), 1);
        assert_eq!(
            seqs[0]
                .members
                .iter()
                .map(|m| (m.number, m.id))
                .collect::<Vec<_>>(),
            [(1, 0), (2, 1), (4, 2), (5, 3)]
        );
        assert_eq!(seqs[0].label(), "f[1-5].dng");
    }
    #[test]
    fn sparsely_numbered_groups_stay_ordinary_files() {
        let detect_numbers = |numbers: &[u64]| {
            let paths: Vec<_> = numbers
                .iter()
                .map(|n| PathBuf::from(format!("/a/IMG_{n:04}.CR2")))
                .collect();
            detect(
                paths
                    .iter()
                    .enumerate()
                    .map(|(i, p)| (i, p.as_path(), None)),
            )
        };
        // 4 of 5 frames: exactly the minimum fill.
        assert_eq!(detect_numbers(&[1, 2, 3, 5]).len(), 1);
        assert!(detect_numbers(&[1, 2, 5]).is_empty());
        assert!(detect_numbers(&[12, 47, 103]).is_empty());
        assert!(detect_numbers(&[1, 3]).is_empty());
    }
    #[test]
    fn duplicate_frame_numbers_leave_the_entire_group_ungrouped() {
        let paths = ["f1.dng", "f01.DNG", "f2.dng"];
        assert!(
            detect(
                paths
                    .iter()
                    .enumerate()
                    .map(|(i, p)| (i, Path::new(p), None))
            )
            .is_empty()
        );
    }
    #[cfg(unix)]
    #[test]
    fn native_filename_prefixes_are_lossless() {
        use std::os::unix::ffi::OsStrExt;
        let a = Path::new(std::ffi::OsStr::from_bytes(b"/a/clip\xff001.dng"));
        let b = Path::new(std::ffi::OsStr::from_bytes(b"/a/clip\xff002.dng"));
        let c = Path::new(std::ffi::OsStr::from_bytes(b"/a/clip\xfe003.dng"));
        let groups = detect([(0, a, None), (1, b, None), (2, c, None)]);
        assert_eq!(groups.len(), 1);
        assert_eq!(groups[0].key.prefix.as_bytes(), b"clip\xff");
    }
    #[test]
    fn a_clip_is_always_one_sequence_numbered_by_index() {
        let clip = Path::new("/shoot/A001.MLV");
        let still = Path::new("/shoot/A001_0001.dng");
        let groups = detect([
            (0, clip, Some(2)),
            (1, clip, Some(0)),
            (2, still, None),
            (3, Path::new("/shoot/B002.MLV"), Some(0)),
        ]);
        assert_eq!(groups.len(), 2);
        assert!(groups.iter().all(|g| g.key.clip));
        assert_eq!(groups[0].label(), "A001.mlv [0-2]");
        assert_eq!(
            groups[0].members.iter().map(|m| m.id).collect::<Vec<_>>(),
            [1, 0]
        );
        assert_eq!(groups[1].members.len(), 1);
    }
}
