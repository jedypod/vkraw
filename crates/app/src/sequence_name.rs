//! Output names of image-sequence frames from a template such as
//! `{name}/{name}.%05d.exr`. The rendered template takes the sequence's place
//! in the mirrored source tree, as its movie does: a clip's place is the clip
//! file, so the default writes a folder beside it; a file sequence's place is
//! its folder, so the default writes into a folder of the same name and
//! `{name}.%05d.exr` writes beside the folder. `{dir}` is the folder holding
//! the frames or clip; inputs named directly have none, and the empty
//! folders that leaves are dropped.
use crate::{discovery::DiscoveredInput, sequence};
use anyhow::{Context, Result, bail, ensure};
use std::{
    ffi::{OsStr, OsString},
    path::{Path, PathBuf},
};
use vkraw_core::{raw::Samples, source};

pub const DEFAULT: &str = "{name}/{name}.%05d.exr";
/// The output number of a clip's first frame unless a start frame is set.
pub const CLIP_START: u64 = 1001;

#[derive(Clone, Debug, PartialEq, Eq)]
enum Part {
    Text(String),
    Name,
    Dir,
    Width,
    Height,
    /// The frame number, zero-padded to this many digits.
    Frame(usize),
}
/// A validated template: relative, `/`-separated, one frame number, `.exr`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Template {
    parts: Vec<Part>,
}
/// How sequence frames are named.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Naming {
    pub template: Template,
    /// The first output number; None keeps file sequences' own numbers and
    /// starts clips at [`CLIP_START`].
    pub start: Option<u64>,
}
impl Default for Naming {
    fn default() -> Self {
        Self {
            template: Template::parse(DEFAULT).expect("default template"),
            start: None,
        }
    }
}
/// The values a template renders.
pub struct Values<'a> {
    pub name: &'a OsStr,
    pub dir: &'a OsStr,
    pub size: Option<(usize, usize)>,
    pub frame: u64,
}

impl Template {
    pub fn parse(text: &str) -> Result<Self> {
        let mut parts = Vec::new();
        let mut text_part = String::new();
        let mut chars = text.chars().peekable();
        let flush = |text: &mut String, parts: &mut Vec<Part>| {
            if !text.is_empty() {
                parts.push(Part::Text(std::mem::take(text)));
            }
        };
        while let Some(c) = chars.next() {
            match c {
                '{' => {
                    let token: String = chars.by_ref().take_while(|&c| c != '}').collect();
                    let part = match token.as_str() {
                        "name" => Part::Name,
                        "dir" => Part::Dir,
                        "width" => Part::Width,
                        "height" => Part::Height,
                        _ => bail!(
                            "unknown token {{{token}}}; use {{name}}, {{dir}}, {{width}} or {{height}}"
                        ),
                    };
                    flush(&mut text_part, &mut parts);
                    parts.push(part);
                }
                '}' => bail!("unmatched '}}'"),
                '#' => {
                    let mut digits = 1;
                    while chars.next_if_eq(&'#').is_some() {
                        digits += 1;
                    }
                    flush(&mut text_part, &mut parts);
                    parts.push(Part::Frame(digits));
                }
                '%' => {
                    let spec: String = chars.by_ref().take_while(|&c| c != 'd').collect();
                    let digits = match spec.as_str() {
                        "" => 0,
                        _ => spec
                            .strip_prefix('0')
                            .and_then(|n| n.parse().ok())
                            .filter(|n| (1..=9).contains(n))
                            .with_context(|| format!("unsupported frame number %{spec}d; use %d or %0Nd with N from 1 to 9"))?,
                    };
                    flush(&mut text_part, &mut parts);
                    parts.push(Part::Frame(digits));
                }
                '\\' => bail!("separate folders with '/'"),
                c => text_part.push(c),
            }
        }
        flush(&mut text_part, &mut parts);
        let frames = parts.iter().filter(|p| matches!(p, Part::Frame(_))).count();
        ensure!(
            frames == 1,
            "a sequence name needs exactly one frame number (%05d or #####), found {frames}"
        );
        ensure!(
            matches!(parts.last(), Some(Part::Text(t)) if t.to_ascii_lowercase().ends_with(".exr")),
            "a sequence name must end in .exr"
        );
        let template = Self { parts };
        // Check the folder structure with stand-in values.
        let sample = template.render(&Values {
            name: OsStr::new("n"),
            dir: OsStr::new("d"),
            size: Some((1, 1)),
            frame: 1,
        });
        let text = sample.to_string_lossy();
        ensure!(!text.starts_with('/'), "a sequence name must be relative");
        ensure!(
            text.split('/')
                .all(|c| !c.is_empty() && c != "." && c != ".."),
            "a sequence name cannot contain empty, '.' or '..' folders"
        );
        Ok(template)
    }
    /// Whether the template makes a folder for the frames.
    pub fn has_folder(&self) -> bool {
        self.parts
            .iter()
            .any(|p| matches!(p, Part::Text(t) if t.contains('/')))
    }
    fn uses_size(&self) -> bool {
        self.parts
            .iter()
            .any(|p| matches!(p, Part::Width | Part::Height))
    }
    /// The relative output path. Size tokens render as `0` without a size.
    pub fn render(&self, values: &Values) -> PathBuf {
        let (width, height) = values.size.unwrap_or_default();
        let mut out = OsString::new();
        for part in &self.parts {
            match part {
                Part::Text(t) => out.push(t),
                Part::Name => out.push(values.name),
                Part::Dir => out.push(values.dir),
                Part::Width => out.push(width.to_string()),
                Part::Height => out.push(height.to_string()),
                Part::Frame(digits) => out.push(format!("{:0digits$}", values.frame)),
            }
        }
        PathBuf::from(out)
    }
}

/// A sequence's `{name}`: a clip's stem, or a file sequence's prefix without
/// trailing separators, falling back to its folder's name for frames named
/// by number alone.
pub fn sequence_name(key: &sequence::Key) -> OsString {
    if key.clip {
        return key.prefix.clone();
    }
    let prefix = key.prefix.to_string_lossy();
    let trimmed = prefix.trim_end_matches(['_', '-', '.', ' ']);
    if trimmed.is_empty() {
        key.directory
            .file_name()
            .map_or_else(|| "sequence".into(), OsString::from)
    } else if trimmed.len() == prefix.len() {
        key.prefix.clone()
    } else {
        trimmed.into()
    }
}

/// A sequence among the inputs being named: its key, the number of its
/// first frame in the whole sequence (which may not be among the inputs), and
/// its members as input index and number.
pub struct Group<'a> {
    pub key: &'a sequence::Key,
    pub first: u64,
    pub members: Vec<(usize, u64)>,
}
/// The groups of `sequences` whose members `index` maps to inputs.
pub fn groups<'a, T: Copy + 'a>(
    sequences: &'a [impl std::borrow::Borrow<sequence::Sequence<T>>],
    index: impl Fn(T) -> Option<usize>,
) -> Vec<Group<'a>> {
    sequences
        .iter()
        .map(|s| s.borrow())
        .map(|s| Group {
            key: &s.key,
            first: s.members[0].number,
            members: s
                .members
                .iter()
                .filter_map(|m| Some((index(m.id)?, m.number)))
                .collect(),
        })
        .filter(|g| !g.members.is_empty())
        .collect()
}
/// Rename the outputs of every sequence among `inputs` themselves: all clips,
/// and file sequences when `files` is set.
pub fn apply_detected(inputs: &mut [DiscoveredInput], naming: &Naming, files: bool) -> Result<()> {
    let sequences = sequence::detect(
        inputs
            .iter()
            .enumerate()
            .filter(|(_, i)| files || i.source.index.is_some())
            .map(|(i, input)| (i, input.located.as_path(), input.source.index)),
    );
    apply(inputs, naming, &groups(&sequences, Some))
}
/// Rename the outputs of the members of `groups`. Other inputs keep their
/// mirrored names.
pub fn apply(inputs: &mut [DiscoveredInput], naming: &Naming, groups: &[Group]) -> Result<()> {
    for group in groups {
        let name = sequence_name(group.key);
        for &(id, number) in &group.members {
            let input = &mut inputs[id];
            let frame = match (group.key.clip, naming.start) {
                (_, Some(start)) => start + (number - group.first),
                (true, None) => CLIP_START + number,
                (false, None) => number,
            };
            let size = if naming.template.uses_size() {
                // The recorded resolution, whatever a clip is asked to decode.
                let probed = source::probe(&input.source, Samples::Mosaic)?.with_context(|| {
                    format!(
                        "{}: resolution unknown for {{width}}/{{height}}",
                        input.source
                    )
                })?;
                Some((probed.size.width, probed.size.height))
            } else {
                None
            };
            let mirrored = &input.relative_output;
            let folder = mirrored.parent().filter(|p| !p.as_os_str().is_empty());
            let dir = folder.and_then(Path::file_name).unwrap_or_default();
            // The sequence's place: a clip's folder, a file sequence's parent.
            let base = match group.key.clip {
                true => folder,
                false => folder.and_then(Path::parent),
            }
            .unwrap_or(Path::new(""));
            let rendered = naming.template.render(&Values {
                name: &name,
                dir,
                size,
                frame,
            });
            // An empty `{dir}` leaves a leading or doubled separator.
            let rendered: PathBuf = rendered
                .components()
                .filter(|c| matches!(c, std::path::Component::Normal(_)))
                .collect();
            input.relative_output = base.join(rendered);
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use vkraw_core::source::FrameSource;

    fn render(template: &str, frame: u64) -> String {
        Template::parse(template)
            .unwrap()
            .render(&Values {
                name: OsStr::new("A001"),
                dir: OsStr::new("shoot"),
                size: Some((1920, 1080)),
                frame,
            })
            .to_string_lossy()
            .into_owned()
    }
    #[test]
    fn templates_render_tokens_and_padded_numbers() {
        assert_eq!(render(DEFAULT, 1001), "A001/A001.01001.exr");
        assert_eq!(render("{name}.####.exr", 7), "A001.0007.exr");
        assert_eq!(render("{name}_%d.EXR", 7), "A001_7.EXR");
        assert_eq!(render("{name}.#.exr", 12345), "A001.12345.exr");
        assert_eq!(
            render("{dir}/{width}x{height}/{name}.%05d.exr", 1),
            "shoot/1920x1080/A001.00001.exr"
        );
        assert!(Template::parse(DEFAULT).unwrap().has_folder());
        assert!(!Template::parse("{name}.%05d.exr").unwrap().has_folder());
        assert!(
            !Template::parse("{dir}_{name}.%05d.exr")
                .unwrap()
                .has_folder()
        );
    }
    #[test]
    fn invalid_templates_are_rejected() {
        for (template, message) in [
            ("{name}.exr", "exactly one frame number"),
            ("{name}.%05d.%05d.exr", "exactly one frame number"),
            ("{name}.%05d", "end in .exr"),
            ("{clip}.%05d.exr", "unknown token"),
            ("{name.%05d.exr", "unknown token"),
            ("name}.%05d.exr", "unmatched"),
            ("{name}.%5d.exr", "unsupported frame number"),
            ("{name}.%010d.exr", "unsupported frame number"),
            ("/{name}.%05d.exr", "relative"),
            ("../{name}.%05d.exr", "'..'"),
            ("{dir}//{name}.%05d.exr", "empty"),
            ("{dir}\\{name}.%05d.exr", "'/'"),
        ] {
            let error = Template::parse(template).unwrap_err().to_string();
            assert!(error.contains(message), "{template}: {error}");
        }
    }
    #[test]
    fn sequence_names_trim_separators_and_fall_back_to_the_folder() {
        let key = |prefix: &str, clip| sequence::Key {
            directory: "/raw/A001".into(),
            prefix: prefix.into(),
            extension: "dng".into(),
            clip,
        };
        assert_eq!(sequence_name(&key("A001_C002_", false)), "A001_C002");
        assert_eq!(sequence_name(&key("", false)), "A001");
        assert_eq!(sequence_name(&key("M06-1218", true)), "M06-1218");
    }
    fn input(path: &str, index: Option<u32>, relative: &str) -> DiscoveredInput {
        DiscoveredInput {
            located: path.into(),
            source: FrameSource {
                path: path.into(),
                index,
            },
            relative_output: relative.into(),
            root: None,
            namespace: None,
        }
    }
    fn outputs(inputs: &[DiscoveredInput]) -> Vec<String> {
        inputs
            .iter()
            .map(|i| i.relative_output.to_string_lossy().into_owned())
            .collect()
    }
    #[test]
    fn clips_start_at_1001_and_files_keep_their_numbers() {
        let mut inputs = vec![
            input("/r/shoot/A001.MLV", Some(0), "shoot/A001.exr"),
            input("/r/shoot/A001.MLV", Some(1), "shoot/A001.exr"),
            input("/r/shoot/B/B_0010.dng", None, "shoot/B/B_0010.exr"),
            input("/r/shoot/B/B_0011.dng", None, "shoot/B/B_0011.exr"),
            input("/r/shoot/still.dng", None, "shoot/still.exr"),
        ];
        let mut named = inputs.clone();
        apply_detected(&mut named, &Naming::default(), true).unwrap();
        assert_eq!(
            outputs(&named),
            [
                "shoot/A001/A001.01001.exr",
                "shoot/A001/A001.01002.exr",
                "shoot/B/B.00010.exr",
                "shoot/B/B.00011.exr",
                "shoot/still.exr"
            ]
        );
        // Beside the clip and in place of the sequence folder, from 1.
        let naming = Naming {
            template: Template::parse("{name}.####.exr").unwrap(),
            start: Some(1),
        };
        let mut flat = inputs.clone();
        apply_detected(&mut flat, &naming, true).unwrap();
        assert_eq!(
            outputs(&flat),
            [
                "shoot/A001.0001.exr",
                "shoot/A001.0002.exr",
                "shoot/B.0001.exr",
                "shoot/B.0002.exr",
                "shoot/still.exr"
            ]
        );
        // Without file sequence detection only clips are renamed.
        apply_detected(&mut inputs, &Naming::default(), false).unwrap();
        assert_eq!(
            &outputs(&inputs)[2..4],
            ["shoot/B/B_0010.exr", "shoot/B/B_0011.exr"]
        );
    }
    #[test]
    fn loose_inputs_have_no_folder() {
        let mut inputs = vec![input("/r/shoot/A001.MLV", Some(4), "A001.exr")];
        apply_detected(&mut inputs, &Naming::default(), true).unwrap();
        assert_eq!(outputs(&inputs), ["A001/A001.01005.exr"]);
    }
}

#[cfg(test)]
mod selection_tests {
    use super::*;
    use vkraw_core::source::FrameSource;
    #[test]
    fn a_selection_is_named_as_in_its_whole_sequence() {
        let key = sequence::Key {
            directory: "/r/shoot".into(),
            prefix: "B_".into(),
            extension: "dng".into(),
            clip: false,
        };
        let sequence = sequence::Sequence {
            key,
            members: (10..13)
                .map(|n| sequence::Member {
                    number: n,
                    padding: 4,
                    id: n,
                })
                .collect(),
        };
        // Only frame 12 is submitted.
        let mut inputs = vec![DiscoveredInput {
            located: "/r/shoot/B_0012.dng".into(),
            source: FrameSource::still("/r/shoot/B_0012.dng"),
            relative_output: "shoot/B_0012.exr".into(),
            root: None,
            namespace: None,
        }];
        let naming = Naming {
            template: Template::parse("{name}.%04d.exr").unwrap(),
            start: Some(1),
        };
        // The file sequence's folder shoot/ is replaced.
        let sequences = [sequence];
        let groups = groups(&sequences, |id| (id == 12).then_some(0));
        apply(&mut inputs, &naming, &groups).unwrap();
        assert_eq!(inputs[0].relative_output, Path::new("B.0003.exr"));
    }
}
