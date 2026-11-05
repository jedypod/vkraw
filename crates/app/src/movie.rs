//! One ProRes movie per image sequence among the submitted frames. Planning only
//! reads the filesystem, and opens clips for their frame rate.
use crate::{
    discovery::DiscoveredInput, output::Action, sequence, sequence_name::sequence_name,
    settings::Existing,
};
use anyhow::{Context, Result, ensure};
use std::{
    collections::HashSet,
    fs,
    path::{Path, PathBuf},
};
use vkraw_core::prores::FrameRate;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MoviePlan {
    pub output: PathBuf,
    /// Indices of the sequence's inputs, in frame order.
    pub members: Vec<usize>,
    /// Each member's movie frame: its number less the first member's.
    pub slots: Vec<usize>,
    /// Movie length, gaps included.
    pub frames: usize,
    /// A clip's own frame rate; file sequences use the configured rate.
    pub rate: Option<FrameRate>,
    pub action: Action,
}
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Plan {
    pub movies: Vec<MoviePlan>,
    /// Inputs outside every sequence, which movies cannot include.
    pub standalone: Vec<usize>,
}
impl Plan {
    /// Create the folders of every movie to be written. Call only after the plan is
    /// accepted.
    pub fn create_directories(&self) -> Result<()> {
        for movie in self.movies.iter().filter(|m| m.action == Action::Write) {
            if let Some(parent) = movie.output.parent().filter(|p| !p.as_os_str().is_empty()) {
                fs::create_dir_all(parent)
                    .with_context(|| format!("create output directory {}", parent.display()))?;
            }
        }
        Ok(())
    }
}

/// Map each sequence of `inputs` to a movie named after it below `directory`,
/// rejecting two sequences that would share a movie. A clip's movie takes the
/// clip's place in the mirrored source tree; a file sequence's takes its
/// folder's place. Inputs carry their mirrored, unrenamed output paths.
pub fn plan(inputs: &[DiscoveredInput], directory: &Path, existing: Existing) -> Result<Plan> {
    let sequences = sequence::detect(
        inputs
            .iter()
            .enumerate()
            .map(|(i, input)| (i, input.located.as_path(), input.source.index)),
    );
    let mut in_sequence = vec![false; inputs.len()];
    let mut outputs = HashSet::new();
    let mut movies = Vec::new();
    for sequence in &sequences {
        let first = &sequence.members[0];
        let mirrored = &inputs[first.id].relative_output;
        let folder = match sequence.key.clip {
            true => mirrored.parent(),
            false => mirrored.parent().and_then(Path::parent),
        };
        let mut name = sequence_name(&sequence.key);
        name.push(".mov");
        let output = directory.join(folder.unwrap_or(Path::new(""))).join(name);
        let rate = match sequence.key.clip {
            true => {
                let path = &inputs[first.id].source.path;
                let (numerator, denominator) = vkraw_core::source::open_clip(path)?.summary().fps;
                Some(
                    FrameRate::new(numerator, denominator)
                        .with_context(|| format!("frame rate of {}", path.display()))?,
                )
            }
            false => None,
        };
        ensure!(
            outputs.insert(output.clone()),
            "two sequences would both write {}",
            output.display()
        );
        let action = match fs::metadata(&output) {
            Ok(metadata) => {
                ensure!(
                    metadata.is_file(),
                    "output is not a regular file: {}",
                    output.display()
                );
                // A ProRes RAW clip rendered beside itself is named like its
                // source: never replace or skip an input.
                let canonical = fs::canonicalize(&output)
                    .with_context(|| format!("inspect {}", output.display()))?;
                ensure!(
                    !sequence
                        .members
                        .iter()
                        .any(|m| inputs[m.id].source.path == canonical),
                    "{} is an input of its own movie; choose another output folder",
                    output.display()
                );
                match existing {
                    Existing::Replace => Action::Write,
                    Existing::Skip => Action::Skip,
                }
            }
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Action::Write,
            Err(e) => return Err(e).with_context(|| format!("inspect {}", output.display())),
        };
        let numbers = sequence.members.iter().map(|m| m.number - first.number);
        let slots: Vec<usize> = numbers
            .map(usize::try_from)
            .collect::<Result<_, _>>()
            .context("sequence numbering spans too many frames")?;
        for member in &sequence.members {
            in_sequence[member.id] = true;
        }
        movies.push(MoviePlan {
            output,
            members: sequence.members.iter().map(|m| m.id).collect(),
            frames: slots[slots.len() - 1] + 1,
            slots,
            rate,
            action,
        });
    }
    Ok(Plan {
        movies,
        standalone: (0..inputs.len()).filter(|&i| !in_sequence[i]).collect(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    fn input(path: &str) -> DiscoveredInput {
        let path = PathBuf::from(path);
        let mut relative = PathBuf::from("shoot").join(path.file_name().unwrap());
        relative.set_extension("exr");
        DiscoveredInput {
            located: path.clone(),
            source: path.into(),
            relative_output: relative,
            root: None,
            namespace: None,
        }
    }
    #[test]
    fn sequences_become_movies_with_gaps_and_standalone_frames_are_listed() {
        let inputs: Vec<_> = [
            "/raw/A002_998_000003.dng",
            "/raw/A002_998_000001.dng",
            "/raw/A002_998_000005.dng",
            "/raw/A002_998_000004.dng",
            "/raw/still.dng",
            "/raw/0007.dng",
            "/raw/0008.dng",
        ]
        .into_iter()
        .map(input)
        .collect();
        let dir = tempfile::tempdir().unwrap();
        let plan = plan(&inputs, dir.path(), Existing::Skip).unwrap();
        assert_eq!(plan.standalone, [4]);
        let a = &plan.movies[1];
        // Frames mirrored into shoot/: the movie replaces that folder.
        assert_eq!(a.output, dir.path().join("A002_998.mov"));
        assert_eq!(a.rate, None);
        assert_eq!(a.members, [1, 0, 3, 2]);
        assert_eq!(a.slots, [0, 2, 3, 4]);
        assert_eq!(a.frames, 5);
        assert_eq!(a.action, Action::Write);
        // Frames named by number alone take their folder's name.
        assert_eq!(plan.movies[0].output, dir.path().join("raw.mov"));
    }
    #[test]
    fn existing_movies_are_kept_or_replaced_and_shared_names_rejected() {
        let dir = tempfile::tempdir().unwrap();
        let inputs: Vec<_> = ["/a/clip_1.dng", "/a/clip_2.dng"]
            .into_iter()
            .map(input)
            .collect();
        fs::write(dir.path().join("clip.mov"), b"old").unwrap();
        assert_eq!(
            plan(&inputs, dir.path(), Existing::Skip).unwrap().movies[0].action,
            Action::Skip
        );
        assert_eq!(
            plan(&inputs, dir.path(), Existing::Replace).unwrap().movies[0].action,
            Action::Write
        );
        let mut both = inputs.clone();
        both.extend(["/a/clip-1.cr2", "/a/clip-2.cr2"].map(input));
        let error = plan(&both, dir.path(), Existing::Replace).unwrap_err();
        assert!(format!("{error:#}").contains("clip.mov"), "{error:#}");
    }
    #[test]
    fn a_clip_becomes_a_movie_in_its_place_at_its_own_rate() {
        let dir = tempfile::tempdir().unwrap();
        let clip = dir.path().join("A001.MLV");
        crate::test_mlv::write_clip(&clip, 3);
        let inputs: Vec<_> = (0..3)
            .map(|i| DiscoveredInput {
                located: clip.clone(),
                source: vkraw_core::source::FrameSource::clip_frame(&clip, i),
                relative_output: "shoot/A001.exr".into(),
                root: None,
                namespace: None,
            })
            .collect();
        let out = dir.path().join("out");
        let plan = plan(&inputs, &out, Existing::Skip).unwrap();
        let movie = &plan.movies[0];
        assert_eq!(movie.output, out.join("shoot/A001.mov"));
        assert_eq!(
            (movie.frames, movie.rate),
            (3, Some(FrameRate::new(25, 1).unwrap()))
        );
    }
    #[test]
    fn a_movie_never_replaces_its_own_input() {
        let dir = tempfile::tempdir().unwrap();
        let shoot = dir.path().join("shoot");
        fs::create_dir(&shoot).unwrap();
        let clip = shoot.join("A001.mov");
        let spec = crate::test_prores_raw::spec();
        crate::test_prores_raw::write_clip(&clip, &spec, 2, (25, 1));
        let inputs: Vec<_> = (0..2)
            .map(|i| DiscoveredInput {
                located: clip.clone(),
                source: vkraw_core::source::FrameSource::clip_frame(&clip, i),
                relative_output: "shoot/A001.exr".into(),
                root: None,
                namespace: None,
            })
            .collect();
        // Rendering into the source tree names the movie like the clip.
        for existing in [Existing::Replace, Existing::Skip] {
            let error = plan(&inputs, dir.path(), existing).unwrap_err();
            assert!(format!("{error:#}").contains("its own movie"), "{error:#}");
        }
        assert!(clip.is_file());
        let plan = plan(&inputs, &dir.path().join("out"), Existing::Replace).unwrap();
        assert_eq!(plan.movies[0].output, dir.path().join("out/shoot/A001.mov"));
    }
}
