//! One ProRes movie per image sequence among the submitted frames. Planning only
//! reads the filesystem.
use crate::{discovery::DiscoveredInput, output::Action, sequence, settings::Existing};
use anyhow::{Context, Result, ensure};
use std::{
    collections::HashSet,
    fs,
    path::{Path, PathBuf},
};

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MoviePlan {
    pub output: PathBuf,
    /// Indices of the sequence's inputs, in frame order.
    pub members: Vec<usize>,
    /// Each member's movie frame: its number less the first member's.
    pub slots: Vec<usize>,
    /// Movie length, gaps included.
    pub frames: usize,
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

/// A movie's file name: the sequence prefix without trailing separators, or the
/// source folder's name when the frames are named by number alone.
fn movie_name(key: &sequence::Key) -> String {
    let prefix = key.prefix.to_string_lossy();
    let name = prefix.trim_end_matches(['_', '-', '.', ' ']);
    let name = if name.is_empty() {
        key.directory
            .file_name()
            .map_or("sequence".into(), |n| n.to_string_lossy())
    } else {
        name.into()
    };
    format!("{name}.mov")
}

/// Map each sequence of `inputs` to a movie beside where its first frame's EXR would
/// go below `directory`, rejecting two sequences that would share a movie.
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
        let relative = &inputs[first.id].relative_output;
        let output = directory
            .join(relative.parent().unwrap_or(Path::new("")))
            .join(movie_name(&sequence.key));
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
        assert_eq!(a.output, dir.path().join("shoot/A002_998.mov"));
        assert_eq!(a.members, [1, 0, 3, 2]);
        assert_eq!(a.slots, [0, 2, 3, 4]);
        assert_eq!(a.frames, 5);
        assert_eq!(a.action, Action::Write);
        // Frames named by number alone take their folder's name.
        assert_eq!(plan.movies[0].output, dir.path().join("shoot/raw.mov"));
    }
    #[test]
    fn existing_movies_are_kept_or_replaced_and_shared_names_rejected() {
        let dir = tempfile::tempdir().unwrap();
        let inputs: Vec<_> = ["/a/clip_1.dng", "/a/clip_2.dng"]
            .into_iter()
            .map(input)
            .collect();
        fs::create_dir(dir.path().join("shoot")).unwrap();
        fs::write(dir.path().join("shoot/clip.mov"), b"old").unwrap();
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
}
