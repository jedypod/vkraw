use crate::discovery::discover;
use std::{
    fs,
    path::{Path, PathBuf},
};
fn file(root: &Path, relative: &str) -> PathBuf {
    let path = root.join(relative);
    fs::create_dir_all(path.parent().unwrap()).unwrap();
    fs::write(&path, []).unwrap();
    path
}
#[test]
fn sequence_detection_groups_only_supplied_inputs() {
    let d = tempfile::tempdir().unwrap();
    let first = file(d.path(), "take_000001.DNG");
    file(d.path(), "take_000002.DNG");
    let single = discover(&[first]).unwrap();
    assert_eq!(
        single.len(),
        1,
        "a single numbered file never pulls in siblings"
    );
    let inputs = discover(&[d.path().to_owned()]).unwrap();
    let groups = crate::sequence::detect(
        inputs
            .iter()
            .enumerate()
            .map(|(i, f)| (i, f.located.as_path(), f.source.index)),
    );
    assert_eq!(groups.len(), 1);
    assert_eq!(
        groups[0]
            .members
            .iter()
            .map(|m| m.number)
            .collect::<Vec<_>>(),
        [1, 2]
    );
}
#[cfg(unix)]
#[test]
fn sequences_use_imported_symlink_names_instead_of_target_names() {
    use std::os::unix::fs::symlink;
    let d = tempfile::tempdir().unwrap();
    let a = file(d.path(), "source/a.dng");
    let b = file(d.path(), "source/b.dng");
    let imports = d.path().join("imports");
    fs::create_dir(&imports).unwrap();
    symlink(a, imports.join("clip_1.dng")).unwrap();
    symlink(b, imports.join("clip_2.dng")).unwrap();
    let inputs = discover(&[imports]).unwrap();
    let groups = crate::sequence::detect(
        inputs
            .iter()
            .enumerate()
            .map(|(i, f)| (i, f.located.as_path(), f.source.index)),
    );
    assert_eq!(groups.len(), 1);
    assert_eq!(groups[0].key.prefix, "clip_");
    assert!(
        inputs
            .iter()
            .all(|i| i.source.path.parent().unwrap().ends_with("source"))
    );
}
#[test]
fn directories_keep_root_names_and_case_insensitive_raw_extensions() {
    let d = tempfile::tempdir().unwrap();
    let root = d.path().join("2026");
    file(&root, "sept/DCIM001.CR3");
    file(&root, "oct/DCIM002.cR3");
    file(&root, ".hidden/frame.DnG");
    file(&root, "sept/preview.jpg");
    let inputs = discover(&[root]).unwrap();
    assert_eq!(inputs.len(), 3);
    let relative: Vec<_> = inputs.iter().map(|i| i.relative_output.clone()).collect();
    for name in [
        "2026/sept/DCIM001.exr",
        "2026/oct/DCIM002.exr",
        "2026/.hidden/frame.exr",
    ] {
        assert!(relative.contains(&PathBuf::from(name)));
    }
    let extensions = d.path().join("all-extensions");
    for ext in vkraw_core::raw::supported_extensions() {
        file(&extensions, &format!("sample.{}", ext.to_ascii_lowercase()));
    }
    assert_eq!(
        discover(&[extensions]).unwrap().len(),
        vkraw_core::raw::supported_extensions().len()
    );
}
#[test]
fn globs_keep_static_roots_and_deduplicate_overlaps() {
    let d = tempfile::tempdir().unwrap();
    let root = d.path().join("2026");
    let a = file(&root, "sept/frame1.DNG");
    file(&root, "sept/frame2.DNG");
    file(&root, "sept/frame10.DNG");
    let bracket = file(&root, "literal[1].DNG");
    assert_eq!(
        discover(std::slice::from_ref(&bracket)).unwrap()[0].relative_output,
        Path::new("literal[1].exr")
    );
    let pattern = root.join("**/frame[12].DNG");
    let found = discover(&[a.clone(), pattern]).unwrap();
    assert_eq!(found.len(), 2);
    assert_eq!(discover(&[root.join("sept/frame?.DNG")]).unwrap().len(), 2);
    // Windows canonical paths include a verbatim prefix containing '?', which
    // is a path prefix, not a wildcard component.
    assert_eq!(
        discover(&[root.canonicalize().unwrap().join("**/frame[12].DNG")])
            .unwrap()
            .len(),
        2
    );
    assert_eq!(found[0].relative_output, Path::new("2026/sept/frame1.exr"));
    let selected = discover(&[root.clone(), root.join("sept"), a]).unwrap();
    let frame = selected
        .iter()
        .find(|i| i.source.path.ends_with("frame1.DNG"))
        .unwrap();
    assert_eq!(frame.relative_output, Path::new("sept/frame1.exr"));
    let reversed = discover(&[root.join("sept"), root]).unwrap();
    assert_eq!(
        selected
            .iter()
            .map(|i| &i.relative_output)
            .collect::<Vec<_>>(),
        reversed
            .iter()
            .map(|i| &i.relative_output)
            .collect::<Vec<_>>()
    );
    let names: Vec<_> = selected
        .iter()
        .filter_map(|i| i.source.path.file_name().unwrap().to_str())
        .filter(|name| name.starts_with("frame"))
        .collect();
    assert_eq!(&names[..3], &["frame1.DNG", "frame2.DNG", "frame10.DNG"]);
}
#[test]
fn missing_empty_invalid_and_unsupported_matches_fail_discovery() {
    let d = tempfile::tempdir().unwrap();
    file(d.path(), "preview.jpg");
    for spec in ["missing.DNG", "*.DNG", "[broken", "*.jpg"] {
        assert!(discover(&[d.path().join(spec)]).is_err(), "{spec}");
    }
    assert!(discover(&[d.path().to_owned()]).is_err());
}
#[cfg(unix)]
#[test]
fn recursive_scans_and_globs_do_not_follow_directory_symlink_cycles() {
    let d = tempfile::tempdir().unwrap();
    let root = d.path().join("raw");
    file(&root, "inside/frame.DNG");
    std::os::unix::fs::symlink(&root, root.join("inside/cycle")).unwrap();
    for spec in [root.clone(), root.join("**/*.DNG")] {
        let inputs = discover(&[spec]).unwrap();
        assert_eq!(inputs.len(), 1);
        assert_eq!(inputs[0].relative_output, Path::new("raw/inside/frame.exr"));
    }
}

#[cfg(unix)]
#[test]
fn unreadable_directory_errors_are_not_silently_skipped() {
    use std::os::unix::fs::PermissionsExt;
    let d = tempfile::tempdir().unwrap();
    file(d.path(), "blocked/frame.DNG");
    let blocked = d.path().join("blocked");
    fs::set_permissions(&blocked, fs::Permissions::from_mode(0o0)).unwrap();
    // Privileged test runners can still read mode-000 directories.
    if fs::read_dir(&blocked).is_err() {
        assert!(discover(&[d.path().to_owned()]).is_err());
        assert!(discover(&[d.path().join("**/*.DNG")]).is_err());
    }
    fs::set_permissions(&blocked, fs::Permissions::from_mode(0o700)).unwrap();
}
use crate::test_mlv as mlv;
#[test]
fn a_clip_expands_to_numbered_frames_and_its_chunks_are_not_inputs() {
    let d = tempfile::tempdir().unwrap();
    let shoot = d.path().join("shoot");
    fs::create_dir(&shoot).unwrap();
    mlv::write_clip(&shoot.join("A001.MLV"), 3);
    file(&shoot, "still.DNG");
    // A chunk without its clip is not an input.
    let chunks = d.path().join("chunks");
    let chunk = file(&chunks, "B002.M00");
    let mut inputs = discover(std::slice::from_ref(&shoot)).unwrap();
    crate::sequence_name::apply_detected(&mut inputs, &Default::default(), true).unwrap();
    let outputs: Vec<_> = inputs.iter().map(|i| i.relative_output.clone()).collect();
    assert_eq!(
        outputs,
        [
            "shoot/A001/A001.01001.exr",
            "shoot/A001/A001.01002.exr",
            "shoot/A001/A001.01003.exr",
            "shoot/still.exr"
        ]
        .map(PathBuf::from)
    );
    assert_eq!(
        inputs.iter().map(|i| i.source.index).collect::<Vec<_>>(),
        [Some(0), Some(1), Some(2), None]
    );
    let groups = crate::sequence::detect(
        inputs
            .iter()
            .enumerate()
            .map(|(i, f)| (i, f.located.as_path(), f.source.index)),
    );
    assert_eq!(groups.len(), 1);
    assert_eq!(groups[0].label(), "A001.mlv [0-2]");
    // A clip named twice is still one clip.
    let twice = discover(&[shoot.join("A001.MLV"), shoot.join("A001.MLV")]).unwrap();
    assert_eq!(twice.len(), 3);
    let error = discover(&[chunk]).unwrap_err();
    assert!(format!("{error:#}").contains("part of a clip"), "{error:#}");
    let error = discover(&[chunks]).unwrap_err();
    assert!(format!("{error:#}").contains("no supported"), "{error:#}");
}

#[test]
fn prores_raw_clips_are_inputs_and_other_movies_are_not() {
    use crate::test_prores_raw::{spec, write_clip, write_movie};
    let d = tempfile::tempdir().unwrap();
    let shoot = d.path().join("shoot");
    fs::create_dir(&shoot).unwrap();
    write_clip(&shoot.join("A001.mov"), &spec(), 2, (25, 1));
    // A ProRes 422 render beside the clip is not an input.
    let render = shoot.join("A001_render.mov");
    write_movie(&render, b"apch", &spec(), 1, (25, 1));
    file(&shoot, "still.DNG");
    let inputs = discover(std::slice::from_ref(&shoot)).unwrap();
    assert_eq!(
        inputs
            .iter()
            .map(|i| (
                i.located.file_name().unwrap().to_str().unwrap(),
                i.source.index
            ))
            .collect::<Vec<_>>(),
        [
            ("A001.mov", Some(0)),
            ("A001.mov", Some(1)),
            ("still.DNG", None)
        ]
    );
    let groups = crate::sequence::detect(
        inputs
            .iter()
            .enumerate()
            .map(|(i, f)| (i, f.located.as_path(), f.source.index)),
    );
    assert_eq!(groups[0].label(), "A001.mov [0-1]");
    // Named explicitly, the render says what it is.
    let error = discover(&[render]).unwrap_err();
    assert!(format!("{error:#}").contains("apch"), "{error:#}");
    assert!(
        format!("{error:#}").contains("not a ProRes RAW"),
        "{error:#}"
    );
}
