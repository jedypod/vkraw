use crate::{
    discovery::discover,
    output::jobs,
    settings::Existing::{Replace, Skip},
};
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
fn directory_trees_include_each_source_folder_and_create_parents() {
    let d = tempfile::tempdir().unwrap();
    let root = d.path().join("2026");
    file(&root, "sept/DCIM001.CR3");
    file(&root, "oct/DCIM002.CR3");
    let out = d.path().join("renders/new");
    let (mapped, skipped) = jobs(&discover(&[root]).unwrap(), Some(&out), Skip).unwrap();
    assert_eq!(skipped, 0);
    let outputs: Vec<_> = mapped.iter().map(|j| j.output.clone()).collect();
    for relative in ["2026/sept/DCIM001.exr", "2026/oct/DCIM002.exr"] {
        assert!(outputs.contains(&out.join(relative)));
        assert!(out.join(relative).parent().unwrap().is_dir());
    }
    let second = d.path().join("2025");
    file(&second, "sept/DCIM003.DNG");
    let (mapped, _) = jobs(&discover(&[second]).unwrap(), Some(&out), Skip).unwrap();
    assert_eq!(mapped[0].output, out.join("2025/sept/DCIM003.exr"));
}
#[test]
fn single_output_infers_file_directory_extension_and_trailing_separator() {
    let d = tempfile::tempdir().unwrap();
    let input = file(d.path(), "frame.DNG");
    let inputs = discover(&[input]).unwrap();
    for name in ["new/render.exr", "new/render.custom"] {
        let out = d.path().join(name);
        assert_eq!(jobs(&inputs, Some(&out), Skip).unwrap().0[0].output, out);
    }
    let directory = d.path().join("renders");
    assert_eq!(
        jobs(&inputs, Some(&directory), Skip).unwrap().0[0].output,
        directory.join("frame.exr")
    );
    let dotted = d.path().join("existing.folder");
    fs::create_dir(&dotted).unwrap();
    assert_eq!(
        jobs(&inputs, Some(&dotted), Skip).unwrap().0[0].output,
        dotted.join("frame.exr")
    );
    let trailing = PathBuf::from(format!(
        "{}{sep}",
        d.path().join("new.folder").display(),
        sep = std::path::MAIN_SEPARATOR
    ));
    assert_eq!(
        jobs(&inputs, Some(&trailing), Skip).unwrap().0[0].output,
        trailing.join("frame.exr")
    );
    let existing = file(d.path(), "extensionless");
    assert_eq!(
        jobs(&inputs, Some(&existing), Replace).unwrap().0[0].output,
        existing
    );
    let (default, _) = jobs(&inputs, None, Skip).unwrap();
    assert_eq!(
        default[0].output,
        std::env::current_dir().unwrap().join("frame.exr")
    );
}
#[test]
fn multiple_inputs_treat_dotted_output_as_directory() {
    let d = tempfile::tempdir().unwrap();
    let inputs = discover(&[file(d.path(), "one.DNG"), file(d.path(), "two.DNG")]).unwrap();
    let out = d.path().join("renders.exr");
    let (mapped, _) = jobs(&inputs, Some(&out), Skip).unwrap();
    assert_eq!(mapped[0].output, out.join("one.exr"));
    assert!(out.is_dir());
    let existing = file(d.path(), "existing.exr");
    assert!(jobs(&inputs, Some(&existing), Replace).is_err());
}
#[test]
fn collisions_fail_before_creating_destination_directories() {
    let d = tempfile::tempdir().unwrap();
    let out = d.path().join("renders");
    let files = discover(&[file(d.path(), "a/same.DNG"), file(d.path(), "b/same.NEF")]).unwrap();
    assert!(jobs(&files, Some(&out), Skip).is_err());
    assert!(!out.exists());
    let roots = [d.path().join("a/2026"), d.path().join("b/2026")];
    file(&roots[0], "one.DNG");
    file(&roots[1], "different/two.DNG");
    assert!(jobs(&discover(&roots).unwrap(), Some(&out), Skip).is_err());
    assert!(!out.exists());
    let file_input = file(d.path(), "stem.DNG");
    let folder = d.path().join("stem.exr");
    file(&folder, "one.DNG");
    assert!(jobs(&discover(&[file_input, folder]).unwrap(), Some(&out), Skip).is_err());
    assert!(!out.exists());
}
#[test]
fn overwrite_skip_and_input_protection_remain_in_force() {
    let d = tempfile::tempdir().unwrap();
    let source = file(d.path(), "frame.DNG");
    let inputs = discover(std::slice::from_ref(&source)).unwrap();
    let out = file(d.path(), "frame.exr");
    assert_eq!(jobs(&inputs, Some(&out), Skip).unwrap().1, 1);
    assert_eq!(jobs(&inputs, Some(&out), Skip).unwrap().1, 1);
    assert_eq!(jobs(&inputs, Some(&out), Replace).unwrap().0.len(), 1);
    assert!(jobs(&inputs, Some(&source), Replace).is_err());
    let bad_parent = file(d.path(), "not-a-directory");
    assert!(jobs(&inputs, Some(&bad_parent.join("out.exr")), Skip).is_err());
    fs::create_dir(d.path().join("child")).unwrap();
    assert!(jobs(&inputs, Some(&d.path().join("child/../frame.DNG")), Replace).is_err());
}
#[test]
fn overwrite_coalesces_colliding_individual_files_deterministically() {
    let d = tempfile::tempdir().unwrap();
    let a = file(d.path(), "a/same.DNG");
    let b = file(d.path(), "b/same.NEF");
    let inputs = discover(&[b.clone(), a]).unwrap();
    let out = d.path().join("renders");
    let (mapped, skipped) = jobs(&inputs, Some(&out), Replace).unwrap();
    assert_eq!(skipped, 0);
    assert_eq!(mapped.len(), 1);
    assert_eq!(mapped[0].input, b.canonicalize().unwrap().into());
    assert_eq!(mapped[0].output, out.join("same.exr"));
    fs::write(&mapped[0].output, "existing").unwrap();
    assert_eq!(jobs(&inputs, Some(&out), Skip).unwrap().1, 2);
    assert_eq!(jobs(&inputs, Some(&out), Replace).unwrap().0.len(), 1);
}
#[cfg(unix)]
#[test]
fn destination_aliases_cannot_replace_inputs_or_hide_collisions() {
    let d = tempfile::tempdir().unwrap();
    let raw = d.path().join("raw");
    let source = file(&raw, "frame.DNG");
    std::os::unix::fs::symlink(&raw, d.path().join("alias")).unwrap();
    let inputs = discover(&[source]).unwrap();
    assert!(jobs(&inputs, Some(&d.path().join("alias/frame.DNG")), Replace).is_err());
    let out = d.path().join("alias/../frame.exr");
    assert_eq!(jobs(&inputs, Some(&out), Skip).unwrap().0[0].output, out);
}
