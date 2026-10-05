use anyhow::{Context, Result, ensure};
use std::{
    cmp::Ordering,
    collections::HashSet,
    path::{Path, PathBuf},
};
use vkdemosaic_core::scheduling::Job;
pub fn natural(a: &str, b: &str) -> Ordering {
    let (a, b) = (a.as_bytes(), b.as_bytes());
    let (mut i, mut j) = (0, 0);
    while i < a.len() && j < b.len() {
        if a[i].is_ascii_digit() && b[j].is_ascii_digit() {
            let (si, sj) = (i, j);
            while i < a.len() && a[i].is_ascii_digit() {
                i += 1;
            }
            while j < b.len() && b[j].is_ascii_digit() {
                j += 1;
            }
            let (mut p, mut q) = (si, sj);
            while p < i && a[p] == b'0' {
                p += 1;
            }
            while q < j && b[q] == b'0' {
                q += 1;
            }
            let o = (i - p)
                .cmp(&(j - q))
                .then_with(|| a[p..i].cmp(&b[q..j]))
                .then_with(|| (i - si).cmp(&(j - sj)));
            if o != Ordering::Equal {
                return o;
            }
        } else {
            let o = a[i].to_ascii_lowercase().cmp(&b[j].to_ascii_lowercase());
            if o != Ordering::Equal {
                return o;
            }
            i += 1;
            j += 1;
        }
    }
    a.len().cmp(&b.len()).then_with(|| a.cmp(b))
}
pub fn discover(paths: &[PathBuf], patterns: &[String], lists: &[PathBuf]) -> Result<Vec<PathBuf>> {
    let mut paths = paths.to_vec();
    for pattern in patterns {
        let matched: Vec<_> = glob::glob(pattern)?.collect::<std::result::Result<_, _>>()?;
        ensure!(!matched.is_empty(), "glob matched no files: {pattern}");
        paths.extend(matched);
    }
    for list in lists {
        let text = std::fs::read_to_string(list)?;
        let parent = list.parent().unwrap_or(Path::new("."));
        for line in text.lines().filter(|l| !l.trim().is_empty()) {
            let p = PathBuf::from(line);
            paths.push(if p.is_absolute() { p } else { parent.join(p) });
        }
    }
    let cwd = std::env::current_dir()?;
    let mut unique = HashSet::new();
    let mut paths: Vec<_> = paths
        .into_iter()
        .map(|p| {
            p.canonicalize()
                .unwrap_or_else(|_| if p.is_absolute() { p } else { cwd.join(p) })
        })
        .filter(|p| unique.insert(p.clone()))
        .collect();
    paths.sort_by(|a, b| natural(&a.to_string_lossy(), &b.to_string_lossy()));
    ensure!(
        !paths.is_empty(),
        "no inputs; supply paths, --glob or --files-from"
    );
    Ok(paths)
}
pub fn jobs(
    inputs: &[PathBuf],
    output: Option<&Path>,
    directory: Option<&Path>,
    overwrite: bool,
    skip: bool,
) -> Result<(Vec<Job>, usize)> {
    ensure!(
        output.is_none() || inputs.len() == 1,
        "--output requires exactly one input"
    );
    let mut names = HashSet::new();
    let mut jobs = Vec::new();
    let mut skipped = 0;
    for input in inputs {
        let output = if let Some(p) = output {
            p.to_owned()
        } else {
            let mut name = input
                .file_stem()
                .context("no filename stem")?
                .to_os_string();
            name.push(".exr");
            directory.unwrap_or(Path::new(".")).join(name)
        };
        ensure!(
            names.insert(output.to_string_lossy().to_lowercase()),
            "output collision: {}",
            output.display()
        );
        let absolute = output
            .canonicalize()
            .unwrap_or(std::env::current_dir()?.join(&output));
        ensure!(!inputs.contains(&absolute), "output would replace an input");
        if output.exists() {
            if skip {
                skipped += 1;
                continue;
            }
            ensure!(
                overwrite,
                "output already exists: {} (use --overwrite or --skip-existing)",
                output.display()
            );
        }
        jobs.push(Job {
            input: input.clone(),
            output,
        });
    }
    for job in &jobs {
        if let Some(p) = job.output.parent().filter(|p| !p.as_os_str().is_empty()) {
            std::fs::create_dir_all(p)?;
        }
    }
    Ok((jobs, skipped))
}
pub fn bytes(s: &str) -> Result<usize> {
    let i = s.find(|c: char| !c.is_ascii_digit()).unwrap_or(s.len());
    let value = s[..i]
        .parse::<usize>()
        .context("memory limit must start with an integer")?;
    let unit = s[i..].trim().to_ascii_lowercase();
    let m = match unit.as_str() {
        "" | "b" => 1,
        "kib" => 1024,
        "mib" => 1024usize.pow(2),
        "gib" => 1024usize.pow(3),
        "kb" => 1000,
        "mb" => 1000usize.pow(2),
        "gb" => 1000usize.pow(3),
        _ => anyhow::bail!("use B, KiB, MiB, GiB, KB, MB or GB"),
    };
    value.checked_mul(m).context("memory limit overflows")
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn sorting_and_units() {
        let mut a = ["f10", "f2", "f01", "f1", "f001"];
        a.sort_by(|a, b| natural(a, b));
        assert_eq!(a, ["f1", "f01", "f001", "f2", "f10"]);
        assert_eq!(bytes("2GiB").unwrap(), 2147483648);
        assert!(bytes("2.5GiB").is_err());
    }
    #[test]
    fn duplicates_and_collisions() {
        let d = tempfile::tempdir().unwrap();
        let a = d.path().join("one.DNG");
        std::fs::write(&a, []).unwrap();
        assert_eq!(
            discover(&[a.clone(), a.clone()], &[], &[]).unwrap().len(),
            1
        );
        assert!(jobs(&[a, d.path().join("one.NEF")], None, None, false, false).is_err());
    }
}
