use anyhow::{Context, Result};
use std::cmp::Ordering;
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
mod discovery;
pub use discovery::{DiscoveredInput, discover};
mod output;
pub use output::jobs;
pub fn bytes(s: &str) -> Result<usize> {
    let i = s.find(|c: char| !c.is_ascii_digit()).unwrap_or(s.len());
    let value = s[..i]
        .parse::<usize>()
        .context("memory limit must start with an integer")?;
    let unit = s[i..].trim().to_ascii_lowercase();
    let m = match unit.as_str() {
        "" | "b" => 1,
        "k" | "kib" => 1024,
        "m" | "mib" => 1024usize.pow(2),
        "g" | "gib" => 1024usize.pow(3),
        "t" | "tib" => 1024usize.pow(4),
        "tb" => 1000usize.pow(4),
        "kb" => 1000,
        "mb" => 1000usize.pow(2),
        "gb" => 1000usize.pow(3),
        _ => anyhow::bail!("use B, K/M/G/T or KiB/MiB/GiB/TiB (1024), or KB/MB/GB/TB (1000)"),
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
        assert_eq!(bytes("2G").unwrap(), 2147483648);
        assert_eq!(bytes("1M").unwrap(), 1048576);
        assert_eq!(bytes("2GB").unwrap(), 2000000000);
        assert!(bytes("18446744073709551615T").is_err());
        assert!(bytes("2.5GiB").is_err());
    }
    #[test]
    fn duplicates_and_collisions() {
        let d = tempfile::tempdir().unwrap();
        let a = d.path().join("one.DNG");
        std::fs::write(&a, []).unwrap();
        assert_eq!(discover(&[a.clone(), a.clone()]).unwrap().len(), 1);
        let b = d.path().join("one.NEF");
        std::fs::write(&b, []).unwrap();
        assert!(jobs(&discover(&[a, b]).unwrap(), None, false).is_err());
    }
}

#[cfg(test)]
mod discovery_tests;

#[cfg(test)]
mod output_tests;

pub fn memory_policy(text: &str) -> anyhow::Result<vkdemosaic_core::memory::MemoryPolicy> {
    if text.eq_ignore_ascii_case("auto") {
        Ok(vkdemosaic_core::memory::MemoryPolicy::Auto)
    } else {
        let n = bytes(text)?;
        anyhow::ensure!(n > 0, "memory limit must be positive");
        Ok(vkdemosaic_core::memory::MemoryPolicy::Fixed(n))
    }
}
