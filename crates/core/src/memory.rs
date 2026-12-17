//! Automatic admission leaves headroom; numeric policies are immutable hard caps.
use std::sync::{Mutex, OnceLock};
use sysinfo::System;

pub const FALLBACK_BYTES: usize = 4 * 1024 * 1024 * 1024;
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum MemoryPolicy {
    #[default]
    Auto,
    Fixed(usize),
}
impl MemoryPolicy {
    pub fn host_limit(self) -> usize {
        match self {
            Self::Fixed(bytes) => bytes,
            Self::Auto => host_available().map_or(FALLBACK_BYTES, |bytes| headroom(bytes, 20)),
        }
    }
}
/// Human-readable size in the units `--memory-limit` accepts (powers of 1024),
/// e.g. `250M` or `1.56G`: at most two decimals, trailing zeros dropped.
pub fn format_bytes(bytes: usize) -> String {
    const UNITS: [&str; 5] = ["B", "K", "M", "G", "T"];
    let mut value = bytes as f64;
    let mut unit = 0;
    while value >= 1023.995 && unit + 1 < UNITS.len() {
        value /= 1024.;
        unit += 1;
    }
    let text = format!("{value:.2}");
    let text = if text.contains('.') {
        text.trim_end_matches('0').trim_end_matches('.')
    } else {
        &text
    };
    format!("{text}{}", UNITS[unit])
}
pub fn headroom(bytes: usize, percent: usize) -> usize {
    bytes.saturating_sub(bytes / 100 * percent + bytes % 100 * percent / 100)
}
/// Available and total host RAM in bytes, with `available` bounded by
/// container limits when present.
pub fn host_memory() -> Option<(usize, usize)> {
    static SYSTEM: OnceLock<Mutex<System>> = OnceLock::new();
    let mut system = SYSTEM
        .get_or_init(|| Mutex::new(System::new()))
        .lock()
        .ok()?;
    system.refresh_memory();
    let cgroup = system.cgroup_limits().map(|c| c.free_memory);
    // sysinfo handles the mount root; also inspect the current process's nested
    // group and its ancestors, including delegated and namespaced mounts.
    #[cfg(target_os = "linux")]
    let cgroup = match (cgroup, linux_cgroup_available()) {
        (Some(a), Some(b)) => Some(a.min(b)),
        (a, b) => a.or(b),
    };
    let available = available_with_cgroup(available_memory(&system), cgroup)?;
    let total = usize::try_from(system.total_memory())
        .ok()
        .filter(|&n| n > 0)?;
    Some((available, total))
}
pub fn host_available() -> Option<usize> {
    host_memory().map(|(available, _)| available)
}
/// sysinfo's macOS `available_memory` subtracts compressor-occupied pages from
/// free + inactive + purgeable, though those pages were never in that sum; on a
/// long-running Mac it reports a fraction of what the kernel considers free.
/// `used_memory` is active + wired + compressor + speculative, so the remainder
/// is the free and inactive (reclaimable) pages.
#[cfg(target_os = "macos")]
fn available_memory(system: &System) -> u64 {
    system.total_memory().saturating_sub(system.used_memory())
}
#[cfg(not(target_os = "macos"))]
fn available_memory(system: &System) -> u64 {
    system.available_memory()
}
fn available_with_cgroup(available: u64, cgroup_free: Option<u64>) -> Option<usize> {
    if available == 0 {
        return None;
    }
    usize::try_from(cgroup_free.map_or(available, |c| c.min(available))).ok()
}
#[cfg(target_os = "linux")]
fn linux_cgroup_available() -> Option<u64> {
    cgroup_available(
        &std::fs::read_to_string("/proc/self/cgroup").ok()?,
        &std::fs::read_to_string("/proc/self/mountinfo").ok()?,
        |p| std::fs::read_to_string(p).ok(),
    )
}
#[cfg(any(target_os = "linux", test))]
fn cgroup_available(
    groups: &str,
    mounts: &str,
    read: impl Fn(&std::path::Path) -> Option<String>,
) -> Option<u64> {
    use std::path::{Path, PathBuf};
    let mut free: Option<u64> = None;
    for group in groups.lines() {
        let parts: Vec<_> = group.splitn(3, ':').collect();
        if parts.len() != 3 {
            continue;
        }
        let v2 = parts[1].is_empty();
        if !v2 && !parts[1].split(',').any(|s| s == "memory") {
            continue;
        }
        for mount in mounts.lines() {
            let Some((left, right)) = mount.split_once(" - ") else {
                continue;
            };
            let fields: Vec<_> = left.split_whitespace().collect();
            let kind: Vec<_> = right.split_whitespace().collect();
            if fields.len() < 5
                || kind.len() < 3
                || (v2 && kind[0] != "cgroup2")
                || (!v2 && (kind[0] != "cgroup" || !kind[2].split(',').any(|s| s == "memory")))
            {
                continue;
            }
            let unescape = |s: &str| {
                s.replace("\\040", " ")
                    .replace("\\011", "\t")
                    .replace("\\012", "\n")
                    .replace("\\134", "\\")
            };
            let root = PathBuf::from(unescape(fields[3]));
            let point = PathBuf::from(unescape(fields[4]));
            let group_path = Path::new(parts[2]);
            // A cgroup namespace reports paths relative to its own root.
            let Ok(relative) = group_path
                .strip_prefix(&root)
                .or_else(|_| group_path.strip_prefix("/"))
            else {
                continue;
            };
            let mut path: PathBuf = point.join(relative);
            let (limit, usage) = if v2 {
                ("memory.max", "memory.current")
            } else {
                ("memory.limit_in_bytes", "memory.usage_in_bytes")
            };
            loop {
                if let (Some(limit), Some(used)) = (
                    read(&path.join(limit)).and_then(|s| s.trim().parse::<u64>().ok()),
                    read(&path.join(usage)).and_then(|s| s.trim().parse::<u64>().ok()),
                ) {
                    let n = limit.saturating_sub(used);
                    free = Some(free.map_or(n, |old| old.min(n)));
                }
                if path == point || !path.pop() || !path.starts_with(&point) {
                    break;
                }
            }
        }
    }
    free
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn bytes_format_in_memory_limit_units() {
        let mib = 1024 * 1024;
        assert_eq!(format_bytes(0), "0B");
        assert_eq!(format_bytes(512), "512B");
        assert_eq!(format_bytes(1536), "1.5K");
        assert_eq!(format_bytes(250 * mib), "250M");
        assert_eq!(format_bytes(1024 * mib), "1G");
        assert_eq!(format_bytes(1597 * mib), "1.56G");
        assert_eq!(format_bytes(1024 * mib - 1), "1G");
        assert_eq!(format_bytes(35_299_203_482), "32.87G");
    }
    #[test]
    fn nested_cgroup_limits_include_parents_and_v1() {
        let groups = "0::/parent/child";
        let mounts = "29 23 0:26 / /sys/fs/cgroup rw - cgroup2 cgroup rw";
        let values = [
            ("/sys/fs/cgroup/memory.max", "max"),
            ("/sys/fs/cgroup/parent/memory.max", "100"),
            ("/sys/fs/cgroup/parent/memory.current", "90"),
            ("/sys/fs/cgroup/parent/child/memory.max", "80"),
            ("/sys/fs/cgroup/parent/child/memory.current", "20"),
        ];
        let read = |p: &std::path::Path| {
            values
                .iter()
                .find(|(k, _)| p == std::path::Path::new(k))
                .map(|(_, v)| v.to_string())
        };
        assert_eq!(cgroup_available(groups, mounts, read), Some(10));
        assert_eq!(cgroup_available("0::/missing", mounts, read), None);
        assert_eq!(
            cgroup_available(
                "0::/",
                "29 23 0:26 /parent /sys/fs/cgroup\\040delegated rw - cgroup2 cgroup rw",
                |p| if p == std::path::Path::new("/sys/fs/cgroup delegated/memory.max") {
                    Some("100".into())
                } else if p == std::path::Path::new("/sys/fs/cgroup delegated/memory.current") {
                    Some("40".into())
                } else {
                    None
                }
            ),
            Some(60)
        );
        let mounts = "29 23 0:26 /parent /sys/fs/cgroup rw - cgroup2 cgroup rw";
        assert_eq!(
            cgroup_available(groups, mounts, |p| if p.ends_with("memory.max") {
                Some("10".into())
            } else {
                Some("20".into())
            }),
            Some(0)
        );
        assert_eq!(
            cgroup_available(
                "5:cpu,memory:/child",
                "29 23 0:26 / /sys/fs/cgroup/memory rw - cgroup cgroup rw,memory",
                |p| if p.ends_with("memory.limit_in_bytes") {
                    Some("100".into())
                } else {
                    Some("50".into())
                }
            ),
            Some(50)
        );
    }
    #[test]
    fn caps_cgroups_and_headroom() {
        assert_eq!(MemoryPolicy::Fixed(123).host_limit(), 123);
        assert_eq!(available_with_cgroup(1000, Some(100)), Some(100));
        assert_eq!(available_with_cgroup(100, Some(1000)), Some(100));
        assert_eq!(available_with_cgroup(100, Some(0)), Some(0));
        assert_eq!(available_with_cgroup(0, None), None);
        assert_eq!(headroom(101, 20), 81);
        assert_eq!(headroom(usize::MAX, 20), usize::MAX - usize::MAX / 5);
    }
    #[test]
    fn host_memory_reports_available_within_total() {
        if let Some((available, total)) = host_memory() {
            assert!(total > 0);
            assert!(available <= total);
        }
    }
}
