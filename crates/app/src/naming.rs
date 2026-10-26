//! Natural ordering for file and folder names.
use std::cmp::Ordering;
/// Case-insensitive order with digit runs compared numerically, so `f2`
/// sorts before `f10`; ties fall back to the exact bytes.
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
/// A precomputed [`natural`] sort key.
#[derive(PartialEq, Eq)]
pub struct NaturalKey(pub String);
impl Ord for NaturalKey {
    fn cmp(&self, other: &Self) -> Ordering {
        natural(&self.0, &other.0)
    }
}
impl PartialOrd for NaturalKey {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
/// [`natural`] over platform paths, compared through their lossy display.
pub fn natural_path(a: &std::path::Path, b: &std::path::Path) -> Ordering {
    natural(&a.to_string_lossy(), &b.to_string_lossy())
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn digit_runs_sort_numerically() {
        let mut a = ["f10", "f2", "f01", "f1", "f001"];
        a.sort_by(|a, b| natural(a, b));
        assert_eq!(a, ["f1", "f01", "f001", "f2", "f10"]);
    }
}
