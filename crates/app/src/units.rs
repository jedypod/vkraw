//! Memory sizes as the command line writes them: K/M/G/T and KiB.. are
//! powers of 1024; KB/MB/GB/TB are powers of 1000.
use anyhow::{Context, Result};
use vkraw_core::memory::MemoryPolicy;
pub fn bytes(s: &str) -> Result<usize> {
    let s = s.trim();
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
/// `auto` or a positive size.
pub fn memory_policy(text: &str) -> Result<MemoryPolicy> {
    if text.trim().eq_ignore_ascii_case("auto") {
        Ok(MemoryPolicy::Auto)
    } else {
        let n = bytes(text)?;
        anyhow::ensure!(n > 0, "memory limit must be positive");
        Ok(MemoryPolicy::Fixed(n))
    }
}
/// Normalized display of an entered size, e.g. `2 GB = 1.86 GiB`.
pub fn describe(bytes: usize) -> String {
    let b = bytes as f64;
    if b >= 1024f64.powi(3) {
        format!("{:.2} GiB", b / 1024f64.powi(3))
    } else {
        format!("{:.1} MiB", b / 1024f64.powi(2))
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn binary_and_decimal_units() {
        assert_eq!(bytes("2GiB").unwrap(), 2147483648);
        assert_eq!(bytes("2G").unwrap(), 2147483648);
        assert_eq!(bytes("1M").unwrap(), 1048576);
        assert_eq!(bytes("2GB").unwrap(), 2000000000);
        assert!(bytes("18446744073709551615T").is_err());
        assert!(bytes("2.5GiB").is_err());
        assert!(memory_policy("0").is_err());
        assert_eq!(memory_policy("AUTO").unwrap(), MemoryPolicy::Auto);
        assert_eq!(describe(2_000_000_000), "1.86 GiB");
        assert_eq!(describe(512 * 1024 * 1024), "512.0 MiB");
    }
}
