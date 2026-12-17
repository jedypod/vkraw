//! MoltenVK's settings, when GPU processing on macOS is asked to use Vulkan
//! instead of Metal.

/// MoltenVK reads its `MVK_CONFIG_*` variables once while it loads, and the
/// project forbids the `unsafe` that `std::env::set_var` needs. Replace this
/// process with itself carrying them instead: quiet logs, and fast math off,
/// which would cancel the compensated sums of RI, MLRI and axial CA. Values
/// the user provides are kept. Call first thing in `main`.
#[cfg(all(target_os = "macos", feature = "vulkan"))]
pub fn configure() {
    use std::os::unix::process::CommandExt;
    const SETTINGS: [(&str, &str); 2] = [
        ("MVK_CONFIG_LOG_LEVEL", "1"),
        ("MVK_CONFIG_FAST_MATH_ENABLED", "0"),
    ];
    let missing: Vec<_> = SETTINGS
        .into_iter()
        .filter(|(name, _)| std::env::var_os(name).is_none())
        .collect();
    if missing.is_empty() || !matches!(vkraw_vulkan::api_name(), "Vulkan") {
        return;
    }
    let mut args = std::env::args_os();
    let (Some(argv0), Ok(exe)) = (args.next(), std::env::current_exe()) else {
        return;
    };
    // `exec` returns only on failure; continue with MoltenVK's defaults then.
    let _ = std::process::Command::new(exe)
        .arg0(argv0)
        .args(args)
        .envs(missing)
        .exec();
}

#[cfg(not(all(target_os = "macos", feature = "vulkan")))]
pub fn configure() {}
