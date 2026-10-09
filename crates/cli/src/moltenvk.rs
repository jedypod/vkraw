//! Keep MoltenVK's info-level device report out of normal output on macOS.

/// MoltenVK reads `MVK_CONFIG_LOG_LEVEL` once while it loads, and the project
/// forbids the `unsafe` that `std::env::set_var` needs. Replace this process
/// with itself carrying the variable instead. A user-provided value is kept.
#[cfg(target_os = "macos")]
pub fn quiet() {
    use std::os::unix::process::CommandExt;
    const LEVEL: &str = "MVK_CONFIG_LOG_LEVEL";
    if std::env::var_os(LEVEL).is_some() {
        return;
    }
    let mut args = std::env::args_os();
    let (Some(argv0), Ok(exe)) = (args.next(), std::env::current_exe()) else {
        return;
    };
    // `exec` returns only on failure; continue with verbose logging then.
    let _ = std::process::Command::new(exe)
        .arg0(argv0)
        .args(args)
        .env(LEVEL, "1")
        .exec();
}

#[cfg(not(target_os = "macos"))]
pub fn quiet() {}
