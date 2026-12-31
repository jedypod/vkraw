//! Console-subsystem launcher stub (`vkraw.com`) for Windows.
//!
//! Because Windows `PATHEXT` resolves `.COM` before `.EXE`, typing `vkraw` in
//! `cmd.exe` or PowerShell runs `vkraw.com`, while double-clicking `vkraw.exe`
//! in Explorer launches the GUI-subsystem executable directly with no console
//! window.
//!
//! For interactive GUI launches (`vkraw` with no arguments, or `vkraw gui`
//! without `--help`/`-h`), this stub spawns `vkraw.exe` and returns
//! immediately so the shell prompt is not blocked. For CLI invocations it
//! spawns `vkraw.exe` with inherited stdio, waits for it to finish, and
//! forwards its exit code.

use std::{
    ffi::OsString,
    process::{Command, ExitCode, Stdio},
};

fn is_interactive_gui(args: &[OsString]) -> bool {
    if args.is_empty() {
        return true;
    }
    args[0] == "gui" && !args[1..].iter().any(|arg| arg == "--help" || arg == "-h")
}

/// Ignore Ctrl-C in the stub while waiting on `vkraw.exe` so the child can
/// handle cancellation and clean up before the shell prompt returns.
#[cfg(windows)]
#[allow(unsafe_code)]
fn ignore_ctrl_c() {
    unsafe extern "system" {
        fn SetConsoleCtrlHandler(
            handler: Option<unsafe extern "system" fn(u32) -> i32>,
            add: i32,
        ) -> i32;
    }
    // SAFETY: Passing NULL with TRUE is the documented Win32 way to ignore
    // CTRL_C_EVENT in the calling process.
    unsafe {
        let _ = SetConsoleCtrlHandler(None, 1);
    }
}

#[cfg(not(windows))]
fn ignore_ctrl_c() {}

fn main() -> ExitCode {
    let args: Vec<OsString> = std::env::args_os().skip(1).collect();
    let Ok(self_path) = std::env::current_exe() else {
        eprintln!("vkraw: failed to locate current executable");
        return ExitCode::FAILURE;
    };
    let target = self_path.with_file_name(if cfg!(windows) { "vkraw.exe" } else { "vkraw" });
    if is_interactive_gui(&args) {
        return match Command::new(&target).args(&args).spawn() {
            Ok(_) => ExitCode::SUCCESS,
            Err(err) => {
                eprintln!("vkraw: failed to launch {}: {err}", target.display());
                ExitCode::FAILURE
            }
        };
    }
    ignore_ctrl_c();
    let status = match Command::new(&target)
        .args(&args)
        .stdin(Stdio::inherit())
        .stdout(Stdio::inherit())
        .stderr(Stdio::inherit())
        .status()
    {
        Ok(status) => status,
        Err(err) => {
            eprintln!("vkraw: failed to launch {}: {err}", target.display());
            return ExitCode::FAILURE;
        }
    };
    match status.code() {
        Some(code) => ExitCode::from(u8::try_from(code).unwrap_or(1)),
        None => ExitCode::FAILURE,
    }
}

#[cfg(test)]
mod tests {
    use super::is_interactive_gui;
    use std::ffi::OsString;

    fn args(items: &[&str]) -> Vec<OsString> {
        items.iter().map(OsString::from).collect()
    }

    #[test]
    fn no_args_is_interactive_gui() {
        assert!(is_interactive_gui(&args(&[])));
    }

    #[test]
    fn gui_subcommand_is_interactive_unless_help() {
        assert!(is_interactive_gui(&args(&["gui"])));
        assert!(is_interactive_gui(&args(&["gui", "--view", "a.dng"])));
        assert!(!is_interactive_gui(&args(&["gui", "--help"])));
        assert!(!is_interactive_gui(&args(&["gui", "-h"])));
    }

    #[test]
    fn cli_args_are_not_interactive_gui() {
        assert!(!is_interactive_gui(&args(&["--help"])));
        assert!(!is_interactive_gui(&args(&["--version"])));
        assert!(!is_interactive_gui(&args(&["shot.dng"])));
        assert!(!is_interactive_gui(&args(&["recompress", "--help"])));
    }
}
