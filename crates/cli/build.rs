//! Gives the Windows executable its icon; the other platforms need nothing
//! at build time.
fn main() {
    println!("cargo:rerun-if-changed=../gui/assets/vkraw.ico");
    #[cfg(windows)]
    winresource::WindowsResource::new()
        .set_icon("../gui/assets/vkraw.ico")
        .compile()
        .expect("compile the Windows icon resource");
}
