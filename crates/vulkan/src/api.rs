//! The graphics API GPU processing runs on: Metal on macOS, Vulkan elsewhere.
use anyhow::Result;

/// Set to `vulkan` on macOS to process through MoltenVK instead of Metal.
const VARIABLE: &str = "VKRAW_GPU_API";

/// The API this process uses for GPU processing.
pub fn api() -> Result<wgpu::Backend> {
    select(
        cfg!(target_os = "macos"),
        std::env::var_os(VARIABLE).as_deref(),
    )
}
/// Its name in messages; the platform's own when [`api`] is an error.
pub fn api_name() -> &'static str {
    match api() {
        Ok(wgpu::Backend::Metal) => "Metal",
        Ok(_) => "Vulkan",
        Err(_) => "GPU",
    }
}
fn select(macos: bool, requested: Option<&std::ffi::OsStr>) -> Result<wgpu::Backend> {
    match requested
        .map(|v| v.to_string_lossy().to_lowercase())
        .as_deref()
    {
        None | Some("") if macos => Ok(wgpu::Backend::Metal),
        Some("metal") if macos => Ok(wgpu::Backend::Metal),
        None | Some("" | "vulkan") => Ok(wgpu::Backend::Vulkan),
        Some(other) => anyhow::bail!("{VARIABLE}={other} is not available on this system"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn macos_defaults_to_metal_and_can_choose_vulkan() {
        let select = |macos, v: Option<&str>| select(macos, v.map(std::ffi::OsStr::new)).ok();
        assert_eq!(select(true, None), Some(wgpu::Backend::Metal));
        assert_eq!(select(true, Some("Metal")), Some(wgpu::Backend::Metal));
        assert_eq!(select(true, Some("vulkan")), Some(wgpu::Backend::Vulkan));
        assert_eq!(select(false, None), Some(wgpu::Backend::Vulkan));
        assert_eq!(select(false, Some("metal")), None);
        assert_eq!(select(true, Some("dx12")), None);
    }
}
