//! Compute backend construction with vkraw's availability rules: Auto uses a
//! GPU device (Vulkan, or Metal on macOS) when one initializes and otherwise the CPU; GPU requires
//! one. The actual backend is reported separately from the request.
use crate::settings::{BackendChoice, BackendRequest};
use anyhow::Result;
use vkraw_core::backend::{ComputeBackend, CpuBackend};

pub struct Backend {
    pub compute: Box<dyn ComputeBackend>,
    pub request: BackendRequest,
    /// GPU adapter name, when a device was initialized.
    pub adapter: Option<String>,
    /// Why Auto runs on the CPU, when a GPU device failed to initialize.
    pub fallback: Option<String>,
}
impl Backend {
    /// Human-readable execution: requested choice, actual device, fallback.
    pub fn describe(&self) -> String {
        match (self.request.choice, &self.adapter) {
            (BackendChoice::Cpu, _) => "CPU".into(),
            (_, Some(adapter)) => format!("GPU ({}: {adapter}; CPU fallback per frame)", gpu_api()),
            (BackendChoice::Auto, None) => format!(
                "CPU (Auto: {})",
                self.fallback.as_deref().unwrap_or(if vulkan_compiled() {
                    "no GPU device available"
                } else {
                    "built without GPU support"
                })
            ),
            (BackendChoice::Gpu, None) => "GPU unavailable".into(),
        }
    }
}
/// The API GPU processing uses: "Vulkan" or "Metal".
pub fn gpu_api() -> &'static str {
    #[cfg(feature = "vulkan")]
    return vkraw_vulkan::api_name();
    #[cfg(not(feature = "vulkan"))]
    "GPU"
}
pub fn vulkan_compiled() -> bool {
    cfg!(feature = "vulkan")
}
#[cfg(feature = "vulkan")]
pub use vkraw_vulkan::{ResidentImage, SharedGpu};
/// The device the window draws with, when it is the processing device too.
#[cfg(feature = "vulkan")]
static SHARED: std::sync::OnceLock<SharedGpu> = std::sync::OnceLock::new();
/// Build every later GPU and Auto backend on `gpu`, the device the window
/// draws with, so developed frames can stay on it. Set once, at startup.
#[cfg(feature = "vulkan")]
pub fn share_gpu(gpu: SharedGpu) {
    let _ = SHARED.set(gpu);
}
/// Whether GPU backends are built on the window's device.
pub fn gpu_shared() -> bool {
    #[cfg(feature = "vulkan")]
    return SHARED.get().is_some();
    #[cfg(not(feature = "vulkan"))]
    false
}
pub fn build(request: BackendRequest) -> Result<Backend> {
    if request.choice == BackendChoice::Cpu {
        return Ok(Backend {
            compute: Box::new(CpuBackend),
            request,
            adapter: None,
            fallback: None,
        });
    }
    #[cfg(feature = "vulkan")]
    {
        if request.choice == BackendChoice::Gpu {
            let mut gpu = match SHARED.get() {
                Some(shared) => vkraw_vulkan::VulkanBackend::with_shared(shared)?,
                None => vkraw_vulkan::VulkanBackend::new()?,
            };
            if let Some(limit) = request.gpu_memory {
                gpu = gpu.with_memory_policy(limit)?;
            }
            let adapter = Some(gpu.adapter_name().to_owned());
            return Ok(Backend {
                compute: Box::new(gpu),
                request,
                adapter,
                fallback: None,
            });
        }
        let (mut auto, reason) = match SHARED.get() {
            Some(shared) => vkraw_vulkan::AutoBackend::detect_shared(shared),
            None => vkraw_vulkan::AutoBackend::detect(),
        };
        if let Some(limit) = request.gpu_memory
            && let Some(gpu) = auto.gpu.take()
        {
            auto.gpu = Some(gpu.with_memory_policy(limit)?);
        }
        let adapter = auto.gpu.as_ref().map(|gpu| gpu.adapter_name().to_owned());
        Ok(Backend {
            compute: Box::new(auto),
            request,
            adapter,
            fallback: reason.map(|e| format!("{} unavailable ({e:#})", gpu_api())),
        })
    }
    #[cfg(not(feature = "vulkan"))]
    {
        use anyhow::ensure;
        ensure!(
            request.gpu_memory.is_none(),
            "this binary was built without GPU support"
        );
        ensure!(
            request.choice != BackendChoice::Gpu,
            "this binary was built without GPU support"
        );
        Ok(Backend {
            compute: Box::new(CpuBackend),
            request,
            adapter: None,
            fallback: None,
        })
    }
}
