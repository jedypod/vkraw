//! Compute backend construction with vkraw's availability rules: Auto uses a
//! Vulkan device when one initializes and otherwise the CPU; GPU requires
//! one. The actual backend is reported separately from the request.
use crate::settings::{BackendChoice, BackendRequest};
use anyhow::{Result, ensure};
use vkraw_core::backend::{ComputeBackend, CpuBackend};

pub struct Backend {
    pub compute: Box<dyn ComputeBackend>,
    pub request: BackendRequest,
    /// Vulkan adapter name, when a device was initialized.
    pub adapter: Option<String>,
    /// Why Auto runs on the CPU, when a Vulkan device failed to initialize.
    pub fallback: Option<String>,
}
impl Backend {
    /// Human-readable execution: requested choice, actual device, fallback.
    pub fn describe(&self) -> String {
        match (self.request.choice, &self.adapter) {
            (BackendChoice::Cpu, _) => "CPU".into(),
            (_, Some(adapter)) => format!("GPU (Vulkan: {adapter}; CPU fallback per frame)"),
            (BackendChoice::Auto, None) => format!(
                "CPU (Auto: {})",
                self.fallback.as_deref().unwrap_or(if vulkan_compiled() {
                    "no Vulkan device available"
                } else {
                    "built without Vulkan support"
                })
            ),
            (BackendChoice::Gpu, None) => "GPU unavailable".into(),
        }
    }
}
pub fn vulkan_compiled() -> bool {
    cfg!(feature = "vulkan")
}
pub fn build(request: BackendRequest) -> Result<Backend> {
    ensure!(
        request.choice != BackendChoice::Cpu || request.gpu_memory.is_none(),
        "--gpu-memory-limit requires auto or gpu backend"
    );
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
            let mut gpu = vkraw_vulkan::VulkanBackend::new()?;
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
        let (mut auto, reason) = vkraw_vulkan::AutoBackend::detect();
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
            fallback: reason.map(|e| format!("Vulkan unavailable ({e:#})")),
        })
    }
    #[cfg(not(feature = "vulkan"))]
    {
        ensure!(
            request.gpu_memory.is_none(),
            "this binary was built without Vulkan support"
        );
        ensure!(
            request.choice != BackendChoice::Gpu,
            "this binary was built without Vulkan support"
        );
        Ok(Backend {
            compute: Box::new(CpuBackend),
            request,
            adapter: None,
            fallback: None,
        })
    }
}
