//! Device memory telemetry: NVML on NVIDIA (never assuming device zero is the
//! adapter), host RAM on Metal unified memory, and [`FALLBACK_BYTES`] elsewhere.
use nvml_wrapper::Nvml;
use std::{
    sync::Mutex,
    time::{Duration, Instant},
};
use vkraw_core::memory::{FALLBACK_BYTES, MemoryPolicy, headroom, host_memory};

/// When telemetry was read, and the reading as (usable, total) bytes.
type Sample = Option<(Instant, Option<(usize, usize)>)>;
enum Source {
    Nvml { nvml: Box<Nvml>, indices: Vec<u32> },
    Unified,
    Unknown,
}
impl Source {
    fn from_adapter(info: &wgpu::AdapterInfo) -> Self {
        if info.backend == wgpu::Backend::Metal
            && info.device_type == wgpu::DeviceType::IntegratedGpu
        {
            return Self::Unified;
        }
        if info.vendor == 0x10de
            && let Ok(nvml) = Nvml::init()
        {
            let mut indices = Vec::new();
            for i in 0..nvml.device_count().unwrap_or(0) {
                if let Ok(device) = nvml.device_by_index(i)
                    && device.name().ok().as_deref() == Some(info.name.as_str())
                    && device
                        .pci_info()
                        .is_ok_and(|pci| pci.pci_device_id >> 16 == info.device)
                {
                    indices.push(i);
                }
            }
            if !indices.is_empty() {
                return Self::Nvml {
                    nvml: Box::new(nvml),
                    indices,
                };
            }
        }
        Self::Unknown
    }
    fn read(&self) -> Option<(usize, usize)> {
        match self {
            Self::Nvml { nvml, indices } => {
                // Identical adapters have no portable bus identifier in AdapterInfo.
                // Use the least available matching device, rather than overadmitting.
                let mut result: Option<(usize, usize)> = None;
                for &index in indices {
                    let info = nvml.device_by_index(index).ok()?.memory_info().ok()?;
                    let item = (
                        usize::try_from(info.free).ok()?,
                        usize::try_from(info.total).ok()?,
                    );
                    result =
                        Some(result.map_or(item, |old| (old.0.min(item.0), old.1.min(item.1))));
                }
                result
            }
            Self::Unified => host_memory(),
            Self::Unknown => None,
        }
    }
}
pub(crate) struct DeviceMemory {
    source: Source,
    sampled: Mutex<Sample>,
}
impl DeviceMemory {
    pub fn new(info: &wgpu::AdapterInfo) -> Self {
        Self {
            source: Source::from_adapter(info),
            sampled: Mutex::new(None),
        }
    }
    /// Usable bytes are the free memory plus the bytes this backend retained
    /// when it was read. Retaining or releasing storage moves both equally, so
    /// a reading cached for 100 ms stays valid while the retained storage
    /// changes; `refresh` reads again regardless.
    fn available(&self, retained: usize, refresh: bool) -> Option<(usize, usize)> {
        let mut sampled = self.sampled.lock().ok()?;
        if !refresh
            && let Some((when, value)) = *sampled
            && when.elapsed() < Duration::from_millis(100)
        {
            return value;
        }
        let value = self
            .source
            .read()
            .map(|(free, total)| (free.saturating_add(retained), total));
        *sampled = Some((Instant::now(), value));
        value
    }
    pub fn limit(&self, policy: MemoryPolicy, retained: usize, refresh: bool) -> usize {
        match policy {
            MemoryPolicy::Fixed(bytes) => bytes,
            MemoryPolicy::Auto => match self.source {
                Source::Nvml { .. } => auto_limit(self.available(retained, refresh)),
                Source::Unified => unified_auto_limit(self.available(retained, refresh)),
                Source::Unknown => FALLBACK_BYTES,
            },
        }
    }
}
fn auto_limit(telemetry: Option<(usize, usize)>) -> usize {
    telemetry.map_or(FALLBACK_BYTES, |(usable, total)| {
        usable.saturating_sub(total - headroom(total, 10))
    })
}
/// Auto limit on Metal unified memory: 80% of usable RAM (matching the host
/// policy), capped at 65% of total RAM (near Metal's recommended working set).
fn unified_auto_limit(telemetry: Option<(usize, usize)>) -> usize {
    telemetry.map_or(FALLBACK_BYTES, |(usable, total)| {
        let cap = total / 100 * 65 + total % 100 * 65 / 100;
        headroom(usable, 20).min(cap)
    })
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn pressure_cache_and_missing_telemetry() {
        assert_eq!(auto_limit(None), FALLBACK_BYTES);
        assert_eq!(auto_limit(Some((600, 1000))), 500);
        assert_eq!(auto_limit(Some((0, 1000))), 0);
    }
    #[test]
    fn unified_limit_leaves_headroom_and_caps_at_65_percent() {
        // Normal case: 80% of usable RAM is below the 65% cap.
        assert_eq!(unified_auto_limit(Some((600, 1000))), 480);
        // Cap reached: 80% of 900 (720) exceeds 65% of 1000 (650).
        assert_eq!(unified_auto_limit(Some((900, 1000))), 650);
        // Usable can equal total (e.g. available + retained); still capped at 65%.
        assert_eq!(unified_auto_limit(Some((1000, 1000))), 650);
        // Nothing available.
        assert_eq!(unified_auto_limit(Some((0, 1000))), 0);
        // Reading unavailable falls back to FALLBACK_BYTES.
        assert_eq!(unified_auto_limit(None), FALLBACK_BYTES);
        // Large values do not overflow.
        let gib16 = 16 * 1024 * 1024 * 1024;
        assert_eq!(
            unified_auto_limit(Some((gib16, gib16))),
            gib16 / 100 * 65 + gib16 % 100 * 65 / 100
        );
        assert_eq!(
            unified_auto_limit(Some((usize::MAX, usize::MAX))),
            usize::MAX / 100 * 65 + usize::MAX % 100 * 65 / 100
        );
    }
    #[test]
    fn unified_source_matches_only_metal_integrated_gpus() {
        let info = |backend, device_type| wgpu::AdapterInfo {
            name: String::new(),
            vendor: 0x106b,
            device: 0,
            device_type,
            driver: String::new(),
            driver_info: String::new(),
            backend,
        };
        assert!(matches!(
            Source::from_adapter(&info(wgpu::Backend::Metal, wgpu::DeviceType::IntegratedGpu)),
            Source::Unified
        ));
        assert!(matches!(
            Source::from_adapter(&info(wgpu::Backend::Metal, wgpu::DeviceType::DiscreteGpu)),
            Source::Unknown
        ));
        assert!(matches!(
            Source::from_adapter(&info(
                wgpu::Backend::Vulkan,
                wgpu::DeviceType::IntegratedGpu
            )),
            Source::Unknown
        ));
        assert!(matches!(
            Source::from_adapter(&info(wgpu::Backend::Metal, wgpu::DeviceType::Cpu)),
            Source::Unknown
        ));
    }
}

#[derive(Debug)]
pub(crate) struct AdmissionError(pub usize, pub usize);
impl std::fmt::Display for AdmissionError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "GPU frame requires {}, exceeding GPU memory limit {}",
            vkraw_core::memory::format_bytes(self.0),
            vkraw_core::memory::format_bytes(self.1)
        )
    }
}
impl std::error::Error for AdmissionError {}
