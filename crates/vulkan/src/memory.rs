//! Optional safe NVIDIA telemetry. Never assume NVML device zero is the adapter.
use nvml_wrapper::Nvml;
use std::{
    sync::Mutex,
    time::{Duration, Instant},
};
use vkraw_core::memory::{FALLBACK_BYTES, MemoryPolicy, headroom};

/// When telemetry was read, and the reading as (usable, total) bytes.
type Sample = Option<(Instant, Option<(usize, usize)>)>;
pub(crate) struct DeviceMemory {
    nvml: Option<Nvml>,
    indices: Vec<u32>,
    sampled: Mutex<Sample>,
}
impl DeviceMemory {
    pub fn new(info: &wgpu::AdapterInfo) -> Self {
        let nvml = (info.vendor == 0x10de).then(|| Nvml::init().ok()).flatten();
        let mut indices = Vec::new();
        if let Some(nvml) = &nvml {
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
        }
        Self {
            nvml,
            indices,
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
        let value = (|| {
            let nvml = self.nvml.as_ref()?;
            // Identical adapters have no portable bus identifier in AdapterInfo.
            // Use the least available matching device, rather than overadmitting.
            let mut result: Option<(usize, usize)> = None;
            for &index in &self.indices {
                let info = nvml.device_by_index(index).ok()?.memory_info().ok()?;
                let item = (
                    usize::try_from(info.free).ok()?,
                    usize::try_from(info.total).ok()?,
                );
                result = Some(result.map_or(item, |old| (old.0.min(item.0), old.1.min(item.1))));
            }
            result.map(|(free, total)| (free.saturating_add(retained), total))
        })();
        *sampled = Some((Instant::now(), value));
        value
    }
    pub fn limit(&self, policy: MemoryPolicy, retained: usize, refresh: bool) -> usize {
        match policy {
            MemoryPolicy::Fixed(bytes) => bytes,
            MemoryPolicy::Auto => auto_limit(self.available(retained, refresh)),
        }
    }
}
fn auto_limit(telemetry: Option<(usize, usize)>) -> usize {
    telemetry.map_or(FALLBACK_BYTES, |(usable, total)| {
        usable.saturating_sub(total - headroom(total, 10))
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
