//! What a GPU backend reports of itself for display: the GPU, whether it is
//! on, and its memory. A snapshot, taken without waiting for the GPU lock.

/// A GPU backend's state when it was asked.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct GpuStatus {
    /// The adapter's name.
    pub name: String,
    /// The driver's name and version, as the driver reports them.
    pub driver: String,
    /// Why the GPU was switched off for the session; None while it is on.
    pub disabled: Option<String>,
    /// Steps that fell back from the GPU to the CPU this session.
    pub fallbacks: usize,
    pub memory: GpuMemory,
}

/// GPU memory the backend retains, as of its last operation.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct GpuMemory {
    /// What the backend may retain now.
    pub limit: usize,
    /// Bytes held by operations running now.
    pub in_use: usize,
    /// Free blocks kept for reuse, the longest released first.
    pub free: Vec<FreeBlock>,
    /// Each owner's last operation: the bytes it declared and those it
    /// used, by owner.
    pub owners: Vec<OwnerUse>,
}
impl GpuMemory {
    pub fn free_bytes(&self) -> u64 {
        self.free.iter().map(|block| block.bytes).sum()
    }
}

/// A free block of GPU memory.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FreeBlock {
    /// The kind of operation that allocated it, such as "demosaic".
    pub owner: &'static str,
    pub bytes: u64,
    /// The frame whose data it holds for that frame's next operation, when
    /// it was parked rather than released.
    pub parked_frame: Option<u64>,
}

/// An owner's last operation.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OwnerUse {
    pub owner: &'static str,
    pub declared: u64,
    pub used: u64,
}
