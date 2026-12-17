//! One arena for the GPU buffers kept between operations.
//!
//! A block is one buffer, free (kept between operations, evictable) or leased
//! (held by an operation in flight). An operation opens a lease with the
//! bytes it declares, takes its buffers through the arena and, after a
//! complete run, restores the lease: its blocks become free again. A lease
//! dropped instead, as after a failed run, drops its blocks with it, so a
//! buffer a failed run left mapped or map-pending is never handed out again.
//!
//! Admission evicts free blocks, the longest released first, until the
//! leased and free blocks and the declared bytes fit the limit. An open
//! lease is charged its declared bytes from the start, or its blocks once
//! they exceed them, so a second lease is admitted against both.
//!
//! A lease can also be parked: restored with one of its blocks tagged, so a
//! later operation can claim that block with its contents instead of
//! uploading them again. A tagged block is free like any other: reuse or
//! eviction takes it, and the claim then finds nothing. A trim of idle storage
//! leaves the blocks of frames still in flight ([`Arena::need`]).
use crate::memory::AdmissionError;
use std::{
    collections::HashMap,
    sync::{
        Arc, Weak,
        atomic::{AtomicUsize, Ordering},
    },
};
use wgpu::BufferUsages;

/// Creates the arena's buffers: the GPU, or a mock in tests.
pub(crate) trait Allocate {
    type Buffer: Clone + PartialEq;
    fn allocate(&self, label: &str, bytes: u64, usage: BufferUsages) -> Self::Buffer;
}
impl Allocate for wgpu::Device {
    type Buffer = wgpu::Buffer;
    fn allocate(&self, label: &str, bytes: u64, usage: BufferUsages) -> wgpu::Buffer {
        self.create_buffer(&wgpu::BufferDescriptor {
            label: Some(label),
            size: bytes,
            usage,
            mapped_at_creation: false,
        })
    }
}

/// One buffer an operation takes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Request {
    pub label: &'static str,
    pub bytes: u64,
    pub usage: BufferUsages,
}
/// What one run of an operation takes, in order, and the total: the bytes
/// planning reserves and the operation's lease declares.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Footprint<const N: usize> {
    pub bytes: u64,
    pub requests: [Request; N],
}
impl<const N: usize> Footprint<N> {
    pub fn new(requests: [Request; N]) -> Self {
        let bytes = requests
            .iter()
            .map(|request| request.bytes)
            .fold(0, u64::saturating_add);
        Self { bytes, requests }
    }
}

/// What a parked block holds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Stage {
    /// A frame's normalized mosaic: decoded, or corrected by the axial CA
    /// pass.
    Mosaic,
    /// A decoded mosaic whose host frame holds only some tiles: losing it
    /// costs the frame a full decode, so reuse never takes it, nor a trim
    /// while the frame lives; eviction still may.
    SparseMosaic,
    /// A deferred frame's decoded RGB, turned to the output orientation,
    /// whose host frame holds only some tiles: kept as a sparse mosaic.
    SparseRgb,
}
impl Stage {
    /// Whether losing the block costs its frame a full decode.
    fn sparse(self) -> bool {
        matches!(self, Self::SparseMosaic | Self::SparseRgb)
    }
}
/// The name of a parked block's contents: whose frame, after which stage,
/// and how many bytes of it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Tag {
    pub frame: u64,
    pub stage: Stage,
    pub bytes: u64,
}

struct Block<B> {
    buffer: B,
    bytes: u64,
    usage: BufferUsages,
    owner: &'static str,
    /// Set while the block is free and holds what a parked lease left.
    tag: Option<Tag>,
}

/// A bind group's layout and buffer bindings (buffer, offset, size).
type GroupKey = (
    wgpu::BindGroupLayout,
    Vec<(wgpu::Buffer, u64, Option<wgpu::BufferSize>)>,
);

/// The blocks one operation holds while it records, submits and reads back.
/// Restore it to the arena after a complete run; drop it after a failure.
pub(crate) struct Lease<B> {
    owner: &'static str,
    budget: u64,
    generation: u64,
    blocks: Vec<Block<B>>,
    /// Bytes requested, the high-water mark compared with the budget.
    requested: u64,
    /// The largest block allocated for each usage: free blocks of the same
    /// owner and usage that are smaller have been outgrown.
    grown: Vec<(BufferUsages, u64)>,
    groups: HashMap<GroupKey, wgpu::BindGroup>,
    allocations: usize,
    reuses: usize,
    claims: usize,
    /// The bytes this lease adds to the arena's leased total: its budget, or
    /// its blocks once they exceed it. They leave the total when the lease
    /// is restored or dropped.
    charged: usize,
    leased: Arc<AtomicUsize>,
}
/// What a lease took: buffers created and free blocks reused, and the bytes
/// of its blocks.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Counts {
    pub allocations: usize,
    pub reuses: usize,
    pub claims: usize,
    pub held: usize,
}
impl<B> Lease<B> {
    pub fn owner(&self) -> &'static str {
        self.owner
    }
    pub fn counts(&self) -> Counts {
        Counts {
            allocations: self.allocations,
            reuses: self.reuses,
            claims: self.claims,
            held: self.held(),
        }
    }
    /// A bind group of `bindings`, binding `i` to `bindings[i]`; the same
    /// layout and bindings get the same group for the life of the lease.
    pub fn group(
        &mut self,
        device: &wgpu::Device,
        layout: &wgpu::BindGroupLayout,
        label: &str,
        bindings: &[wgpu::BufferBinding<'_>],
    ) -> wgpu::BindGroup {
        let key = (
            layout.clone(),
            bindings
                .iter()
                .map(|binding| (binding.buffer.clone(), binding.offset, binding.size))
                .collect(),
        );
        self.groups
            .entry(key)
            .or_insert_with(|| {
                let entries: Vec<_> = (0..)
                    .zip(bindings)
                    .map(|(binding, buffer)| wgpu::BindGroupEntry {
                        binding,
                        resource: wgpu::BindingResource::Buffer(buffer.clone()),
                    })
                    .collect();
                device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some(label),
                    layout,
                    entries: &entries,
                })
            })
            .clone()
    }
    fn held(&self) -> usize {
        self.blocks.iter().map(|block| block.bytes as usize).sum()
    }
    /// Charge the larger of the budget and the blocks' bytes.
    fn charge(&mut self) {
        let charge = self.held().max(self.budget as usize);
        self.leased
            .fetch_add(charge - self.charged, Ordering::Relaxed);
        self.charged = charge;
    }
}
impl<B> Drop for Lease<B> {
    fn drop(&mut self) {
        self.leased.fetch_sub(self.charged, Ordering::Relaxed);
    }
}

/// An owner's last restored lease: what it declared and what it requested.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Mark {
    pub declared: u64,
    pub used: u64,
}
/// One free block in [`Report`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Entry {
    pub owner: &'static str,
    pub bytes: u64,
    /// The frame whose data the block holds, when it is parked.
    pub frame: Option<u64>,
}
/// The arena's ledger.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Report {
    /// Free blocks, the longest released first.
    pub free: Vec<Entry>,
    /// Bytes charged to open leases: each its budget, or its blocks once
    /// they exceed it.
    pub leased: usize,
    /// Each owner's last restored lease, by owner.
    pub marks: Vec<(&'static str, Mark)>,
}

pub(crate) struct Arena<A: Allocate> {
    allocator: A,
    /// Free blocks, the longest released first.
    free: Vec<Block<A::Buffer>>,
    leased: Arc<AtomicUsize>,
    /// Advanced by [`Self::discard`]: a lease opened before then is dropped
    /// on return instead of kept.
    generation: u64,
    marks: HashMap<&'static str, Mark>,
    /// The parked frames [`Self::trim_to`] keeps while their reference lives.
    needed: HashMap<u64, Weak<()>>,
}
impl<A: Allocate> Arena<A> {
    pub fn new(allocator: A) -> Self {
        Self {
            allocator,
            free: Vec::new(),
            leased: Arc::default(),
            generation: 0,
            marks: HashMap::new(),
            needed: HashMap::new(),
        }
    }
    pub fn free_bytes(&self) -> usize {
        self.free.iter().map(|block| block.bytes as usize).sum()
    }
    pub fn leased_bytes(&self) -> usize {
        self.leased.load(Ordering::Relaxed)
    }
    /// Bytes of every block, free or leased.
    pub fn retained(&self) -> usize {
        self.free_bytes() + self.leased_bytes()
    }
    /// A lease for `owner`, which declares `budget` bytes, once the arena's
    /// blocks and the budget fit `limit`: free blocks are evicted, the
    /// longest released first, until they do. Fails when the budget alone
    /// does not fit.
    pub fn open(
        &mut self,
        owner: &'static str,
        budget: u64,
        limit: usize,
    ) -> Result<Lease<A::Buffer>, AdmissionError> {
        let demand = usize::try_from(budget).unwrap_or(usize::MAX);
        if demand > limit {
            return Err(AdmissionError(demand, limit));
        }
        self.evict_to(limit - demand);
        self.leased.fetch_add(demand, Ordering::Relaxed);
        Ok(Lease {
            owner,
            budget,
            generation: self.generation,
            blocks: Vec::new(),
            requested: 0,
            grown: Vec::new(),
            groups: HashMap::new(),
            allocations: 0,
            reuses: 0,
            claims: 0,
            charged: demand,
            leased: self.leased.clone(),
        })
    }
    /// A buffer of at least `bytes` for `lease`: a free block of `usage`
    /// that is at most twice `bytes`, untagged blocks before tagged ones and
    /// then the smallest, or a new one. A reused block loses its tag.
    pub fn buffer(
        &mut self,
        lease: &mut Lease<A::Buffer>,
        label: &'static str,
        bytes: u64,
        usage: BufferUsages,
    ) -> A::Buffer {
        lease.requested += bytes;
        let fit = (0..self.free.len())
            .filter(|&i| {
                let block = &self.free[i];
                block.usage == usage
                    && (bytes..=bytes.saturating_mul(2)).contains(&block.bytes)
                    && block.tag.is_none_or(|tag| !tag.stage.sparse())
            })
            .min_by_key(|&i| (self.free[i].tag.is_some(), self.free[i].bytes));
        let block = match fit {
            Some(i) => {
                lease.reuses += 1;
                Block {
                    owner: lease.owner,
                    tag: None,
                    ..self.free.remove(i)
                }
            }
            None => {
                lease.allocations += 1;
                match lease.grown.iter_mut().find(|(grown, _)| *grown == usage) {
                    Some((_, largest)) => *largest = (*largest).max(bytes),
                    None => lease.grown.push((usage, bytes)),
                }
                Block {
                    buffer: self.allocator.allocate(label, bytes, usage),
                    bytes,
                    usage,
                    owner: lease.owner,
                    tag: None,
                }
            }
        };
        let buffer = block.buffer.clone();
        lease.blocks.push(block);
        lease.charge();
        buffer
    }
    /// Take back the blocks of a lease whose run completed, as the most
    /// recently released. They are dropped instead when the arena was
    /// discarded since the lease was opened. Free blocks of the lease's owner
    /// that it outgrew are dropped. Returns what the lease declared and
    /// requested, which the arena also records for its owner.
    pub fn restore(&mut self, lease: Lease<A::Buffer>) -> Mark {
        self.release(lease, None).0
    }
    /// [`Self::restore`], tagging the block of `buffer` with `tag`, and
    /// whether it did: not when the lease is dropped or lacks the block. A
    /// free block that held `tag` before loses it.
    pub fn park(&mut self, lease: Lease<A::Buffer>, buffer: &A::Buffer, tag: Tag) -> (Mark, bool) {
        self.release(lease, Some((buffer, tag)))
    }
    /// The free block tagged `tag`, taken into `lease` with its contents
    /// untouched since it was parked, or None when reuse, eviction or a
    /// discard took it since, or it lacks `usage`.
    pub fn claim(
        &mut self,
        lease: &mut Lease<A::Buffer>,
        tag: Tag,
        usage: BufferUsages,
    ) -> Option<A::Buffer> {
        let i = self
            .free
            .iter()
            .position(|block| block.tag == Some(tag) && block.usage.contains(usage))?;
        let block = Block {
            owner: lease.owner,
            tag: None,
            ..self.free.remove(i)
        };
        lease.requested += tag.bytes;
        lease.claims += 1;
        let buffer = block.buffer.clone();
        lease.blocks.push(block);
        lease.charge();
        Some(buffer)
    }
    fn release(
        &mut self,
        mut lease: Lease<A::Buffer>,
        park: Option<(&A::Buffer, Tag)>,
    ) -> (Mark, bool) {
        let mark = Mark {
            declared: lease.budget,
            used: lease.requested,
        };
        self.marks.insert(lease.owner, mark);
        self.leased.fetch_sub(lease.charged, Ordering::Relaxed);
        lease.charged = 0;
        let mut blocks = std::mem::take(&mut lease.blocks);
        if lease.generation != self.generation {
            return (mark, false);
        }
        let mut parked = false;
        if let Some((buffer, tag)) = park {
            for block in &mut self.free {
                if block.tag == Some(tag) {
                    block.tag = None;
                }
            }
            if let Some(block) = blocks.iter_mut().find(|block| block.buffer == *buffer) {
                block.tag = Some(tag);
                parked = true;
            }
        }
        self.free.retain(|block| {
            block.owner != lease.owner
                || !lease
                    .grown
                    .iter()
                    .any(|&(usage, bytes)| usage == block.usage && block.bytes < bytes)
        });
        self.free.extend(blocks);
        (mark, parked)
    }
    /// Drop every free block; leases opened before are dropped on return.
    pub fn discard(&mut self) {
        self.free.clear();
        self.generation += 1;
    }
    /// Evict free blocks, the longest released first, until the leased and
    /// free blocks fit `limit` or no free block is left.
    pub fn evict_to(&mut self, limit: usize) {
        let mut retained = self.retained();
        let evicted = self
            .free
            .iter()
            .take_while(|block| {
                let over = retained > limit;
                if over {
                    retained -= block.bytes as usize;
                }
                over
            })
            .count();
        self.free.drain(..evicted);
    }
    /// Keep the blocks parked for `frame` through a trim while `needed` lives.
    pub fn need(&mut self, frame: u64, needed: Weak<()>) {
        self.needed.insert(frame, needed);
    }
    /// [`Self::evict_to`] for idle storage only: blocks a live frame needs
    /// ([`Self::need`]) stay, even above `limit`.
    pub fn trim_to(&mut self, limit: usize) {
        self.needed.retain(|_, needed| needed.strong_count() > 0);
        let mut retained = self.retained();
        let needed = &self.needed;
        self.free.retain(|block| {
            let keep =
                retained <= limit || block.tag.is_some_and(|tag| needed.contains_key(&tag.frame));
            if !keep {
                retained -= block.bytes as usize;
            }
            keep
        });
    }
    pub fn report(&self) -> Report {
        let mut marks: Vec<_> = self
            .marks
            .iter()
            .map(|(&owner, &mark)| (owner, mark))
            .collect();
        marks.sort_unstable_by_key(|&(owner, _)| owner);
        Report {
            free: self
                .free
                .iter()
                .map(|block| Entry {
                    owner: block.owner,
                    bytes: block.bytes,
                    frame: block.tag.map(|tag| tag.frame),
                })
                .collect(),
            leased: self.leased_bytes(),
            marks,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::{
        cell::{Cell, RefCell},
        collections::HashSet,
        rc::Rc,
    };

    /// Buffer ids alive anywhere, arena or test.
    type Live = Rc<RefCell<HashSet<u64>>>;
    /// A buffer: an id, live until its last clone drops.
    #[derive(Clone)]
    struct Buffer(Rc<Token>);
    impl PartialEq for Buffer {
        fn eq(&self, other: &Self) -> bool {
            self.0.id == other.0.id
        }
    }
    struct Token {
        id: u64,
        live: Live,
    }
    impl Drop for Token {
        fn drop(&mut self) {
            self.live.borrow_mut().remove(&self.id);
        }
    }
    #[derive(Default)]
    struct Mock {
        next: Cell<u64>,
        live: Live,
    }
    impl Allocate for Mock {
        type Buffer = Buffer;
        fn allocate(&self, _: &str, _: u64, _: BufferUsages) -> Buffer {
            let id = self.next.get();
            self.next.set(id + 1);
            self.live.borrow_mut().insert(id);
            Buffer(Rc::new(Token {
                id,
                live: self.live.clone(),
            }))
        }
    }
    fn id(block: &Block<Buffer>) -> u64 {
        block.buffer.0.id
    }
    fn free_ids(arena: &Arena<Mock>) -> Vec<u64> {
        arena.free.iter().map(id).collect()
    }
    fn arena() -> (Arena<Mock>, Live) {
        let mock = Mock::default();
        let live = mock.live.clone();
        (Arena::new(mock), live)
    }
    const STORAGE: BufferUsages = BufferUsages::STORAGE;
    const READ: BufferUsages = BufferUsages::MAP_READ.union(BufferUsages::COPY_DST);

    /// Deterministic draws below `n`.
    struct Rng(u64);
    impl Rng {
        fn below(&mut self, n: u64) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0 % n
        }
    }

    /// Random sequences of open, buffer, restore, drop (a failed run),
    /// discard, park and claim, checked after every step against the blocks
    /// the test holds: admission never exceeds the limit and evicts the
    /// longest released first, every live buffer is one block exactly once,
    /// the leased total is the leases' blocks, no block of a failed or stale
    /// lease is free again, and the tagged free blocks are exactly the parked
    /// blocks that stayed free since, so a claim returns the parked block
    /// and a block reused, evicted or discarded since never claims.
    #[test]
    fn random_sequences_keep_the_arena_consistent() {
        const OWNERS: [&str; 3] = ["axial", "solve", "demosaic"];
        const USAGES: [BufferUsages; 3] = [STORAGE, READ, BufferUsages::UNIFORM];
        for seed in 1..=400u64 {
            let mut rng = Rng(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15));
            let (mut arena, live) = arena();
            let mut leases: Vec<Lease<Buffer>> = Vec::new();
            let mut dropped: HashSet<u64> = HashSet::new();
            // Every tag parked, and the parked blocks still free since.
            let mut tags: Vec<Tag> = Vec::new();
            let mut parked: Vec<(Tag, u64)> = Vec::new();
            for step in 0..300 {
                let context = format!("seed {seed} step {step}");
                match rng.below(20) {
                    0..=2 => {
                        let owner = OWNERS[rng.below(3) as usize];
                        let budget = rng.below(96);
                        let limit = rng.below(320) as usize;
                        let before = free_ids(&arena);
                        let sizes: Vec<u64> = arena.free.iter().map(|b| b.bytes).collect();
                        match arena.open(owner, budget, limit) {
                            Ok(lease) => {
                                // The new lease is charged its budget at once.
                                // Only leases outlive admission: free blocks
                                // never keep the limit exceeded.
                                let retained = arena.retained();
                                assert!(retained <= limit || arena.free.is_empty(), "{context}");
                                let after = free_ids(&arena);
                                assert!(before.ends_with(&after), "{context}");
                                // Eviction stops as soon as the budget fits.
                                if let Some(evicted) = before.len().checked_sub(after.len() + 1) {
                                    assert!(retained + sizes[evicted] as usize > limit);
                                }
                                leases.push(lease);
                            }
                            Err(AdmissionError(demand, held)) => {
                                assert!(demand > limit && held == limit, "{context}");
                                assert_eq!(free_ids(&arena), before, "{context}");
                            }
                        }
                    }
                    3..=9 if !leases.is_empty() => {
                        let at = rng.below(leases.len() as u64) as usize;
                        let bytes = 1 + rng.below(40);
                        let usage = USAGES[rng.below(3) as usize];
                        // Untagged blocks first, then the smallest.
                        let candidates: Vec<(u64, (bool, u64))> = arena
                            .free
                            .iter()
                            .filter(|b| {
                                b.usage == usage && b.bytes >= bytes && b.bytes <= 2 * bytes
                            })
                            .map(|b| (id(b), (b.tag.is_some(), b.bytes)))
                            .collect();
                        let lease = &mut leases[at];
                        drop(arena.buffer(lease, "test", bytes, usage));
                        let block = lease.blocks.last().unwrap();
                        assert_eq!(block.usage, usage, "{context}");
                        assert!(
                            block.bytes >= bytes && block.bytes <= 2 * bytes,
                            "{context}"
                        );
                        match candidates.iter().map(|&(_, b)| b).min() {
                            Some((_, smallest)) => {
                                assert_eq!(block.bytes, smallest, "{context}");
                                assert!(candidates.iter().any(|&(i, _)| i == id(block)));
                            }
                            None => assert_eq!(block.bytes, bytes, "{context}"),
                        }
                    }
                    10..=12 if !leases.is_empty() => {
                        let lease = leases.swap_remove(rng.below(leases.len() as u64) as usize);
                        let ids: Vec<u64> = lease.blocks.iter().map(id).collect();
                        let stale = lease.generation != arena.generation;
                        let owner = lease.owner;
                        let grown = lease.grown.clone();
                        arena.restore(lease);
                        let free = free_ids(&arena);
                        if stale {
                            assert!(ids.iter().all(|i| !free.contains(i)), "{context}");
                            dropped.extend(ids);
                        } else {
                            assert!(free.ends_with(&ids), "{context}");
                            // Nothing the owner outgrew stays free.
                            assert!(
                                arena.free.iter().all(|b| b.owner != owner
                                    || ids.contains(&id(b))
                                    || grown.iter().all(|&(u, n)| u != b.usage || b.bytes >= n)),
                                "{context}"
                            );
                        }
                    }
                    13..=14 if !leases.is_empty() => {
                        let lease = leases.swap_remove(rng.below(leases.len() as u64) as usize);
                        dropped.extend(lease.blocks.iter().map(id));
                        drop(lease);
                    }
                    15 => {
                        arena.discard();
                        assert!(arena.free.is_empty(), "{context}");
                    }
                    16..=17 if leases.iter().any(|lease| !lease.blocks.is_empty()) => {
                        let full: Vec<usize> = (0..leases.len())
                            .filter(|&i| !leases[i].blocks.is_empty())
                            .collect();
                        let lease = leases.swap_remove(full[rng.below(full.len() as u64) as usize]);
                        let block = &lease.blocks[rng.below(lease.blocks.len() as u64) as usize];
                        let (buffer, picked) = (block.buffer.clone(), id(block));
                        let tag = Tag {
                            frame: tags.len() as u64,
                            stage: Stage::Mosaic,
                            bytes: block.bytes,
                        };
                        tags.push(tag);
                        let ids: Vec<u64> = lease.blocks.iter().map(id).collect();
                        let current = lease.generation == arena.generation;
                        if current {
                            parked.push((tag, picked));
                        } else {
                            dropped.extend(ids);
                        }
                        assert_eq!(arena.park(lease, &buffer, tag).1, current, "{context}");
                    }
                    18..=19 if !tags.is_empty() && !leases.is_empty() => {
                        let tag = tags[rng.below(tags.len() as u64) as usize];
                        let at = rng.below(leases.len() as u64) as usize;
                        let expected = parked
                            .iter()
                            .position(|&(parked, _)| parked == tag)
                            .map(|i| parked.swap_remove(i).1);
                        let claimed = arena
                            .claim(&mut leases[at], tag, BufferUsages::empty())
                            .map(|b| b.0.id);
                        assert_eq!(claimed, expected, "{context}");
                        if let Some(claimed) = claimed {
                            assert_eq!(id(leases[at].blocks.last().unwrap()), claimed);
                        }
                    }
                    _ => {}
                }
                // A parked block stays claimable only while it stays free.
                let free_now = free_ids(&arena);
                parked.retain(|(_, i)| free_now.contains(i));
                let mut tagged: Vec<(Tag, u64)> = arena
                    .free
                    .iter()
                    .filter_map(|b| b.tag.map(|tag| (tag, id(b))))
                    .collect();
                let mut model = parked.clone();
                tagged.sort_by_key(|&(tag, _)| tag.frame);
                model.sort_by_key(|&(tag, _)| tag.frame);
                assert_eq!(tagged, model, "{context}: tagged blocks");
                let free = free_ids(&arena);
                let held: Vec<u64> = leases
                    .iter()
                    .flat_map(|lease| lease.blocks.iter().map(id))
                    .collect();
                let all: Vec<u64> = free.iter().chain(&held).copied().collect();
                let unique: HashSet<u64> = all.iter().copied().collect();
                assert_eq!(unique.len(), all.len(), "{context}: a block twice");
                assert_eq!(unique, *live.borrow(), "{context}: leaked or lost");
                assert!(free.iter().all(|i| !dropped.contains(i)), "{context}");
                // Every open lease is charged its budget, or its blocks once
                // they exceed it.
                let budgets: usize = leases.iter().map(|lease| lease.budget as usize).sum();
                let leased: usize = leases
                    .iter()
                    .map(|lease| lease.held().max(lease.budget as usize))
                    .sum();
                assert!(arena.leased_bytes() >= budgets, "{context}");
                assert_eq!(arena.leased_bytes(), leased, "{context}");
            }
            leases.clear();
            assert_eq!(arena.leased_bytes(), 0);
            drop(arena);
            assert!(live.borrow().is_empty(), "seed {seed}: leaked");
        }
    }

    #[test]
    fn blocks_are_reused_up_to_twice_the_request() {
        let (mut arena, _) = arena();
        let mut lease = arena.open("a", 100, 1000).unwrap();
        arena.buffer(&mut lease, "x", 100, STORAGE);
        arena.restore(lease);
        let mut lease = arena.open("b", 50, 1000).unwrap();
        // Another usage, or a block more than twice the request, is not reused.
        arena.buffer(&mut lease, "x", 100, READ);
        arena.buffer(&mut lease, "x", 49, STORAGE);
        assert_eq!((lease.counts().allocations, lease.counts().reuses), (2, 0));
        arena.buffer(&mut lease, "x", 50, STORAGE);
        assert_eq!((lease.counts().allocations, lease.counts().reuses), (2, 1));
        assert_eq!(lease.requested, 199);
        arena.restore(lease);
        assert_eq!(arena.retained(), 249);
        let report = arena.report();
        assert_eq!(report.leased, 0);
        assert!(report.free.iter().all(|entry| entry.owner == "b"));
        assert_eq!(
            report.marks,
            [
                (
                    "a",
                    Mark {
                        declared: 100,
                        used: 100
                    }
                ),
                (
                    "b",
                    Mark {
                        declared: 50,
                        used: 199
                    }
                )
            ]
        );
    }

    #[test]
    fn reuse_never_takes_a_sparse_mosaic_but_eviction_may() {
        let (mut arena, _) = arena();
        let mut lease = arena.open("a", 0, 1000).unwrap();
        let parked = arena.buffer(&mut lease, "x", 100, STORAGE);
        let tag = Tag {
            frame: 1,
            stage: Stage::SparseMosaic,
            bytes: 100,
        };
        assert!(arena.park(lease, &parked, tag).1);
        // A request it would fit gets a new block instead.
        let mut lease = arena.open("b", 0, 1000).unwrap();
        let taken = arena.buffer(&mut lease, "y", 100, STORAGE);
        assert_ne!(taken.0.id, parked.0.id);
        arena.restore(lease);
        let mut lease = arena.open("c", 0, 1000).unwrap();
        assert_eq!(
            arena.claim(&mut lease, tag, STORAGE).map(|b| b.0.id),
            Some(parked.0.id)
        );
        arena.park(lease, &parked, tag);
        // Under pressure it is evicted like any free block.
        arena.evict_to(0);
        let mut lease = arena.open("d", 0, 1000).unwrap();
        assert!(arena.claim(&mut lease, tag, STORAGE).is_none());
    }

    #[test]
    fn a_trim_takes_idle_blocks_and_parked_ones_only_once_unneeded() {
        let (mut arena, _) = arena();
        let mut lease = arena.open("a", 0, 1000).unwrap();
        let parked = arena.buffer(&mut lease, "x", 100, STORAGE);
        arena.buffer(&mut lease, "y", 50, STORAGE);
        let tag = Tag {
            frame: 1,
            stage: Stage::SparseRgb,
            bytes: 100,
        };
        let frame = Arc::new(());
        arena.need(1, Arc::downgrade(&frame));
        assert!(arena.park(lease, &parked, tag).1);
        arena.trim_to(0);
        assert_eq!(free_ids(&arena), [parked.0.id]);
        // A develop that claims the block and parks it again keeps it needed.
        let mut lease = arena.open("b", 0, 1000).unwrap();
        assert!(arena.claim(&mut lease, tag, STORAGE).is_some());
        arena.park(lease, &parked, tag);
        arena.trim_to(0);
        assert_eq!(free_ids(&arena), [parked.0.id]);
        drop(frame);
        arena.trim_to(100);
        assert_eq!(free_ids(&arena), [parked.0.id]);
        arena.trim_to(0);
        assert!(arena.free.is_empty() && arena.needed.is_empty());
    }

    #[test]
    fn reuse_takes_an_untagged_block_before_a_smaller_tagged_one() {
        let (mut arena, _) = arena();
        let mut lease = arena.open("a", 0, 1000).unwrap();
        let parked = arena.buffer(&mut lease, "x", 100, STORAGE);
        let tag = Tag {
            frame: 1,
            stage: Stage::Mosaic,
            bytes: 100,
        };
        assert!(arena.park(lease, &parked, tag).1);
        let mut lease = arena.open("b", 0, 1000).unwrap();
        let spare = arena.buffer(&mut lease, "y", 150, STORAGE);
        arena.restore(lease);
        let mut lease = arena.open("c", 0, 1000).unwrap();
        let taken = arena.buffer(&mut lease, "z", 100, STORAGE);
        assert_eq!(taken.0.id, spare.0.id);
        assert_eq!(
            arena.claim(&mut lease, tag, STORAGE).map(|b| b.0.id),
            Some(parked.0.id)
        );
    }

    #[test]
    fn admission_evicts_the_longest_released_first() {
        let (mut arena, _) = arena();
        // Sizes no block of another can serve.
        for (owner, bytes) in [("a", 30), ("b", 12), ("c", 5)] {
            let mut lease = arena.open(owner, bytes, 1000).unwrap();
            arena.buffer(&mut lease, "x", bytes, STORAGE);
            arena.restore(lease);
        }
        let lease = arena.open("d", 50, 85).unwrap();
        // Evicting "a" alone makes room: 12 + 5 + 50 fits 85.
        let owners: Vec<_> = arena.report().free.iter().map(|e| e.owner).collect();
        assert_eq!(owners, ["b", "c"]);
        drop(lease);
        assert!(matches!(
            arena.open("e", 90, 85),
            Err(AdmissionError(90, 85))
        ));
        assert_eq!(arena.free_bytes(), 17);
    }

    #[test]
    fn a_lease_drops_the_blocks_its_owner_outgrew() {
        let (mut arena, _) = arena();
        let mut small = arena.open("a", 30, 1000).unwrap();
        arena.buffer(&mut small, "x", 10, STORAGE);
        arena.buffer(&mut small, "y", 20, READ);
        arena.restore(small);
        let mut other = arena.open("b", 4, 1000).unwrap();
        arena.buffer(&mut other, "x", 4, STORAGE);
        arena.restore(other);
        let mut large = arena.open("a", 40, 1000).unwrap();
        arena.buffer(&mut large, "x", 40, STORAGE);
        arena.restore(large);
        // The owner's smaller block of the grown usage goes; its other usage
        // and other owners' blocks stay.
        let free: Vec<_> = arena
            .report()
            .free
            .iter()
            .map(|e| (e.owner, e.bytes))
            .collect();
        assert_eq!(free, [("a", 20), ("b", 4), ("a", 40)]);
    }

    #[test]
    fn failed_and_stale_leases_are_not_kept() {
        let (mut arena, live) = arena();
        let mut failed = arena.open("a", 10, 100).unwrap();
        assert_eq!(arena.leased_bytes(), 10);
        arena.buffer(&mut failed, "x", 4, STORAGE);
        assert_eq!(arena.leased_bytes(), 10);
        arena.buffer(&mut failed, "y", 8, STORAGE);
        assert_eq!(arena.leased_bytes(), 12);
        drop(failed);
        assert_eq!((arena.retained(), live.borrow().len()), (0, 0));
        let mut stale = arena.open("a", 10, 100).unwrap();
        arena.buffer(&mut stale, "x", 10, STORAGE);
        arena.discard();
        arena.restore(stale);
        assert_eq!((arena.retained(), live.borrow().len()), (0, 0));
    }
}
