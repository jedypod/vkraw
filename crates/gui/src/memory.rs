//! When freed memory goes back to the system.
//!
//! A develop frees gigabytes of frame buffers. mimalloc returns freed
//! memory to the kernel after a delay (one second by default), on whichever
//! thread next allocates, and the next develop faults the same pages in
//! again. Returning that much stalls the thread that does it, and others
//! that map or fault memory meanwhile, for hundreds of milliseconds: when
//! it was the window's thread, the window stopped while frames developed.
//!
//! So nothing is returned while frames are being processed, and one thread
//! of its own returns everything that is free once processing has been
//! idle for [`IDLE`].
#![allow(unsafe_code)]
use std::{
    ffi::{c_int, c_long},
    sync::atomic::{AtomicBool, Ordering},
    time::{Duration, Instant},
};

unsafe extern "C" {
    fn mi_option_get(option: c_int) -> c_long;
    fn mi_option_set(option: c_int, value: c_long);
    fn mi_collect(force: bool);
}
/// `mi_option_purge_delay` in mimalloc 3's `mi_option_t`, which the pinned
/// `libmimalloc-sys` builds but does not name.
const PURGE_DELAY: c_int = 15;
/// mimalloc's default purge delay in milliseconds: tells that
/// [`PURGE_DELAY`] still names that option.
const DEFAULT_DELAY: c_long = 1000;
/// A delay no session reaches, in milliseconds (within 32-bit `c_long` on
/// Windows, which caps at ~24.8 days). A negative delay would also turn off
/// the purge the memory thread forces.
const NEVER: c_long = 7 * 24 * 60 * 60 * 1000;
/// How long processing must have been idle before freed memory is returned.
const IDLE: Duration = Duration::from_secs(10);

/// Set whenever frames are being processed; the memory thread clears it.
static PROCESSING: AtomicBool = AtomicBool::new(false);

/// Keep freed memory until processing is idle. Call once at startup.
pub fn retain_while_busy() {
    // SAFETY: mimalloc's option functions are thread safe and take plain
    // integers.
    let known = unsafe { mi_option_get(PURGE_DELAY) } == DEFAULT_DELAY;
    if !known {
        // A delay chosen through MIMALLOC_PURGE_DELAY, or another mimalloc
        // whose options are numbered differently: leave it alone.
        return;
    }
    // SAFETY: as above, and the option was just seen to be the purge delay.
    unsafe { mi_option_set(PURGE_DELAY, NEVER) };
    std::thread::Builder::new()
        .name("vkraw-memory".into())
        .spawn(|| {
            // When processing was last seen, until its memory is returned.
            let mut processed = None;
            loop {
                std::thread::sleep(Duration::from_secs(1));
                if PROCESSING.swap(false, Ordering::Relaxed) {
                    processed = Some(Instant::now());
                } else if processed.is_some_and(|at: Instant| at.elapsed() >= IDLE) {
                    processed = None;
                    release();
                }
            }
        })
        .expect("spawn memory thread");
}
/// Note that frames are being processed: freed memory stays until
/// processing has been idle for [`IDLE`].
pub fn processing() {
    PROCESSING.store(true, Ordering::Relaxed);
}
/// Return every free block to the system, on the calling thread.
fn release() {
    // SAFETY: `mi_collect` may be called from any thread at any time.
    unsafe { mi_collect(true) };
}

#[cfg(all(test, target_os = "linux"))]
mod tests {
    use super::*;

    fn resident() -> usize {
        let statm = std::fs::read_to_string("/proc/self/statm").unwrap();
        statm.split(' ').nth(1).unwrap().parse::<usize>().unwrap() * 4096
    }
    /// A freed frame-sized buffer stays resident, whatever time passes,
    /// until the release returns it.
    #[test]
    fn freed_memory_stays_until_released() {
        const BYTES: usize = 1 << 30;
        // SAFETY: as in `retain_while_busy`.
        assert_eq!(
            unsafe { mi_option_get(PURGE_DELAY) },
            DEFAULT_DELAY,
            "option {PURGE_DELAY} is not mimalloc's purge delay"
        );
        retain_while_busy();
        // Other tests share the process, so each reading is compared with
        // the one just before it.
        let before = resident();
        let buffer = vec![1u8; BYTES];
        std::hint::black_box(&buffer);
        let held = resident();
        assert!(held > before + BYTES / 2);
        drop(buffer);
        // Past mimalloc's own delay; an allocation gives it the chance to
        // purge.
        std::thread::sleep(Duration::from_millis(1500));
        drop(std::hint::black_box(vec![1u8; 1 << 20]));
        let freed = resident();
        assert!(
            freed + BYTES / 2 > held,
            "the freed buffer was returned without a release"
        );
        release();
        assert!(
            resident() + BYTES / 2 < freed,
            "the release returned nothing"
        );
    }
}
