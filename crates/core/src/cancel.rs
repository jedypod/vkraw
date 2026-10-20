//! Cooperative cancellation inside long CPU development. A develop installs
//! its request's flag on the thread running it; iterative algorithms poll it
//! between iterations, so a superseded request stops within one iteration
//! instead of finishing the frame.
use std::{
    cell::RefCell,
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
};

thread_local! {
    static FLAG: RefCell<Option<Arc<AtomicBool>>> = const { RefCell::new(None) };
}
/// Run `f` with `flag` as this thread's cancellation. Scopes nest: a pool
/// thread that runs another frame's job while it waits restores the outer
/// flag when that job returns.
pub(crate) fn scope<T>(flag: &Arc<AtomicBool>, f: impl FnOnce() -> T) -> T {
    struct Restore(Option<Arc<AtomicBool>>);
    impl Drop for Restore {
        fn drop(&mut self) {
            FLAG.with(|c| *c.borrow_mut() = self.0.take());
        }
    }
    let _restore = Restore(FLAG.with(|c| c.replace(Some(flag.clone()))));
    f()
}
/// Fails with "cancelled" once the current scope's flag is set; outside a
/// scope it never fails.
pub(crate) fn check() -> anyhow::Result<()> {
    let cancelled = FLAG.with(|c| {
        c.borrow()
            .as_ref()
            .is_some_and(|f| f.load(Ordering::Relaxed))
    });
    anyhow::ensure!(!cancelled, "cancelled");
    Ok(())
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn scopes_nest_and_restore() {
        let outer = Arc::new(AtomicBool::new(false));
        let inner = Arc::new(AtomicBool::new(true));
        assert!(check().is_ok());
        scope(&outer, || {
            assert!(scope(&inner, check).is_err());
            assert!(check().is_ok());
            outer.store(true, Ordering::Relaxed);
            assert!(check().is_err());
        });
        assert!(check().is_ok());
    }
}
