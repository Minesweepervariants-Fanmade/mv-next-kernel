//! Process-local guard serializing `libclingo` calls across test threads.
use std::sync::{Mutex, MutexGuard, PoisonError};

static CLINGO_LOCK: Mutex<()> = Mutex::new(());

pub(super) fn lock() -> MutexGuard<'static, ()> {
    CLINGO_LOCK.lock().unwrap_or_else(PoisonError::into_inner)
}
