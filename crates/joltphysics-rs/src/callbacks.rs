//! What the callbacks that Jolt makes on several threads have in common.

use crate::{World, sys, world::Recheck};
use std::{
    any::Any,
    ffi::c_void,
    mem,
    panic::{AssertUnwindSafe, catch_unwind, resume_unwind},
    sync::{
        Arc, Mutex, MutexGuard, PoisonError,
        atomic::{AtomicBool, Ordering},
    },
};

/// Carries panics out of the callbacks of a world. Threads can panic before they see each other's
/// failure.
#[derive(Default)]
pub(crate) struct Panics {
    any: AtomicBool,
    payloads: Mutex<Vec<Box<dyn Any + Send>>>,
}

impl Panics {
    /// Runs a callback. Returns None if it panics, or if an earlier one did.
    pub(crate) fn catch<T>(&self, callback: impl FnOnce() -> T) -> Option<T> {
        if self.any.load(Ordering::Relaxed) {
            return None;
        }
        match catch_unwind(AssertUnwindSafe(callback)) {
            Ok(result) => Some(result),
            Err(payload) => {
                lock(&self.payloads).push(payload);
                self.any.store(true, Ordering::Relaxed);
                None
            }
        }
    }

    /// Runs a callback about two bodies, which can use other worlds.
    ///
    /// # Safety
    /// The caller must hold an exclusive borrow of the world that makes the callback.
    pub(crate) unsafe fn catch_contact<T>(&self, callback: impl FnOnce() -> T) -> Option<T> {
        // SAFETY: The caller borrows the world.
        self.catch(|| unsafe { sys::with_contact_access(callback) })
    }

    /// Takes the first panic, once Jolt no longer uses the callbacks.
    fn take(&self) -> Option<Box<dyn Any + Send>> {
        self.any.store(false, Ordering::Relaxed);
        mem::take(&mut *lock(&self.payloads)).into_iter().next()
    }
}

/// Releases the object that a native object refers to.
pub(crate) unsafe extern "C" fn release<T>(data: *mut c_void) {
    // SAFETY: The native object owned this reference, and Jolt has destroyed it.
    drop(unsafe { Arc::from_raw(data.cast_const().cast::<T>()) });
}

impl World {
    /// Resumes the first panic of a step. The step accepted every pair after it, so the next one
    /// asks the filter again.
    pub(crate) fn resume_panic(&mut self) {
        if let Some(payload) = self.panics.take() {
            self.recheck = Recheck::All;
            resume_unwind(payload);
        }
    }
}

/// Locks a mutex, even if a panic in a callback of the application has poisoned it.
pub(crate) fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

/// Shares the object that the user data of a callback points to.
///
/// # Safety
/// The user data must come from an `Arc` of this type, which is still alive.
pub(crate) unsafe fn share<T>(data: *mut c_void) -> Arc<T> {
    let object = data.cast_const().cast::<T>();
    // SAFETY: The caller passes the pointer of a live `Arc`.
    unsafe {
        Arc::increment_strong_count(object);
        Arc::from_raw(object)
    }
}
