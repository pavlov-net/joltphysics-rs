//! Generated Jolt C++ bindings. See the workspace README for pointer ownership.
use std::ptr::NonNull;

// Generated names and documentation follow the C++ API.
#[allow(
    missing_docs,
    non_camel_case_types,
    non_snake_case,
    non_upper_case_globals,
    clippy::trivially_copy_pass_by_ref,
    clippy::type_complexity,
    clippy::undocumented_unsafe_blocks,
    clippy::upper_case_acronyms,
    rustdoc::bare_urls,
    rustdoc::broken_intra_doc_links,
    rustdoc::invalid_html_tags
)]
mod bindings {
    use super::{Delete, Owned, Upcast};
    include!(concat!(env!("OUT_DIR"), "/bindings.rs"));
}
pub use bindings::*;

/// C++ destruction policy generated for a concrete type.
///
/// # Safety
/// The implementation must release exactly the ownership produced by a generated constructor.
pub unsafe trait Delete {
    /// # Safety
    /// Pass one live owned pointer, with no outstanding borrows.
    unsafe fn delete(ptr: *mut Self);
}

/// A class that can be released through a pointer to a base.
///
/// # Safety
/// Deleting the base must do the same as deleting the class.
pub unsafe trait Upcast<Base: Delete>: Delete {
    /// # Safety
    /// Pass a live object.
    unsafe fn upcast(ptr: *mut Self) -> *mut Base;
}

/// Owns one native object, or one reference to it, and releases it when dropped.
#[repr(transparent)]
pub struct Owned<T: Delete>(NonNull<T>);

impl<T: Delete> Owned<T> {
    /// # Safety
    /// Transfer one live object or reference that nothing else releases. References,
    /// array elements and raw pointers returned by C++ methods are borrowed by default.
    /// Keep all resources borrowed by the native object live until it is dropped.
    pub unsafe fn from_raw(ptr: *mut T) -> Self {
        Self(NonNull::new(ptr).expect("null owned Jolt object"))
    }

    /// Borrows the object until this owner is dropped.
    pub fn as_ptr(&self) -> *mut T {
        self.0.as_ptr()
    }

    /// Owns the object as one of its bases.
    pub fn upcast<Base: Delete>(self) -> Owned<Base>
    where
        T: Upcast<Base>,
    {
        // SAFETY: The object is live, and the trait promises that its base releases it.
        unsafe { Owned::from_raw(T::upcast(self.into_raw())) }
    }

    /// Releases ownership without destroying the object.
    pub fn into_raw(self) -> *mut T {
        std::mem::ManuallyDrop::new(self).as_ptr()
    }
}

impl<T: Delete> Drop for Owned<T> {
    fn drop(&mut self) {
        // SAFETY: `from_raw` received ownership of this object, and only this releases it.
        unsafe { T::delete(self.as_ptr()) }
    }
}

/// Runs a contact callback with independent access to other physics systems.
///
/// # Safety
/// The caller must exclusively own the updating system. The callback must
/// follow Jolt's access rules for that system and its bodies.
#[inline]
pub unsafe fn with_contact_access<R>(callback: impl FnOnce() -> R) -> R {
    // Jolt tracks job permissions per thread, even across unrelated worlds.
    #[cfg(feature = "asserts")]
    let _access = {
        unsafe extern "C" {
            fn jph_swap_contact_access(
                position: *mut BodyAccess_EAccess,
                velocity: *mut BodyAccess_EAccess,
                activate: *mut bool,
                deactivate: *mut bool,
            );
        }
        struct Access {
            position: BodyAccess_EAccess,
            velocity: BodyAccess_EAccess,
            activate: bool,
            deactivate: bool,
        }
        impl Access {
            fn swap(&mut self) {
                // SAFETY: The pointers refer to separate fields that outlive the call.
                unsafe {
                    jph_swap_contact_access(
                        &raw mut self.position,
                        &raw mut self.velocity,
                        &raw mut self.activate,
                        &raw mut self.deactivate,
                    );
                }
            }
        }
        impl Drop for Access {
            fn drop(&mut self) {
                self.swap();
            }
        }
        let mut access = Access {
            position: BodyAccess_EAccess::ReadWrite,
            velocity: BodyAccess_EAccess::ReadWrite,
            activate: false,
            deactivate: false,
        };
        access.swap();
        access
    };
    callback()
}
