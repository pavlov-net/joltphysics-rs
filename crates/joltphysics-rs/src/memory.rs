//! Makes Jolt allocate through Rust's global allocator.

use crate::sys;
use std::{
    alloc::{Layout, alloc, dealloc, handle_alloc_error, realloc},
    ffi::c_void,
};

/// What `malloc` promises on 64-bit platforms, and what Jolt expects without asking.
const ALIGN: usize = 16;

/// The layout of an allocation. Rust needs it again to free the block, so it is kept in front of it.
#[repr(C, align(16))]
struct Header(Layout);

const _: () = assert!(size_of::<Header>() == ALIGN);

/// The layout of an allocation with the header at the end of its first `align` bytes, and the block
/// after them.
fn layout(size: usize, align: usize) -> Layout {
    size.checked_add(align)
        .and_then(|size| Layout::from_size_align(size, align).ok())
        .expect("allocation is too large")
}

unsafe fn allocate(size: usize, align: usize) -> *mut c_void {
    let layout = layout(size, align);
    // SAFETY: The alignment is at least that of the header, which ends where the block starts.
    unsafe {
        let start = alloc(layout);
        if start.is_null() {
            handle_alloc_error(layout);
        }
        let block = start.add(align);
        block.cast::<Header>().sub(1).write(Header(layout));
        block.cast()
    }
}

unsafe extern "C" fn malloc(size: u64) -> *mut c_void {
    // SAFETY: Any size and alignment work.
    unsafe { allocate(size as usize, ALIGN) }
}

unsafe extern "C" fn aligned_malloc(size: u64, align: u64) -> *mut c_void {
    // SAFETY: As above.
    unsafe { allocate(size as usize, (align as usize).max(ALIGN)) }
}

/// Jolt only calls this for blocks from `malloc`.
unsafe extern "C" fn resize(block: *mut c_void, _: u64, size: u64) -> *mut c_void {
    if block.is_null() {
        // SAFETY: Any size works.
        return unsafe { malloc(size) };
    }
    let new = layout(size as usize, ALIGN);
    // SAFETY: `malloc` made the block, and wrote its header. Both layouts have the same alignment.
    unsafe {
        let header = block.cast::<Header>().sub(1);
        let start = realloc(header.cast(), (*header).0, new.size());
        if start.is_null() {
            handle_alloc_error(new);
        }
        start.cast::<Header>().write(Header(new));
        start.add(ALIGN).cast()
    }
}

unsafe extern "C" fn free(block: *mut c_void) {
    if block.is_null() {
        return;
    }
    // SAFETY: `allocate` made the block, and wrote its header.
    unsafe {
        let Header(layout) = block.cast::<Header>().sub(1).read();
        dealloc(block.cast::<u8>().sub(layout.align()), layout);
    }
}

/// Call this once, before Jolt allocates anything.
pub(crate) unsafe fn register() {
    // SAFETY: These functions match each other. The caller makes sure that Jolt doesn't hold memory
    // from others.
    unsafe {
        sys::JPH_set_Allocate(Some(malloc));
        sys::JPH_set_Reallocate(Some(resize));
        sys::JPH_set_Free(Some(free));
        sys::JPH_set_AlignedAllocate(Some(aligned_malloc));
        sys::JPH_set_AlignedFree(Some(free));
    }
}
