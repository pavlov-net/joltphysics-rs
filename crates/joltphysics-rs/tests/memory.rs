//! Jolt's use of Rust's allocator.

mod common;

use common::run;
use jolt::{Error, Motion, Shape, World};
use std::{
    alloc::{GlobalAlloc, Layout, System},
    sync::atomic::{AtomicIsize, Ordering},
};

/// Counts the bytes in use.
struct Counting;

static BYTES: AtomicIsize = AtomicIsize::new(0);

// SAFETY: This passes every call on to the system's allocator.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        BYTES.fetch_add(layout.size() as isize, Ordering::Relaxed);
        // SAFETY: The caller supplies a valid layout.
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, block: *mut u8, layout: Layout) {
        BYTES.fetch_sub(layout.size() as isize, Ordering::Relaxed);
        // SAFETY: The caller supplies the block's layout.
        unsafe { System.dealloc(block, layout) }
    }
}

#[global_allocator]
static ALLOCATOR: Counting = Counting;

// Another test in this process would change the count.
#[test]
fn jolt_allocates_and_frees_through_the_global_allocator() -> Result<(), Error> {
    let bytes = || BYTES.load(Ordering::Relaxed);
    let simulate = || {
        // Building a mesh resizes arrays, and a world has blocks with larger alignments.
        let vertices: Vec<_> = (0..64_u8)
            .map(|i| [f32::from(i % 8), 0., f32::from(i / 8)])
            .collect();
        let triangles: Vec<_> = (0..49)
            .map(|i| i / 7 * 8 + i % 7)
            .flat_map(|i| [[i, i + 8, i + 1], [i + 1, i + 8, i + 9]])
            .collect();
        let floor = Shape::mesh(&vertices, &triangles)?;
        let mut world = World::new();
        world.add_body(&floor, jolt::BodySettings::new([0.; 3], Motion::Static))?;
        for i in 0..40_u8 {
            let height = jolt::Real::from(i) * 0.6 + 1.;
            world.add_box([3.5, height, 3.5], [0.25; 3], Motion::Dynamic)?;
        }
        run(&mut world, 30)?;
        Ok::<_, Error>(world.body_count() as isize)
    };

    // The first use keeps the registry of types.
    simulate()?;
    let before = bytes();
    let field = Shape::height_field(&vec![0.; 128 * 128], 128, [0.; 3], [1.; 3])?;
    // Jolt stores at least a byte for each sample.
    assert!(bytes() - before > 128 * 128);
    drop(field);
    assert_eq!(simulate()?, 41);
    assert_eq!(bytes(), before);
    Ok(())
}
