//! Saving and restoring the simulation, for rollback and replays.

use crate::{Error, World, sys::*, world::Recheck};
use std::{
    collections::HashMap,
    ffi::c_void,
    fmt, ptr, slice,
    sync::atomic::{AtomicU64, Ordering},
};

/// The state of a world that changes as it steps, such as poses, velocities and contacts. Reuse one
/// to keep its memory.
pub struct WorldState {
    buffer: Buffer,
    structure: Option<u64>,
    retired: HashMap<u32, u8>,
    recheck: Recheck,
    filter_version: u64,
    // The shapes of the characters, which can change as they crouch.
    shapes: Vec<crate::Shape>,
}

/// Stands in for Jolt's recorder, which frees its memory each time it is cleared.
#[derive(Default)]
struct Buffer {
    bytes: Vec<u8>,
    position: usize,
    failed: bool,
}

impl Buffer {
    /// The recorder refers to the buffer, so nothing else can use it until the recorder is dropped.
    fn recorder(&mut self) -> Owned<StateRecorder> {
        unsafe extern "C" fn read(data: *mut c_void, out: *mut c_void, count: u64) {
            // SAFETY: Jolt passes the buffer from `recorder` and room for this many bytes.
            unsafe {
                let buffer = &mut *data.cast::<Buffer>();
                let count = count as usize;
                let rest = &buffer.bytes[buffer.position..];
                if count <= rest.len() {
                    ptr::copy_nonoverlapping(rest.as_ptr(), out.cast(), count);
                    buffer.position += count;
                } else {
                    buffer.failed = true;
                }
            }
        }
        unsafe extern "C" fn write(data: *mut c_void, bytes: *const c_void, count: u64) {
            // SAFETY: Jolt passes the buffer from `recorder` and this many bytes, which can be none.
            unsafe {
                if count > 0 {
                    let bytes = slice::from_raw_parts(bytes.cast(), count as usize);
                    (*data.cast::<Buffer>()).bytes.extend_from_slice(bytes);
                }
            }
        }
        unsafe extern "C" fn failed(data: *mut c_void) -> bool {
            // SAFETY: Jolt passes the buffer from `recorder`.
            unsafe { (*data.cast::<Buffer>()).failed }
        }
        self.position = 0;
        self.failed = false;
        // SAFETY: `WorldState::new` registered Jolt's allocator. The callers drop the recorder
        // before they use the buffer again.
        unsafe {
            StateRecorder_from_callbacks(
                ptr::from_mut(self).cast(),
                &StateRecorderCallbacks {
                    ReadBytes: read,
                    IsEOF: failed,
                    IsFailed: failed,
                    WriteBytes: write,
                },
            )
        }
    }
}

impl fmt::Debug for WorldState {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("WorldState")
            .field("saved", &self.structure.is_some())
            .finish_non_exhaustive()
    }
}

impl Default for WorldState {
    fn default() -> Self {
        Self::new()
    }
}

impl WorldState {
    /// Creates an empty buffer for [`World::save_state`].
    pub fn new() -> Self {
        crate::initialize();
        Self {
            buffer: Buffer::default(),
            structure: None,
            retired: HashMap::new(),
            recheck: Recheck::None,
            filter_version: 0,
            shapes: Vec::new(),
        }
    }
}

/// Identifies what a saved state refers to. No two worlds ever have the same.
pub(crate) struct Structure(AtomicU64);

impl Structure {
    pub(crate) fn new() -> Self {
        Self(AtomicU64::new(Self::next()))
    }

    fn next() -> u64 {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        NEXT.fetch_add(1, Ordering::Relaxed)
    }
}

impl World {
    /// Call this after adding, removing or replacing anything that a saved state refers to.
    pub(crate) fn structure_changed(&self) {
        self.structure.0.store(Structure::next(), Ordering::Relaxed);
    }

    /// Saves everything that [`World::step`] and character updates change. This replaces what the
    /// buffer held.
    ///
    /// It also includes the shapes of characters, but not other settings such as friction and masses,
    /// or any [`crate::CpuHair`]. Jolt doesn't save the error that [`crate::Lean::integration`]
    /// collects.
    pub fn save_state(&mut self, state: &mut WorldState) {
        // Jolt doesn't save which bodies it marked, so test all pairs, now and after a restore.
        if self.recheck == Recheck::Marked {
            self.recheck = Recheck::All;
        }
        state.recheck = self.recheck;
        state.filter_version = self.filter_version;
        state.shapes.clear();
        let shapes = self.characters.iter().map(|entry| entry.shape.clone());
        state.shapes.extend(shapes);
        state.buffer.bytes.clear();
        let recorder = state.buffer.recorder();
        // SAFETY: Both are live and borrowed exclusively. No filter means everything.
        unsafe {
            let recorder = recorder.as_ptr();
            PhysicsSystem_SaveState(
                self.as_raw(),
                recorder,
                EStateRecorderState::All,
                ptr::null(),
            );
            for entry in self.characters.iter() {
                CharacterVirtual_SaveState(entry.character.as_ptr(), recorder);
            }
        }
        state.structure = Some(self.structure.0.load(Ordering::Relaxed));
        state.retired.clone_from(&self.retired);
    }

    /// Returns to a state that this world saved. A state can be restored any number of times.
    ///
    /// Fails without changing the world if bodies, joints, vehicles or characters were added or
    /// removed since, or if a body got another shape or type of motion, or became a sensor or solid.
    pub fn restore_state(&mut self, state: &mut WorldState) -> Result<(), Error> {
        if state.structure != Some(self.structure.0.load(Ordering::Relaxed)) {
            return Err(Error::InvalidState);
        }
        let recorder = state.buffer.recorder();
        // SAFETY: Both are live and borrowed exclusively. The world still has the same bodies,
        // constraints and characters, in the same order.
        unsafe {
            let recorder = recorder.as_ptr();
            assert!(
                PhysicsSystem_RestoreState(self.as_raw(), recorder, ptr::null()),
                "Jolt rejected its own state"
            );
            let allocator = self.allocator.as_ptr();
            for (entry, shape) in self.characters.iter_mut().zip(&state.shapes) {
                entry.set_shape(shape, f32::MAX, allocator);
                CharacterVirtual_RestoreState(entry.character.as_ptr(), recorder);
            }
        }
        // The restored contacts can refer to any current body, and to those removed before the
        // state was saved.
        self.epoch = self.epoch.wrapping_add(1);
        self.retired.clone_from(&state.retired);
        // Another filter decided on the restored contacts if it changed since.
        self.recheck = if state.filter_version == self.filter_version {
            state.recheck
        } else {
            Recheck::All
        };
        Ok(())
    }
}
