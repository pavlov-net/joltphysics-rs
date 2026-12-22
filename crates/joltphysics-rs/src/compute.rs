//! Runs Jolt's compute shaders on a device that the application owns.
//!
//! Jolt works with objects that only keep its data and take notes. The application's device creates
//! the real shaders and buffers after Jolt has returned, so its errors and panics don't have to
//! cross native code.

use crate::{
    callbacks::{lock, share},
    sys::*,
};
use std::{
    ffi::{CStr, c_char, c_void},
    mem, slice,
    sync::{Arc, Mutex, MutexGuard},
};

/// Creates shaders and buffers on your GPU, for [`GpuHair`](crate::GpuHair).
///
/// It is only borrowed during a call, so it can be a short-lived view of your renderer.
pub trait ComputeDevice {
    /// A shader that is ready to run.
    type Shader;
    /// A buffer, or a range of one.
    type Buffer;
    /// Why the device couldn't create something.
    type Error;

    /// Loads a shader. Its HLSL source is `{name}.hlsl`, with the entry point `main` and this many
    /// threads in a group. Your build script finds the directory of the sources in the environment
    /// variable `DEP_JOLT_RS_SHADERS`.
    fn create_shader(
        &mut self,
        name: &str,
        group_size: [u32; 3],
    ) -> Result<Self::Shader, Self::Error>;

    /// Creates a buffer. Dispatches that still run can use a buffer that is dropped, so delay its
    /// destruction until they finish.
    fn create_buffer(&mut self, buffer: BufferInfo<'_>) -> Result<Self::Buffer, Self::Error>;
}

/// How long a buffer lives, and what its shaders do with it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum BufferUsage {
    /// A constant buffer. Every step replaces it with a new buffer.
    Constants,
    /// A structured buffer that shaders read. Steps replace it with a new buffer.
    Transient,
    /// A structured buffer that shaders read. It never changes.
    Static,
    /// A structured buffer that shaders read and write.
    Writable,
}

impl From<BufferUsage> for ComputeBuffer_EType {
    fn from(usage: BufferUsage) -> Self {
        match usage {
            BufferUsage::Constants => Self::ConstantBuffer,
            BufferUsage::Transient => Self::UploadBuffer,
            BufferUsage::Static => Self::Buffer,
            BufferUsage::Writable => Self::RWBuffer,
        }
    }
}

/// Describes a buffer to create.
#[derive(Debug, Clone, Copy)]
pub struct BufferInfo<'a> {
    /// How long the buffer lives, and what its shaders do with it.
    pub usage: BufferUsage,
    /// Size in bytes.
    pub size: usize,
    /// Size of an element in bytes.
    pub stride: usize,
    /// The contents. None if they don't matter, because a shader writes them before another reads
    /// them.
    pub data: Option<&'a [u8]>,
}

/// How a dispatch uses a buffer.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Access {
    /// Reads it as a constant buffer.
    Constants,
    /// Reads it as a structured buffer.
    Read,
    /// Reads and writes it as a structured buffer.
    ReadWrite,
}

/// A buffer that a dispatch uses.
#[derive(Debug)]
pub struct Binding<B> {
    /// The name of the buffer in the shader's source.
    pub name: &'static str,
    /// The buffer.
    pub buffer: Arc<B>,
    /// What the shader does with it.
    pub access: Access,
}

/// A shader to run. A dispatch has to see everything that earlier dispatches of the same step and
/// earlier steps wrote to its buffers.
#[derive(Debug)]
pub struct Dispatch<S, B> {
    /// The shader.
    pub shader: Arc<S>,
    /// Every buffer that this dispatch uses. Other buffers of the shader can stay unbound.
    pub bindings: Vec<Binding<B>>,
    /// Number of thread groups.
    pub groups: [u32; 3],
}

/// Jolt writes to buffers through pointers to its SIMD types.
#[derive(Clone, Copy)]
#[repr(C, align(16))]
struct Lane([u8; 16]);

/// What a native `ComputeBuffer` stands for.
struct Buffer<B> {
    usage: BufferUsage,
    size: usize,
    stride: usize,
    state: Mutex<BufferState<B>>,
}

struct BufferState<B> {
    /// What to create the device's buffer from. Empty if a shader writes the contents, and once
    /// the device has a buffer that never gets new contents.
    data: Vec<Lane>,
    /// None until the device created it, and after Jolt changed the contents.
    created: Option<Arc<B>>,
}

impl<B> Buffer<B> {
    fn create<D: ComputeDevice<Buffer = B>>(&self, device: &mut D) -> Result<Arc<B>, D::Error> {
        let state = &mut *lock(&self.state);
        if let Some(buffer) = &state.created {
            return Ok(Arc::clone(buffer));
        }
        let data = (!state.data.is_empty()).then(|| {
            // SAFETY: The lanes hold at least `size` initialized bytes.
            unsafe { slice::from_raw_parts(state.data.as_ptr().cast(), self.size) }
        });
        let buffer = Arc::new(device.create_buffer(BufferInfo {
            usage: self.usage,
            size: self.size,
            stride: self.stride,
            data,
        })?);
        state.created = Some(Arc::clone(&buffer));
        if matches!(self.usage, BufferUsage::Static | BufferUsage::Writable) {
            state.data = Vec::new();
        }
        Ok(buffer)
    }
}

/// What a native `ComputeShader` stands for.
struct Shader<S> {
    name: String,
    group_size: [u32; 3],
    created: Mutex<Option<Arc<S>>>,
}

impl<S> Shader<S> {
    fn create<D: ComputeDevice<Shader = S>>(&self, device: &mut D) -> Result<Arc<S>, D::Error> {
        let created = &mut *lock(&self.created);
        if let Some(shader) = created {
            return Ok(Arc::clone(shader));
        }
        let shader = Arc::new(device.create_shader(&self.name, self.group_size)?);
        Ok(Arc::clone(created.insert(shader)))
    }
}

/// What Jolt asked for during a call.
struct Notes<S, B> {
    shaders: Vec<Arc<Shader<S>>>,
    buffers: Vec<Arc<Buffer<B>>>,
    dispatches: Vec<Dispatch<Shader<S>, Buffer<B>>>,
}

/// Stands in for Jolt's compute system and queue.
pub(crate) struct Recorder<S, B> {
    // The callbacks of both refer to the notes.
    system: Owned<ComputeSystem>,
    queue: Owned<ComputeQueue>,
    notes: Arc<Mutex<Notes<S, B>>>,
}

impl<S, B> Recorder<S, B> {
    pub(crate) fn new() -> Self {
        crate::initialize();
        let notes = Arc::new(Mutex::new(Notes::<S, B> {
            shaders: Vec::new(),
            buffers: Vec::new(),
            dispatches: Vec::new(),
        }));
        let data = Arc::as_ptr(&notes).cast_mut().cast();
        // SAFETY: Jolt's allocator is registered. The notes outlive both objects.
        unsafe {
            Self {
                system: ComputeSystem_from_callbacks(
                    data,
                    &ComputeSystemCallbacks {
                        CreateComputeShader: create_shader::<S, B>,
                        CreateComputeBuffer: create_buffer::<S, B>,
                        CreateComputeQueue: create_queue,
                        Drop: None,
                    },
                ),
                queue: ComputeQueue_from_callbacks(
                    data,
                    &ComputeQueueCallbacks {
                        SetShader: set_shader::<S, B>,
                        SetConstantBuffer: set_constants::<S, B>,
                        SetBuffer: set_buffer::<S, B>,
                        SetRWBuffer: set_writable::<S, B>,
                        Dispatch: dispatch::<S, B>,
                        ScheduleReadback: schedule_readback,
                        Execute: execute,
                        Wait: execute,
                        Drop: None,
                    },
                ),
                notes,
            }
        }
    }

    pub(crate) fn system(&self) -> *mut ComputeSystem {
        self.system.as_ptr()
    }

    pub(crate) fn queue(&self) -> *mut ComputeQueue {
        self.queue.as_ptr()
    }

    /// Creates the shaders and lasting buffers that Jolt asked for since the last call.
    pub(crate) fn create<D>(&self, device: &mut D) -> Result<(), D::Error>
    where
        D: ComputeDevice<Shader = S, Buffer = B>,
    {
        let (shaders, buffers) = {
            let notes = &mut *lock(&self.notes);
            (mem::take(&mut notes.shaders), mem::take(&mut notes.buffers))
        };
        for shader in shaders {
            shader.create(device)?;
        }
        for buffer in buffers {
            if matches!(buffer.usage, BufferUsage::Static | BufferUsage::Writable) {
                buffer.create(device)?;
            }
        }
        Ok(())
    }

    /// Takes the dispatches that Jolt recorded since the last call.
    pub(crate) fn dispatches<D>(&self, device: &mut D) -> Result<Vec<Dispatch<S, B>>, D::Error>
    where
        D: ComputeDevice<Shader = S, Buffer = B>,
    {
        let recorded = mem::take(&mut lock(&self.notes).dispatches);
        self.create(device)?;
        recorded
            .into_iter()
            .map(|dispatch| {
                Ok(Dispatch {
                    shader: dispatch.shader.create(device)?,
                    bindings: dispatch
                        .bindings
                        .into_iter()
                        .map(|binding| {
                            Ok(Binding {
                                name: binding.name,
                                buffer: binding.buffer.create(device)?,
                                access: binding.access,
                            })
                        })
                        .collect::<Result<_, D::Error>>()?,
                    groups: dispatch.groups,
                })
            })
            .collect()
    }
}

/// Wraps a buffer of the application.
pub(crate) fn foreign_buffer<B>(buffer: Arc<B>) -> Owned<ComputeBuffer> {
    crate::initialize();
    let buffer = Arc::new(Buffer {
        usage: BufferUsage::Writable,
        size: 0,
        stride: 1,
        state: Mutex::new(BufferState {
            data: Vec::new(),
            created: Some(buffer),
        }),
    });
    // SAFETY: Jolt's allocator is registered.
    unsafe { wrap(buffer) }
}

/// Changes the elements of a buffer that the device hasn't created yet.
///
/// # Safety
/// The buffer must come from a recorder with this buffer type. Every bit pattern of `T` must be
/// valid.
pub(crate) unsafe fn edit<B, T: Copy>(
    buffer: *const Ref_ComputeBuffer,
    edit: impl FnOnce(&mut [T]),
) {
    // SAFETY: The caller passes a buffer of this type.
    let buffer = unsafe {
        share::<Buffer<B>>(ComputeBuffer_callback_data(Ref_ComputeBuffer_GetPtr(
            buffer,
        )))
    };
    let state = &mut *lock(&buffer.state);
    assert!(!state.data.is_empty() && align_of::<T>() <= align_of::<Lane>());
    // SAFETY: The lanes hold `size` initialized bytes at a sufficient alignment, and the caller
    // promises that they are valid elements.
    edit(unsafe {
        slice::from_raw_parts_mut(state.data.as_mut_ptr().cast(), buffer.size / size_of::<T>())
    });
}

/// The device's buffer that a native buffer stands for.
///
/// # Safety
/// The buffer must come from a recorder with this buffer type.
pub(crate) unsafe fn created<B>(buffer: *const ComputeBuffer) -> Option<Arc<B>> {
    // SAFETY: The caller passes a buffer of this type.
    let buffer = unsafe { share::<Buffer<B>>(ComputeBuffer_callback_data(buffer)) };
    let state = lock(&buffer.state);
    state.created.clone()
}

/// Releases the object that a native object refers to.
unsafe extern "C" fn release<T>(data: *mut c_void) {
    // SAFETY: The native object owned this reference, and Jolt has destroyed it.
    drop(unsafe { Arc::from_raw(data.cast_const().cast::<T>()) });
}

unsafe fn wrap<B>(buffer: Arc<Buffer<B>>) -> Owned<ComputeBuffer> {
    let (kind, count, stride) = (
        buffer.usage.into(),
        buffer.size / buffer.stride,
        buffer.stride,
    );
    // SAFETY: The caller registered Jolt's allocator. The native object owns the reference until
    // it calls `release`.
    unsafe {
        ComputeBuffer_from_callbacks(
            Arc::into_raw(buffer).cast_mut().cast(),
            &ComputeBufferCallbacks {
                CreateReadBackBuffer: create_readback_buffer,
                MapInternal: map::<B>,
                UnmapInternal: unmap,
                Drop: Some(release::<Buffer<B>>),
            },
            kind,
            count as u64,
            stride as u32,
        )
    }
}

/// Borrows the notes of a recorder.
///
/// # Safety
/// Pass the user data of a system or queue from [`Recorder::new`], within a callback.
unsafe fn notes<'a, S, B>(data: *mut c_void) -> MutexGuard<'a, Notes<S, B>> {
    // SAFETY: The recorder keeps the notes alive during a callback.
    lock(unsafe { &*data.cast_const().cast::<Mutex<Notes<S, B>>>() })
}

unsafe extern "C" fn create_shader<S, B>(
    data: *mut c_void,
    name: *const c_char,
    x: u32,
    y: u32,
    z: u32,
    result: *mut Result_Ref_ComputeShader,
) {
    // SAFETY: Jolt passes the notes, a string and an empty result. The native object owns the
    // reference until it calls `release`.
    unsafe {
        let shader = Arc::new(Shader {
            name: CStr::from_ptr(name).to_string_lossy().into_owned(),
            group_size: [x, y, z],
            created: Mutex::new(None),
        });
        notes::<S, B>(data).shaders.push(Arc::clone(&shader));
        let native = ComputeShader_from_callbacks(
            Arc::into_raw(shader).cast_mut().cast(),
            &ComputeShaderCallbacks {
                Drop: Some(release::<Shader<S>>),
            },
            x,
            y,
            z,
        );
        Result_Ref_ComputeShader_Set(result, native.as_ptr());
    }
}

unsafe extern "C" fn create_buffer<S, B>(
    data: *mut c_void,
    kind: ComputeBuffer_EType,
    count: u64,
    stride: u32,
    contents: *const c_void,
    result: *mut Result_Ref_ComputeBuffer,
) {
    let usage = match kind {
        ComputeBuffer_EType::ConstantBuffer => BufferUsage::Constants,
        ComputeBuffer_EType::UploadBuffer => BufferUsage::Transient,
        ComputeBuffer_EType::Buffer => BufferUsage::Static,
        _ => BufferUsage::Writable,
    };
    let stride = stride as usize;
    let size = count as usize * stride;
    let mut lanes = Vec::new();
    if usage != BufferUsage::Writable || !contents.is_null() {
        lanes.resize(size.div_ceil(size_of::<Lane>()), Lane([0; 16]));
    }
    // SAFETY: Jolt passes the notes, an empty result, and null or `count` elements of `stride`
    // bytes, for which the lanes have room.
    unsafe {
        if !contents.is_null() {
            contents
                .cast::<u8>()
                .copy_to_nonoverlapping(lanes.as_mut_ptr().cast(), size);
        }
        let buffer = Arc::new(Buffer {
            usage,
            size,
            stride,
            state: Mutex::new(BufferState {
                data: lanes,
                created: None,
            }),
        });
        notes::<S, B>(data).buffers.push(Arc::clone(&buffer));
        Result_Ref_ComputeBuffer_Set(result, wrap(buffer).as_ptr());
    }
}

unsafe extern "C" fn map<B>(data: *mut c_void, _: ComputeBuffer_EMode) -> *mut c_void {
    // SAFETY: Jolt passes on the data of the buffer.
    let buffer = unsafe { &*data.cast_const().cast::<Buffer<B>>() };
    let mut state = lock(&buffer.state);
    // Dispatches that are still running use the old buffer.
    state.created = None;
    state.data.as_mut_ptr().cast()
}

unsafe extern "C" fn unmap(_: *mut c_void) {}

unsafe extern "C" fn set_shader<S, B>(data: *mut c_void, shader: *const ComputeShader) {
    // SAFETY: Jolt passes the notes and a shader that `create_shader` made.
    unsafe {
        notes::<S, B>(data).dispatches.push(Dispatch {
            shader: share(ComputeShader_callback_data(shader)),
            bindings: Vec::new(),
            groups: [0; 3],
        });
    }
}

/// Jolt binds buffers after it sets the shader. It passes null for buffers that the shader won't
/// use.
unsafe fn bind<S, B>(
    data: *mut c_void,
    name: *const c_char,
    buffer: *const ComputeBuffer,
    access: Access,
) {
    if buffer.is_null() {
        return;
    }
    // SAFETY: Jolt passes the notes, a string literal, and a buffer that `wrap` made.
    unsafe {
        let binding = Binding {
            name: CStr::from_ptr(name).to_str().unwrap_or_default(),
            buffer: share(ComputeBuffer_callback_data(buffer)),
            access,
        };
        if let Some(dispatch) = notes::<S, B>(data).dispatches.last_mut() {
            dispatch.bindings.push(binding);
        }
    }
}

unsafe extern "C" fn set_constants<S, B>(
    data: *mut c_void,
    name: *const c_char,
    buffer: *const ComputeBuffer,
) {
    // SAFETY: Jolt passes the arguments that `bind` needs.
    unsafe { bind::<S, B>(data, name, buffer, Access::Constants) }
}

unsafe extern "C" fn set_buffer<S, B>(
    data: *mut c_void,
    name: *const c_char,
    buffer: *const ComputeBuffer,
) {
    // SAFETY: Jolt passes the arguments that `bind` needs.
    unsafe { bind::<S, B>(data, name, buffer, Access::Read) }
}

unsafe extern "C" fn set_writable<S, B>(
    data: *mut c_void,
    name: *const c_char,
    buffer: *mut ComputeBuffer,
    _: ComputeQueue_EBarrier,
) {
    // SAFETY: Jolt passes the arguments that `bind` needs.
    unsafe { bind::<S, B>(data, name, buffer, Access::ReadWrite) }
}

unsafe extern "C" fn dispatch<S, B>(data: *mut c_void, x: u32, y: u32, z: u32) {
    // SAFETY: Jolt passes on the notes.
    let mut notes = unsafe { notes::<S, B>(data) };
    if let Some(dispatch) = notes.dispatches.last_mut() {
        dispatch.groups = [x, y, z];
    }
}

// Jolt only calls these to read results back, which is up to the application.

unsafe extern "C" fn create_queue(_: *mut c_void, _: *mut Result_Ref_ComputeQueue) {
    unreachable!()
}

unsafe extern "C" fn create_readback_buffer(_: *mut c_void, _: *mut Result_Ref_ComputeBuffer) {
    unreachable!()
}

unsafe extern "C" fn schedule_readback(
    _: *mut c_void,
    _: *mut ComputeBuffer,
    _: *const ComputeBuffer,
) {
    unreachable!()
}

unsafe extern "C" fn execute(_: *mut c_void) {
    unreachable!()
}
