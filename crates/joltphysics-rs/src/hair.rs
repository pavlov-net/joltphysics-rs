//! Hair simulated with Jolt's compute shaders, on a GPU or on the CPU.

use crate::{
    Error, Real, World,
    compute::{self, Access, BufferInfo, ComputeDevice, Dispatch, Recorder},
    groom::{Groom, HairError, sim_strands},
    math::nonnegative,
    sys::{self, *},
    world::{checked_position, checked_rotation},
};
use std::{ffi::CString, fmt, marker::PhantomData, ptr, slice, sync::Arc};

static IDENTITY: [f32; 16] = [
    1., 0., 0., 0., 0., 1., 0., 0., 0., 0., 1., 0., 0., 0., 0., 1.,
];

/// Jolt's hair shaders on a device. Clones share them.
pub struct HairShaders<S>(Arc<NativeShaders>, PhantomData<Arc<S>>);

struct NativeShaders(Owned<sys::HairShaders>);

// SAFETY: The shaders never change once they are created, and Jolt counts references to them
// atomically. `HairShaders` stands for the application's shaders.
unsafe impl Send for NativeShaders {}
// SAFETY: As above.
unsafe impl Sync for NativeShaders {}

impl<S> Clone for HairShaders<S> {
    fn clone(&self) -> Self {
        Self(Arc::clone(&self.0), PhantomData)
    }
}

impl<S> fmt::Debug for HairShaders<S> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("HairShaders").finish_non_exhaustive()
    }
}

impl<S> HairShaders<S> {
    /// Creates every shader.
    pub fn new<D: ComputeDevice<Shader = S>>(device: &mut D) -> Result<Self, D::Error> {
        let recorder = Recorder::<S, D::Buffer>::new();
        // SAFETY: The recorder registered Jolt's allocator.
        let shaders = unsafe {
            let shaders = HairShaders_new();
            HairShaders_Init(shaders.as_ptr(), recorder.system());
            shaders
        };
        recorder.create(device)?;
        Ok(Self(Arc::new(NativeShaders(shaders)), PhantomData))
    }
}

/// A [`Groom`] on a device. Any number of [`GpuHair`] can share it. Clones refer to the same groom.
pub struct GpuGroom<B>(Arc<NativeGroom>, PhantomData<Arc<B>>);

struct NativeGroom {
    groom: Groom,
    /// The vertices of a scalp that no joints move.
    scalp: Option<Owned<Result_Ref_ComputeBuffer>>,
}

// SAFETY: The groom and its buffers never change once they are created, and Jolt counts references
// to them atomically. `GpuGroom` stands for the application's buffers.
unsafe impl Send for NativeGroom {}
// SAFETY: As above.
unsafe impl Sync for NativeGroom {}

impl<B> Clone for GpuGroom<B> {
    fn clone(&self) -> Self {
        Self(Arc::clone(&self.0), PhantomData)
    }
}

impl<B> fmt::Debug for GpuGroom<B> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_tuple("GpuGroom").field(&self.0.groom).finish()
    }
}

impl<B> GpuGroom<B> {
    /// Creates the buffers that every [`GpuHair`] with this groom reads.
    pub fn new<D: ComputeDevice<Buffer = B>>(
        device: &mut D,
        groom: Groom,
    ) -> Result<Self, D::Error> {
        let recorder = Recorder::<D::Shader, B>::new();
        let settings = groom.native.as_ptr();
        // SAFETY: This owns the settings, which `Groom` initialized. Their new buffers come from
        // the recorder.
        let scalp = unsafe {
            HairSettings_InitCompute(settings, recorder.system());
            pad_strands::<B>(settings);
            // Only the device needs these from now on, and they are large.
            let vertices = HairSettings_mSimVertices(settings);
            Array_HairSettings_SVertex_clear(vertices);
            Array_HairSettings_SVertex_shrink_to_fit(vertices);
            let scalp = HairSettings_mScalpVertices_const(settings);
            let triangles = Ref_ComputeBuffer_GetPtr(HairSettings_mScalpTrianglesCB(settings));
            (!triangles.is_null() && groom.joints.is_empty()).then(|| {
                ComputeSystem_CreateComputeBuffer(
                    recorder.system(),
                    ComputeBuffer_EType::Buffer,
                    Array_Float3_len(scalp) as u64,
                    size_of::<[f32; 3]>() as u32,
                    Array_Float3_data_const(scalp).cast(),
                )
            })
        };
        recorder.create(device)?;
        Ok(Self(Arc::new(NativeGroom { groom, scalp }), PhantomData))
    }
}

/// Jolt transposes the vertices, so that short strands leave gaps in its buffers. Some shaders
/// process the gaps too, and would let them affect the grid. Fill them with fixed copies of the
/// last vertex.
///
/// # Safety
/// The settings must be borrowed exclusively, and have buffers of this type that the device hasn't
/// created yet.
unsafe fn pad_strands<B>(settings: *mut HairSettings) {
    // SAFETY: The caller passes live settings and promises that the buffers have this type. Their
    // elements are integers and floats.
    unsafe {
        let lengths: Vec<_> = sim_strands(settings)
            .iter()
            .map(|strand| (strand.mEndVtx - strand.mStartVtx) as usize)
            .collect();
        let longest = HairSettings_mMaxVerticesPerStrand(settings) as usize;
        let shortest = lengths.iter().copied().min().unwrap_or(longest);
        if shortest == longest {
            return;
        }
        compute::edit::<B, u32>(HairSettings_mVerticesFixedCB(settings), |fixed| {
            for vertex in shortest..longest {
                for (strand, &length) in lengths.iter().enumerate() {
                    if vertex >= length {
                        let gap = vertex * lengths.len() + strand;
                        fixed[gap / 32] |= 1 << (gap % 32);
                    }
                }
            }
        });
        compute::edit::<B, [f32; 3]>(HairSettings_mVerticesPositionCB(settings), |positions| {
            fill(positions, &lengths, shortest);
        });
        for buffer in [
            HairSettings_mVerticesBishopCB(settings),
            HairSettings_mVerticesOmega0CB(settings),
            HairSettings_mVerticesLengthCB(settings),
        ] {
            compute::edit::<B, u32>(buffer, |values| fill(values, &lengths, shortest));
        }
    }
}

/// Fills each gap from the row above, which holds the strand's last vertex or another gap.
fn fill<T: Copy>(values: &mut [T], lengths: &[usize], shortest: usize) {
    let mut rows = values.chunks_exact_mut(lengths.len()).skip(shortest - 1);
    let Some(mut above) = rows.next() else {
        return;
    };
    for (vertex, row) in (shortest..).zip(rows) {
        for ((value, &last), &length) in row.iter_mut().zip(&*above).zip(lengths) {
            if vertex >= length {
                *value = last;
            }
        }
        above = row;
    }
}

/// Why hair could not take a step.
#[derive(Debug)]
pub enum StepError<E> {
    /// The arguments are invalid. The hair is unchanged.
    Hair(Error),
    /// The device couldn't create a buffer. The hair returns to its rest pose in the next step.
    Device(E),
}

impl<E: fmt::Display> fmt::Display for StepError<E> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Hair(error) => error.fmt(f),
            Self::Device(error) => error.fmt(f),
        }
    }
}

impl<E: std::error::Error> std::error::Error for StepError<E> {}

/// Hair that your GPU simulates. Your [`ComputeDevice`] creates its shaders and buffers, and each
/// step returns the dispatches to record.
///
/// The hair starts in its rest pose at the origin. Its strands collide with the convex hulls of
/// rigid bodies, including those inside compounds.
pub struct GpuHair<S, B> {
    native: Owned<Hair>,
    recorder: Recorder<S, B>,
    shaders: HairShaders<S>,
    groom: GpuGroom<B>,
    /// Empty if no joints move the scalp.
    joints: Owned<Array_Mat44>,
    positions: Arc<B>,
    iterations_per_second: f32,
    max_step: f64,
    pending_seconds: f64,
    stepped: bool,
}

// SAFETY: This owns the hair and its recorder. The groom and shaders that it shares never change,
// and Jolt counts references to them atomically.
unsafe impl<S: Send + Sync, B: Send + Sync> Send for GpuHair<S, B> {}

impl<S, B> fmt::Debug for GpuHair<S, B> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("GpuHair")
            .field("groom", &self.groom)
            .finish_non_exhaustive()
    }
}

impl<S, B> GpuHair<S, B> {
    /// Creates the buffers of one head of hair.
    pub fn new<D: ComputeDevice<Shader = S, Buffer = B>>(
        device: &mut D,
        shaders: &HairShaders<S>,
        groom: &GpuGroom<B>,
    ) -> Result<Self, D::Error> {
        let recorder = Recorder::new();
        let NativeGroom { groom: rest, scalp } = &*groom.0;
        let settings = rest.native.as_ptr();
        let (origin, rotation) = ([0.; 3], [0., 0., 0., 1.]);
        // SAFETY: The hair references the settings and its buffers. The recorder registered Jolt's
        // allocator.
        let (native, joints) = unsafe {
            let native = Hair_new(settings, &raw const origin, &raw const rotation, rest.layer);
            if let Some(scalp) = scalp {
                let vertices = Result_Ref_ComputeBuffer_Get(scalp.as_ptr());
                Hair_SetScalpVerticesCB(native.as_ptr(), vertices);
                Hair_SetScalpTrianglesCB(
                    native.as_ptr(),
                    Ref_ComputeBuffer_GetPtr(HairSettings_mScalpTrianglesCB(settings)),
                );
            }
            Hair_Init(native.as_ptr(), recorder.system());
            let joints = Array_Mat44_new();
            Array_Mat44_write(joints.as_ptr(), rest.joints.as_ptr(), rest.joints.len());
            (native, joints)
        };
        recorder.create(device)?;
        // SAFETY: The hair is live, and its buffers come from the recorder. The settings are live.
        unsafe {
            let positions = compute::created(Hair_GetRenderPositionsCB(native.as_ptr()));
            Ok(Self {
                positions: positions.expect("created above"),
                native,
                recorder,
                shaders: shaders.clone(),
                groom: groom.clone(),
                joints,
                iterations_per_second: HairSettings_mNumIterationsPerSecond(settings) as f32,
                max_step: f64::from(HairSettings_mMaxDeltaTime(settings)),
                pending_seconds: 0.0,
                stepped: false,
            })
        }
    }

    /// The positions of the rendered vertices relative to the hair's transform, as three floats
    /// each. Every step writes them.
    pub fn positions(&self) -> &Arc<B> {
        &self.positions
    }

    /// Moves the hair in the world. It reacts to the movement in the next step.
    pub fn set_transform(
        &mut self,
        position: impl Into<[Real; 3]>,
        rotation: impl Into<[f32; 4]>,
    ) -> Result<(), Error> {
        let position = checked_position(position)?;
        let rotation = checked_rotation(rotation)?;
        // SAFETY: The hair is borrowed exclusively. Jolt copies the values.
        unsafe {
            Hair_SetPosition(self.native.as_ptr(), &raw const position);
            Hair_SetRotation(self.native.as_ptr(), &raw const rotation);
        }
        Ok(())
    }

    /// Returns the hair to its rest pose in the next step. Call this when the hair jumps to another
    /// place.
    pub fn reset(&mut self) {
        // SAFETY: The hair is borrowed exclusively.
        unsafe { Hair_OnTeleported(self.native.as_ptr()) }
    }

    /// Moves the joints of the scalp. Each column-major matrix transforms from the space of the
    /// joint to that of the hair. There must be one for each of the scalp's
    /// [`inverse_binds`](crate::ScalpSkin::inverse_binds).
    pub fn set_joints(&mut self, joints: &[[f32; 16]]) -> Result<(), Error> {
        let expected = self.groom.0.groom.joints.len();
        if joints.len() != expected || !joints.iter().flatten().all(|x| x.is_finite()) {
            return Err(Error::InvalidValue);
        }
        // SAFETY: This owns the array. Jolt copies the matrices.
        unsafe { Array_Mat44_write(self.joints.as_ptr(), joints.as_ptr(), joints.len()) }
        Ok(())
    }

    /// Replaces the vertices of a scalp that has no joints, for example after your own skinning.
    /// The buffer holds three floats for each vertex of the scalp. The next step reads it.
    ///
    /// The column-major matrix transforms from the space of the vertices to that of the hair, by a
    /// rotation and translation.
    pub fn set_scalp_vertices(
        &mut self,
        vertices: Arc<B>,
        to_hair: &[f32; 16],
    ) -> Result<(), Error> {
        if self.groom.0.scalp.is_none() || !to_hair.iter().all(|x| x.is_finite()) {
            return Err(Error::InvalidValue);
        }
        let vertices = compute::foreign_buffer(vertices);
        // SAFETY: The hair is borrowed exclusively, and references the buffer.
        unsafe {
            Hair_SetScalpVerticesCB(self.native.as_ptr(), vertices.as_ptr());
            Hair_SetScalpToHead(self.native.as_ptr(), to_hair);
        }
        Ok(())
    }

    /// Advances the hair under the world's gravity. Run the dispatches in order before you use the
    /// results or step again. They read the world's bodies now, so don't call this during a step of
    /// the world.
    ///
    /// Steps that are too short for an iteration add up, and return no dispatches until there is
    /// enough time for one. The first step always returns some, so it can use zero seconds to
    /// compute the rest pose. Fails if the world doesn't have the groom's layer.
    pub fn step<D: ComputeDevice<Shader = S, Buffer = B>>(
        &mut self,
        device: &mut D,
        world: &World,
        seconds: f32,
    ) -> Result<Vec<Dispatch<S, B>>, StepError<D::Error>> {
        if !nonnegative(seconds) {
            return Err(StepError::Hair(Error::InvalidTimeStep));
        }
        world
            .check_layer(self.groom.0.groom.layer)
            .map_err(StepError::Hair)?;
        world.assert_query_available();

        self.pending_seconds += f64::from(seconds).min(self.max_step);
        let step = self.pending_seconds.min(self.max_step);
        // Jolt rounds the iteration count to the nearest integer. Even with no iterations, the
        // first update must write the positions.
        if step as f32 * self.iterations_per_second >= 0.5 {
            self.pending_seconds -= step;
        } else if self.stepped {
            return Ok(Vec::new());
        }
        // SAFETY: `self` owns the hair and refers to its shaders and buffers. The array holds a
        // matrix for each joint, which Jolt doesn't read if there are none. The world is borrowed during the call.
        unsafe {
            Hair_Update(
                self.native.as_ptr(),
                step as f32,
                &raw const IDENTITY,
                Array_Mat44_data_const(self.joints.as_ptr()),
                world.as_raw(),
                self.shaders.0.0.as_ptr(),
                self.recorder.system(),
                self.recorder.queue(),
            );
        }
        let dispatches = self.recorder.dispatches(device);
        self.stepped = dispatches.is_ok();
        if !self.stepped {
            // Jolt expects that the dispatches ran.
            self.reset();
        }
        dispatches.map_err(StepError::Device)
    }
}

/// Runs Jolt's own versions of the shaders on the calling thread.
struct Cpu {
    system: Owned<ComputeSystemCPU>,
    queue: Owned<Result_Ref_ComputeQueue>,
}

type CpuShader = Owned<Result_Ref_ComputeShader>;
type CpuBuffer = Owned<Result_Ref_ComputeBuffer>;

impl Cpu {
    fn new() -> Result<Self, HairError> {
        crate::initialize();
        // SAFETY: `initialize` registered Jolt's allocator.
        unsafe {
            let system = ComputeSystemCPU_new();
            HairRegisterShaders(system.as_ptr());
            let queue = ComputeSystemCPU_CreateComputeQueue(system.as_ptr());
            if Result_Ref_ComputeQueue_IsValid(queue.as_ptr()) {
                Ok(Self { system, queue })
            } else {
                Err(HairError::Compute)
            }
        }
    }

    fn run(&self, dispatch: &Dispatch<CpuShader, CpuBuffer>) {
        // SAFETY: `new`, `create_shader` and `create_buffer` checked that the results are valid.
        // The buffers have the types that Jolt asked for.
        unsafe {
            let queue = Result_Ref_ComputeQueue_Get(self.queue.as_ptr());
            let shader = Result_Ref_ComputeShader_Get(dispatch.shader.as_ptr());
            ComputeQueue_SetShader(queue, shader);
            for binding in &dispatch.bindings {
                let name = CString::new(binding.name).expect("a C++ identifier");
                let name = name.as_ptr();
                let buffer = Result_Ref_ComputeBuffer_Get(binding.buffer.as_ptr());
                match binding.access {
                    Access::Constants => ComputeQueue_SetConstantBuffer(queue, name, buffer),
                    Access::Read => ComputeQueue_SetBuffer(queue, name, buffer),
                    Access::ReadWrite => {
                        ComputeQueue_SetRWBuffer(queue, name, buffer, ComputeQueue_EBarrier::Yes);
                    }
                }
            }
            let [x, y, z] = dispatch.groups;
            ComputeQueue_Dispatch(queue, x, y, z);
        }
    }
}

impl ComputeDevice for Cpu {
    type Shader = CpuShader;
    type Buffer = CpuBuffer;
    type Error = HairError;

    fn create_shader(&mut self, name: &str, [x, y, z]: [u32; 3]) -> Result<CpuShader, HairError> {
        let name = CString::new(name).map_err(|_| HairError::Compute)?;
        // SAFETY: The system is live, and Jolt copies the name.
        unsafe {
            let shader =
                ComputeSystemCPU_CreateComputeShader(self.system.as_ptr(), name.as_ptr(), x, y, z);
            if Result_Ref_ComputeShader_IsValid(shader.as_ptr()) {
                Ok(shader)
            } else {
                Err(HairError::Compute)
            }
        }
    }

    fn create_buffer(&mut self, info: BufferInfo<'_>) -> Result<CpuBuffer, HairError> {
        // SAFETY: The system is live. Jolt copies the data, which has the size of the buffer.
        unsafe {
            let buffer = ComputeSystemCPU_CreateComputeBuffer(
                self.system.as_ptr(),
                info.usage.into(),
                (info.size / info.stride) as u64,
                info.stride as u32,
                info.data.map_or(ptr::null(), |data| data.as_ptr().cast()),
            );
            if Result_Ref_ComputeBuffer_IsValid(buffer.as_ptr()) {
                Ok(buffer)
            } else {
                Err(HairError::Compute)
            }
        }
    }
}

/// Hair that the calling thread simulates. This runs the same shaders as [`GpuHair`], but slowly.
/// Use it for tests and small grooms.
pub struct CpuHair {
    hair: GpuHair<CpuShader, CpuBuffer>,
    cpu: Cpu,
}

// SAFETY: This owns the hair, the device and everything they refer to.
unsafe impl Send for CpuHair {}

impl fmt::Debug for CpuHair {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CpuHair")
            .field("groom", &self.hair.groom)
            .finish_non_exhaustive()
    }
}

impl CpuHair {
    /// Creates hair in its rest pose at the origin.
    pub fn new(groom: Groom) -> Result<Self, HairError> {
        let mut cpu = Cpu::new()?;
        let shaders = HairShaders::new(&mut cpu)?;
        let groom = GpuGroom::new(&mut cpu, groom)?;
        let hair = GpuHair::new(&mut cpu, &shaders, &groom)?;
        Ok(Self { hair, cpu })
    }

    /// Moves the hair in the world. It reacts to the movement in the next step.
    pub fn set_transform(
        &mut self,
        position: impl Into<[Real; 3]>,
        rotation: impl Into<[f32; 4]>,
    ) -> Result<(), Error> {
        self.hair.set_transform(position, rotation)
    }

    /// Returns the hair to its rest pose in the next step. Call this when the hair jumps to another
    /// place.
    pub fn reset(&mut self) {
        self.hair.reset();
    }

    /// Moves the joints of the scalp, as [`GpuHair::set_joints`] does.
    pub fn set_joints(&mut self, joints: &[[f32; 16]]) -> Result<(), Error> {
        self.hair.set_joints(joints)
    }

    /// Advances the hair under the world's gravity. Steps that are too short for an iteration add
    /// up. The first step can use zero seconds to compute the rest pose. Returns
    /// [`Error::InvalidLayer`] if the world doesn't have the groom's layer.
    pub fn step(&mut self, world: &World, seconds: f32) -> Result<(), Error> {
        match self.hair.step(&mut self.cpu, world, seconds) {
            Ok(dispatches) => {
                for dispatch in &dispatches {
                    self.cpu.run(dispatch);
                }
                Ok(())
            }
            Err(StepError::Hair(error)) => Err(error),
            Err(StepError::Device(_)) => unreachable!("buffers in the CPU's memory don't fail"),
        }
    }

    /// The positions of the rendered vertices in order, relative to the hair's transform. None
    /// before the first step.
    pub fn positions(&self) -> Option<&[[f32; 3]]> {
        if !self.hair.stepped {
            return None;
        }
        // SAFETY: `create_buffer` checked the result. The hair owns the buffer, which holds this many
        // positions in the CPU's memory. Only a step writes to it, which borrows the hair exclusively.
        unsafe {
            let buffer = Result_Ref_ComputeBuffer_Get(self.hair.positions().as_ptr());
            let data = ComputeBuffer_Map_ComputeBuffer_EMode(buffer, ComputeBuffer_EMode::Read);
            ComputeBuffer_Unmap(buffer);
            Some(slice::from_raw_parts(
                data.cast_const().cast(),
                self.hair.groom.0.groom.vertices(),
            ))
        }
    }
}
