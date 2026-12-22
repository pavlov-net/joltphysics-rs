//! Root-pinned strands simulated with Jolt's CPU compute backend.

use crate::{
    Error, ObjectLayer, World,
    math::{nonnegative, read},
    sys::*,
    world::MOVING,
};
use std::{fmt, ptr};

/// Why hair could not be created.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum HairError {
    /// A strand has an unsupported length or invalid positions.
    InvalidStrand,
    /// The bend compliance is negative or not finite.
    InvalidCompliance,
    /// There are more vertices than the shaders can index.
    TooManyVertices,
    /// The CPU shaders or compute queue could not be created.
    Compute,
}

impl fmt::Display for HairError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::InvalidStrand => "expected nonempty strands of 2 to 255 samples with finite, nonzero segment lengths and representable strand fractions",
            Self::InvalidCompliance => "bend compliance must be finite and nonnegative",
            Self::TooManyVertices => "hair exceeds the shader index range",
            Self::Compute => "could not initialize CPU hair shaders or queue",
        })
    }
}

impl std::error::Error for HairError {}

static IDENTITY: [f32; 16] = [
    1., 0., 0., 0., 0., 1., 0., 0., 0., 0., 1., 0., 0., 0., 0., 1.,
];

/// A groom with fixed roots and one material. Positions use world space in meters.
pub struct CpuHair {
    hair: Owned<Hair>,
    queue: Owned<Result_Ref_ComputeQueue>,
    shaders: Owned<HairShaders>,
    cpu: Owned<ComputeSystemCPU>,
    count: usize,
    layer: ObjectLayer,
    iterations_per_second: f32,
    max_step: f64,
    pending_seconds: f64,
    stepped: bool,
}

impl CpuHair {
    /// Each strand starts at its fixed root. Larger bend compliance allows more bending.
    /// Uses the default moving layer. For a custom collision table see [Self::with_layer].
    pub fn new<P: Copy + Into<[f32; 3]>>(
        strands: &[&[P]],
        bend_compliance: f32,
    ) -> Result<Self, HairError> {
        Self::with_layer(strands, bend_compliance, MOVING)
    }

    /// Selects the object layer used to filter collisions against the world's convex hulls.
    pub fn with_layer<P: Copy + Into<[f32; 3]>>(
        strands: &[&[P]],
        bend_compliance: f32,
        layer: ObjectLayer,
    ) -> Result<Self, HairError> {
        if !nonnegative(bend_compliance) {
            return Err(HairError::InvalidCompliance);
        }
        if strands.is_empty() {
            return Err(HairError::InvalidStrand);
        }
        let mut longest = 0;
        let mut count = 0usize;
        for &strand in strands {
            if !(2..=255).contains(&strand.len()) {
                return Err(HairError::InvalidStrand);
            }
            longest = longest.max(strand.len());
            count = count
                .checked_add(strand.len())
                .ok_or(HairError::TooManyVertices)?;
        }
        // Render vertices each index three influences. Simulation dispatch rounds
        // the transposed buffer up to groups of 64 threads using 32-bit arithmetic.
        if count > (u32::MAX / 3) as usize || strands.len() > (u32::MAX - 63) as usize / longest {
            return Err(HairError::TooManyVertices);
        }
        crate::initialize();
        // SAFETY: Each object here is live while in use. Those that the hair refers to move into
        // `Self`, which drops the hair first.
        unsafe {
            let cpu = ComputeSystemCPU_new();
            HairRegisterShaders(cpu.as_ptr());
            let compute = ComputeSystemCPU_as_ComputeSystem(cpu.as_ptr());
            let shaders = HairShaders_new();
            HairShaders_Init(shaders.as_ptr(), compute);
            let queue = ComputeSystem_CreateComputeQueue(compute);
            if !HairShaders_AllValid(shaders.as_ptr())
                || !Result_Ref_ComputeQueue_IsValid(queue.as_ptr())
            {
                return Err(HairError::Compute);
            }
            let vertices = Array_HairSettings_SVertex_new();
            let ranges = Array_HairSettings_SStrand_new();
            Array_HairSettings_SVertex_reserve(vertices.as_ptr(), count);
            Array_HairSettings_SStrand_reserve(ranges.as_ptr(), strands.len());
            let mut min = [f32::INFINITY; 3];
            let mut max = [f32::NEG_INFINITY; 3];
            let mut start = 0;
            for &strand in strands {
                let mut previous = None::<[f32; 3]>;
                let mut length = 0.0;
                for (i, &sample) in strand.iter().enumerate() {
                    let point = sample.into();
                    if let Some(last) = previous {
                        let [x, y, z] = std::array::from_fn(|i| point[i] - last[i]);
                        let segment = (x * x + y * y + z * z).sqrt();
                        length += segment;
                        if !length.is_finite() || segment == 0.0 {
                            return Err(HairError::InvalidStrand);
                        }
                    }
                    previous = Some(point);
                    for axis in 0..3 {
                        min[axis] = min[axis].min(point[axis]);
                        max[axis] = max[axis].max(point[axis]);
                    }
                    let inverse_mass = if i == 0 { 0.0 } else { 1.0 };
                    Array_HairSettings_SVertex_emplace_Float3_f32(
                        vertices.as_ptr(),
                        &raw const point,
                        inverse_mass,
                    );
                }
                let end = start + strand.len() as u32;
                Array_HairSettings_SStrand_emplace_u32_u32_u32(ranges.as_ptr(), start, end, 0);
                start = end;
            }
            let settings = HairSettings_new();
            let material =
                Array_HairSettings_Material_emplace(HairSettings_mMaterials(settings.as_ptr()));
            HairSettings_Material_set_mBendCompliance(material, bend_compliance);
            HairSettings_Material_set_mSimulationStrandsFraction(material, 1.0);
            HairSettings_InitRenderAndSimulationStrands(
                settings.as_ptr(),
                vertices.as_ptr(),
                ranges.as_ptr(),
            );
            // GridSampler divides by the padded extent. Large translations can
            // round both padded limits back to the same coordinate.
            let padding =
                read(|p| HairSettings_mSimulationBoundsPadding_into(settings.as_ptr(), p));
            for i in 0..3 {
                let size = (max[i] + padding[i]) - (min[i] - padding[i]);
                if !size.is_finite() || size <= 0.0 {
                    return Err(HairError::InvalidStrand);
                }
            }
            let mut distance = 0.0;
            HairSettings_Init(settings.as_ptr(), &raw mut distance);
            let sim = HairSettings_mSimVertices_const(settings.as_ptr());
            assert_eq!(Array_HairSettings_SVertex_len(sim), count);
            // The bend shader reads multiplier[floor(3 * fraction) + 1] for interior points.
            let mut end = 0;
            for strand in strands {
                end += strand.len();
                let vertex = Array_HairSettings_SVertex_index_const(sim, end - 2);
                if !(0.0..1.0).contains(&HairSettings_SVertex_mStrandFraction(vertex)) {
                    return Err(HairError::InvalidStrand);
                }
            }
            HairSettings_InitComputeCPU(settings.as_ptr(), cpu.as_ptr());
            let (origin, rotation) = ([0.; 3], [0., 0., 0., 1.]);
            let hair = Hair_new(
                settings.as_ptr(),
                &raw const origin,
                &raw const rotation,
                layer,
            );
            Hair_Init(hair.as_ptr(), compute);
            Ok(Self {
                hair,
                queue,
                shaders,
                cpu,
                count,
                layer,
                iterations_per_second: HairSettings_mNumIterationsPerSecond(settings.as_ptr())
                    as f32,
                max_step: f64::from(HairSettings_mMaxDeltaTime(settings.as_ptr())),
                pending_seconds: 0.0,
                stepped: false,
            })
        }
    }

    fn queue(&self) -> *mut ComputeQueue {
        // SAFETY: `with_layer` checked that the result holds a queue.
        unsafe { Ref_ComputeQueue_GetPtr(Result_Ref_ComputeQueue_Get(self.queue.as_ptr())) }
    }

    /// Advances hair under the world's gravity. Jolt tests only convex hulls of
    /// non-sensor rigid bodies on matching layers, including hulls inside compounds.
    /// The first step can use zero seconds to initialize the rest pose.
    /// Short steps accumulate until Jolt can run at least one solver iteration.
    /// Each call adds at most Jolt's maximum step duration.
    /// Returns [Error::InvalidLayer] if this world has no layer for the groom.
    pub fn step(&mut self, world: &World, seconds: f32) -> Result<(), Error> {
        if !nonnegative(seconds) {
            return Err(Error::InvalidTimeStep);
        }
        world.check_layer(self.layer)?;
        world.assert_query_available();

        self.pending_seconds += f64::from(seconds).min(self.max_step);
        let step = self.pending_seconds.min(self.max_step);
        // Jolt rounds the iteration count to the nearest integer. Even with no
        // iterations, the first update must initialize the readback buffers.
        if step as f32 * self.iterations_per_second >= 0.5 {
            self.pending_seconds -= step;
        } else if self.stepped {
            return Ok(());
        }
        // SAFETY: `self` owns the hair and its compute objects, and the world is borrowed during
        // the call.
        unsafe {
            Hair_Update(
                self.hair.as_ptr(),
                step as f32,
                &raw const IDENTITY,
                ptr::null(),
                world.as_raw(),
                self.shaders.as_ptr(),
                ComputeSystemCPU_as_ComputeSystem(self.cpu.as_ptr()),
                self.queue(),
            );
        }
        self.stepped = true;
        Ok(())
    }

    /// Borrows the simulated samples in input order, flattened across all strands.
    /// Returns None before the first step.
    pub fn with_positions<R>(&mut self, read: impl FnOnce(&[[f32; 3]]) -> R) -> Option<R> {
        if !self.stepped {
            return None;
        }
        struct Lock(*mut Hair);
        impl Drop for Lock {
            fn drop(&mut self) {
                // SAFETY: `with_positions` locked the buffers just before it created this guard.
                unsafe { Hair_UnlockReadBackBuffers(self.0) }
            }
        }
        let hair = self.hair.as_ptr();
        // SAFETY: The first step allocated the readback buffers. They hold `count` positions and
        // stay locked until the closure returns.
        unsafe {
            Hair_ReadBackGPUState(hair, self.queue());
            Hair_LockReadBackBuffers(hair);
            let _lock = Lock(hair);
            // Float3View checks that the native array stores three contiguous floats.
            let data = Hair_GetPositions(hair)
                .cast::<Float3View>()
                .cast::<[f32; 3]>();
            Some(read(std::slice::from_raw_parts(data, self.count)))
        }
    }
}
