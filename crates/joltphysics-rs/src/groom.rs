//! Strands of hair, how they move, and the skin they grow from.

use crate::{
    ObjectLayer, Vector,
    math::{cross, delta, dot, nonnegative, read, to_array},
    settings::{Field, settings},
    sys::*,
    world::MOVING,
};
use std::fmt;

/// Why hair could not be created.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum HairError {
    /// A strand has an unsupported length or invalid positions.
    InvalidStrand,
    /// A material has a number outside its range, or a strand has no material.
    InvalidMaterial,
    /// The step, grid or padding is outside its range.
    InvalidSettings,
    /// A rendered vertex isn't finite, or doesn't follow an existing vertex of a guide.
    InvalidVertex,
    /// The scalp has invalid vertices, indices or weights, or no triangle with an area.
    InvalidScalp,
    /// There are more vertices than the shaders can index.
    TooManyVertices,
    /// The CPU shaders or compute queue could not be created.
    Compute,
}

impl fmt::Display for HairError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::InvalidStrand => "expected nonempty strands of 2 to 255 samples with finite, nonzero segment lengths and representable strand fractions",
            Self::InvalidMaterial => "hair material is out of range or missing",
            Self::InvalidSettings => "hair step, grid or padding is out of range",
            Self::InvalidVertex => "rendered hair vertex is not finite or follows no guide vertex",
            Self::InvalidScalp => "invalid scalp geometry, joints or weights",
            Self::TooManyVertices => "hair exceeds the shader index range",
            Self::Compute => "could not initialize CPU hair shaders or queue",
        })
    }
}

impl std::error::Error for HairError {}

/// A number that changes along a strand. It has the value `root` up to the fraction `start` of the
/// strand's length, then blends linearly to the value `tip` at the fraction `end`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HairGradient {
    /// The value at the root.
    pub root: f32,
    /// The value at the tip.
    pub tip: f32,
    /// Where the blend starts, from 0 at the root to 1 at the tip.
    pub start: f32,
    /// Where the blend ends. Must be greater than `start`.
    pub end: f32,
}

impl From<f32> for HairGradient {
    /// The same value along the whole strand.
    fn from(value: f32) -> Self {
        Self {
            root: value,
            tip: value,
            start: 0.,
            end: 1.,
        }
    }
}

impl HairGradient {
    fn within(self, min: f32, max: f32) -> bool {
        [self.root, self.tip]
            .iter()
            .all(|x| (min..=max).contains(x))
            && self.start < self.end
    }
}

impl Field<HairSettings_GradientData> for HairGradient {
    fn from_native(value: HairSettings_GradientData) -> Self {
        Self {
            root: value.mMin,
            tip: value.mMax,
            start: value.mMinFraction,
            end: value.mMaxFraction,
        }
    }

    fn to_native(&self) -> Option<HairSettings_GradientData> {
        [self.root, self.tip, self.start, self.end]
            .iter()
            .all(|x| x.is_finite())
            .then_some(HairSettings_GradientData {
                mMin: self.root,
                mMax: self.tip,
                mMinFraction: self.start,
                mMaxFraction: self.end,
            })
    }
}

settings! {
    /// How strands move. The default suits human hair.
    HairMaterial: HairSettings_MaterialData {
        /// Whether strands collide with convex hulls.
        collision = mEnableCollision: bool,
        /// Keeps each vertex within its rest distance of the root. This prevents stretching when
        /// the head moves quickly.
        limit_stretch = mEnableLRA: bool,
        /// Damping of the velocity, per second.
        linear_damping = mLinearDamping: f32,
        /// Damping of the angular velocity, per second.
        angular_damping = mAngularDamping: f32,
        /// The highest speed of a vertex, in meters per second.
        max_linear_velocity = mMaxLinearVelocity: f32,
        /// The highest angular speed of a segment, in radians per second.
        max_angular_velocity = mMaxAngularVelocity: f32,
        /// Multiplies gravity.
        gravity_factor = mGravityFactor: HairGradient,
        /// Friction in a collision, usually from 0 to 1.
        friction = mFriction: f32,
        /// Inverse bending stiffness. Larger values bend more easily.
        bend_compliance = mBendCompliance: f32,
        /// Multiplies `bend_compliance` at the root, one third, two thirds and the tip.
        bend_multipliers = mBendComplianceMultiplier: [f32; 4],
        /// Inverse stretching stiffness. Larger values stretch more easily.
        stretch_compliance = mStretchCompliance: f32,
        /// Multiplies the mass of a segment to get its inertia.
        inertia_multiplier = mInertiaMultiplier: f32,
        /// Radius of a strand in collisions, in meters.
        radius = mHairRadius: HairGradient,
        /// How much hair stays behind as the head moves, from 0 to 1. Hair with a value of 0 moves
        /// with the head as if it had no mass.
        inertia = mWorldTransformInfluence: HairGradient,
        /// How much hair takes on the average velocity of the hair around it, from 0 to 1.
        grid_velocity_factor = mGridVelocityFactor: HairGradient,
        /// Pushes hair towards the density of its rest pose. Can cause artifacts.
        grid_density_force = mGridDensityForceFactor: f32,
        /// How strongly hair returns to its rest pose, from 0 to 1.
        rest_pose = mGlobalPose: HairGradient,
        /// How much the rest pose follows the scalp below the root, from 0 to 1. The remainder
        /// follows the hair's transform.
        rest_pose_follows_scalp = mSkinGlobalPose: HairGradient,
        /// The share of strands that [`Groom::new`] simulates, from 0 to 1. It simulates at least
        /// one strand of each material. The others follow the simulated strand closest to them.
        simulated_fraction = mSimulationStrandsFraction: f32,
    }
}

impl HairMaterial {
    fn checked(&self) -> Result<HairSettings_MaterialData, HairError> {
        let nonnegative = [
            self.linear_damping,
            self.angular_damping,
            self.max_linear_velocity,
            self.max_angular_velocity,
            self.friction,
            self.bend_compliance,
            self.stretch_compliance,
        ]
        .into_iter()
        .chain(self.bend_multipliers)
        .all(nonnegative);
        let fractions = [
            self.inertia,
            self.grid_velocity_factor,
            self.rest_pose,
            self.rest_pose_follows_scalp,
            self.simulated_fraction.into(),
        ]
        .iter()
        .all(|x| x.within(0., 1.));
        if nonnegative
            && fractions
            && self.inertia_multiplier > 0.
            && self.radius.within(0., f32::MAX)
            && self.gravity_factor.within(f32::MIN, f32::MAX)
        {
            self.data().map_err(|_| HairError::InvalidMaterial)
        } else {
            Err(HairError::InvalidMaterial)
        }
    }
}

settings! {
    /// How a [`Groom`] is simulated.
    GroomSettings: HairSettingsData {
        /// Number of solver iterations per second. More iterations make hair stiffer.
        iterations_per_second = mNumIterationsPerSecond: u32,
        /// The longest step in seconds. Longer steps slow the hair down instead.
        max_step = mMaxDeltaTime: f32,
        /// The room around the rest pose in which hair collides and interacts with other hair, in
        /// meters.
        bounds_padding = mSimulationBoundsPadding: Vector,
        /// Number of cells of the grid through which strands interact.
        grid_size = mGridSize: [u32; 3],
        ;
        /// The materials of the strands, up to 256.
        materials: Vec<HairMaterial> = vec![HairMaterial::default()],
        /// The index of each strand's material. Leave this empty to use the first material for all
        /// of them.
        strand_materials: Vec<u8> = Vec::new(),
        /// The skin that moves the roots. Without it, roots stay in place relative to the hair's
        /// transform.
        scalp: Option<Scalp> = None,
        /// The object layer that decides what hair collides with.
        layer: ObjectLayer = MOVING,
    }
}

/// Jolt stores the size in a SIMD register.
impl Field<[u32; 4]> for [u32; 3] {
    fn from_native([x, y, z, _]: [u32; 4]) -> Self {
        [x, y, z]
    }

    fn to_native(&self) -> Option<[u32; 4]> {
        let &[x, y, z] = self;
        Some([x, y, z, 0])
    }
}

impl GroomSettings {
    fn checked(&self) -> Result<HairSettingsData, HairError> {
        let grid = self
            .grid_size
            .iter()
            .try_fold(1u32, |cells, &n| cells.checked_mul(n));
        // The shaders dispatch groups of 32 cells with 32-bit arithmetic.
        let grid = grid.is_some_and(|cells| cells <= u32::MAX - 31)
            && self.grid_size.iter().all(|&n| n >= 2);
        let padding = to_array(self.bounds_padding).into_iter().all(nonnegative);
        // The longest step needs at least one iteration after rounding, and creates constants for
        // each.
        let iterations = self.iterations_per_second as f32 * self.max_step;
        let iterations = (0.5..=f32::from(u16::MAX)).contains(&iterations);
        if grid && padding && iterations {
            self.data().map_err(|_| HairError::InvalidSettings)
        } else {
            Err(HairError::InvalidSettings)
        }
    }
}

/// The triangles that strands grow from, in the same space as the strands. Each root attaches to the
/// closest point on them.
#[derive(Debug, Clone, PartialEq)]
pub struct Scalp {
    /// Positions of the rest pose.
    pub vertices: Vec<[f32; 3]>,
    /// Indices of the vertices of each triangle. Triangles without an area are ignored.
    pub triangles: Vec<[u32; 3]>,
    /// How joints move the vertices. Without it, the scalp keeps its rest pose until you supply
    /// vertices with [`GpuHair::set_scalp_vertices`](crate::GpuHair::set_scalp_vertices).
    pub skin: Option<ScalpSkin>,
}

/// How joints move a [`Scalp`].
#[derive(Debug, Clone, PartialEq)]
pub struct ScalpSkin {
    /// For each joint, the column-major matrix from the space of the strands to that of the joint in
    /// the rest pose.
    pub inverse_binds: Vec<[f32; 16]>,
    /// The weights of the first vertex, then those of the second, and so on. Every vertex has the
    /// same number of weights, which should add up to one.
    pub weights: Vec<JointWeight>,
}

/// How much a vertex follows a joint.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct JointWeight {
    /// Index of the joint.
    pub joint: u32,
    /// The weight, from 0 to 1.
    pub weight: f32,
}

/// A rendered vertex and the simulated vertices that move it.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HairVertex {
    /// Position in the rest pose.
    pub position: [f32; 3],
    /// Up to three vertices of the guides, counting through all of them in order. The closest have
    /// the most influence.
    pub guides: [Option<u32>; 3],
}

/// Hair in its rest pose, ready to simulate on any device.
///
/// Every strand starts at its root, which stays attached. Positions are in meters.
pub struct Groom {
    pub(crate) native: Owned<HairSettings>,
    pub(crate) layer: ObjectLayer,
    /// Matrices of the joints in the rest pose.
    pub(crate) joints: Vec<[f32; 16]>,
    scalp_distance: f32,
}

// SAFETY: The settings own plain arrays. Jolt counts references to them atomically.
unsafe impl Send for Groom {}
// SAFETY: Nothing changes the settings through a shared borrow.
unsafe impl Sync for Groom {}

impl fmt::Debug for Groom {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Groom")
            .field("vertices", &self.vertices())
            .field("joints", &self.joints.len())
            .finish_non_exhaustive()
    }
}

struct Strands {
    vertices: Vec<HairSettings_SVertexData>,
    ranges: Vec<HairSettings_SStrandData>,
}

impl Groom {
    /// Simulates a share of the strands, which [`HairMaterial::simulated_fraction`] sets. Every
    /// vertex of the strands is rendered.
    ///
    /// Finding the closest simulated strand for all the others is slow for large grooms. Use
    /// [`Groom::with_guides`] if you can do that ahead of time.
    pub fn new<P: Copy + Into<[f32; 3]>>(
        strands: &[&[P]],
        settings: &GroomSettings,
    ) -> Result<Self, HairError> {
        let strands = Strands::new(strands, settings)?;
        Self::build(settings, |native| {
            // SAFETY: Jolt copies the arrays, whose ranges and materials are valid.
            unsafe {
                let vertices = Array_HairSettings_SVertex_new();
                let ranges = Array_HairSettings_SStrand_new();
                strands.write(vertices.as_ptr(), ranges.as_ptr());
                HairSettings_InitRenderAndSimulationStrands(
                    native,
                    vertices.as_ptr(),
                    ranges.as_ptr(),
                );
            }
        })
    }

    /// Simulates every guide, and renders vertices that follow them. The strands of the settings
    /// are the guides.
    pub fn with_guides<P: Copy + Into<[f32; 3]>>(
        guides: &[&[P]],
        vertices: &[HairVertex],
        settings: &GroomSettings,
    ) -> Result<Self, HairError> {
        let guides = Strands::new(guides, settings)?;
        check_count(vertices.len())?;
        // SAFETY: Jolt fills in the values.
        let none = unsafe {
            crate::initialize();
            HairSettings_RVertexData::defaults()
        };
        let vertices = vertices
            .iter()
            .map(|vertex| {
                let mut data = none;
                data.mPosition = vertex.position;
                for (influence, guide) in data.mInfluences.iter_mut().zip(vertex.guides) {
                    if let Some(guide) = guide {
                        influence.mVertexIndex = guide;
                    }
                }
                let mut indices = vertex.guides.iter().flatten();
                let valid = vertex.position.iter().all(|x| x.is_finite())
                    && vertex.guides != [None; 3]
                    && indices.all(|&i| (i as usize) < guides.vertices.len());
                valid.then_some(data).ok_or(HairError::InvalidVertex)
            })
            .collect::<Result<Vec<_>, _>>()?;
        if vertices.is_empty() {
            return Err(HairError::InvalidVertex);
        }
        Self::build(settings, move |native| {
            // SAFETY: Jolt copies the arrays, whose ranges, materials and indices are valid.
            unsafe {
                guides.write(
                    HairSettings_mSimVertices(native),
                    HairSettings_mSimStrands(native),
                );
                Array_HairSettings_RVertex_write(
                    HairSettings_mRenderVertices(native),
                    vertices.as_ptr(),
                    vertices.len(),
                );
            }
        })
    }

    /// The largest distance from a root to the scalp in the rest pose, in meters. A large distance
    /// means that the scalp doesn't fit the strands. Zero without a scalp.
    pub fn scalp_distance(&self) -> f32 {
        self.scalp_distance
    }

    /// Number of rendered vertices.
    pub(crate) fn vertices(&self) -> usize {
        // SAFETY: The settings are live.
        unsafe {
            Array_HairSettings_RVertex_len(HairSettings_mRenderVertices_const(self.native.as_ptr()))
        }
    }

    fn build(
        settings: &GroomSettings,
        write_strands: impl FnOnce(*mut HairSettings),
    ) -> Result<Self, HairError> {
        let data = settings.checked()?;
        let materials = settings
            .materials
            .iter()
            .map(HairMaterial::checked)
            .collect::<Result<Vec<_>, _>>()?;
        // SAFETY: `checked` registered Jolt's allocator. The settings are live, and Jolt copies the
        // arrays.
        unsafe {
            let native = data.create();
            Array_HairSettings_Material_write(
                HairSettings_mMaterials(native.as_ptr()),
                materials.as_ptr(),
                materials.len(),
            );
            write_strands(native.as_ptr());
            let joints = match &settings.scalp {
                Some(scalp) => scalp.write(native.as_ptr())?,
                None => Vec::new(),
            };
            let mut distance = 0.;
            HairSettings_Init(native.as_ptr(), &raw mut distance);
            check(native.as_ptr())?;
            Ok(Self {
                native,
                layer: settings.layer,
                joints,
                scalp_distance: distance.sqrt(),
            })
        }
    }
}

/// Every rendered vertex has three influences, which the shaders index with 32 bits.
fn check_count(vertices: usize) -> Result<(), HairError> {
    if vertices <= (u32::MAX / 3) as usize {
        Ok(())
    } else {
        Err(HairError::TooManyVertices)
    }
}

/// The simulated strands.
///
/// # Safety
/// Pass live settings.
pub(crate) unsafe fn sim_strands(settings: *const HairSettings) -> Vec<HairSettings_SStrandData> {
    // SAFETY: The caller passes live settings, and the vector has room for every strand.
    unsafe {
        let strands = HairSettings_mSimStrands_const(settings);
        let count = Array_HairSettings_SStrand_len(strands);
        let mut copies = Vec::with_capacity(count);
        Array_HairSettings_SStrand_read(strands, copies.as_mut_ptr());
        copies.set_len(count);
        copies
    }
}

/// Finds numbers that became too small or large. The settings must be initialized.
unsafe fn check(settings: *const HairSettings) -> Result<(), HairError> {
    // SAFETY: The caller passes live settings whose strands have valid ranges.
    unsafe {
        // The shaders divide by the size of the bounds. Large translations can round both sides to
        // the same coordinate.
        let bounds = HairSettings_mSimulationBounds_const(settings);
        let min = read(|p| AABox_mMin_into(bounds, p));
        let max = read(|p| AABox_mMax_into(bounds, p));
        for (min, max) in min.into_iter().zip(max) {
            let size: f32 = max - min;
            if !size.is_finite() || size <= 0. {
                return Err(HairError::InvalidStrand);
            }
        }
        let vertices = HairSettings_mSimVertices_const(settings);
        for strand in sim_strands(settings) {
            // The root can end up at the same place as the next vertex by moving to the scalp.
            let length = HairSettings_SVertex_mLength(Array_HairSettings_SVertex_index_const(
                vertices,
                strand.mStartVtx as usize,
            ));
            // The bend shader reads multiplier[floor(3 * fraction) + 1] for vertices between the
            // root and the tip.
            let fraction = HairSettings_SVertex_mStrandFraction(
                Array_HairSettings_SVertex_index_const(vertices, strand.mEndVtx as usize - 2),
            );
            if !(length > 0. && (0.0..1.0).contains(&fraction)) {
                return Err(HairError::InvalidStrand);
            }
        }
        Ok(())
    }
}

impl Strands {
    fn new<P: Copy + Into<[f32; 3]>>(
        strands: &[&[P]],
        settings: &GroomSettings,
    ) -> Result<Self, HairError> {
        let longest = strands.iter().map(|strand| strand.len()).max().unwrap_or(0);
        if longest > 255 || strands.iter().any(|strand| strand.len() < 2) || longest == 0 {
            return Err(HairError::InvalidStrand);
        }
        // Dispatches round the transposed buffer up to groups of 64 threads with 32-bit arithmetic.
        if strands.len() > (u32::MAX - 63) as usize / longest {
            return Err(HairError::TooManyVertices);
        }
        let count = strands.iter().map(|strand| strand.len()).sum();
        check_count(count)?;
        let materials = &settings.strand_materials;
        if !(materials.is_empty() || materials.len() == strands.len())
            || materials
                .iter()
                .max()
                .map_or(0, |&index| usize::from(index))
                >= settings.materials.len()
            || settings.materials.len() > 256
        {
            return Err(HairError::InvalidMaterial);
        }
        crate::initialize();
        // SAFETY: `initialize` registered Jolt's allocator.
        let defaults = unsafe { HairSettings_SVertexData::defaults() };
        let mut vertices = Vec::with_capacity(count);
        let mut ranges = Vec::with_capacity(strands.len());
        for (i, &strand) in strands.iter().enumerate() {
            let start = vertices.len();
            let mut previous = None::<[f32; 3]>;
            let mut length = 0.0;
            for &sample in strand {
                let point = sample.into();
                if let Some(last) = previous {
                    let edge = delta(point, last);
                    let segment = dot(edge, edge).sqrt();
                    length += segment;
                    if !length.is_finite() || segment == 0.0 {
                        return Err(HairError::InvalidStrand);
                    }
                }
                vertices.push(HairSettings_SVertexData {
                    mPosition: point,
                    mInvMass: if previous.is_none() { 0. } else { 1. },
                    ..defaults
                });
                previous = Some(point);
            }
            ranges.push(HairSettings_SStrandData {
                mStartVtx: start as u32,
                mEndVtx: vertices.len() as u32,
                mMaterialIndex: materials.get(i).copied().map_or(0, u32::from),
            });
        }
        Ok(Self { vertices, ranges })
    }

    /// Replaces the contents of two live arrays.
    unsafe fn write(
        self,
        vertices: *mut Array_HairSettings_SVertex,
        ranges: *mut Array_HairSettings_SStrand,
    ) {
        // SAFETY: The caller passes live arrays.
        unsafe {
            Array_HairSettings_SVertex_write(vertices, self.vertices.as_ptr(), self.vertices.len());
            Array_HairSettings_SStrand_write(ranges, self.ranges.as_ptr(), self.ranges.len());
        }
    }
}

impl Scalp {
    /// Copies the scalp to live settings. Returns the matrices of the joints in the rest pose.
    unsafe fn write(&self, settings: *mut HairSettings) -> Result<Vec<[f32; 16]>, HairError> {
        let mut triangles = Vec::with_capacity(self.triangles.len());
        for &indices in &self.triangles {
            let mut corners = [[0.; 3]; 3];
            for (corner, index) in corners.iter_mut().zip(indices) {
                *corner = *self
                    .vertices
                    .get(index as usize)
                    .ok_or(HairError::InvalidScalp)?;
            }
            if has_area(corners) {
                triangles.push(IndexedTriangleNoMaterialData { mIdx: indices });
            }
        }
        if triangles.is_empty()
            || u32::try_from(self.vertices.len()).is_err()
            || triangles.len() > (u32::MAX / 3) as usize
            || !self.vertices.iter().flatten().all(|x| x.is_finite())
        {
            return Err(HairError::InvalidScalp);
        }
        // SAFETY: The caller passes live settings. Jolt copies the arrays.
        unsafe {
            Array_Float3_write(
                HairSettings_mScalpVertices(settings),
                self.vertices.as_ptr(),
                self.vertices.len(),
            );
            Array_IndexedTriangleNoMaterial_write(
                HairSettings_mScalpTriangles(settings),
                triangles.as_ptr(),
                triangles.len(),
            );
        }
        let Some(skin) = &self.skin else {
            return Ok(Vec::new());
        };
        let per_vertex = skin.weights.len() / self.vertices.len();
        let weights: Vec<_> = skin
            .weights
            .iter()
            .map(|weight| HairSettings_SkinWeightData {
                mJointIdx: weight.joint,
                mWeight: weight.weight,
            })
            .collect();
        if per_vertex == 0
            || per_vertex * self.vertices.len() != weights.len()
            || u32::try_from(weights.len()).is_err()
            || !weights.iter().all(|weight| {
                nonnegative(weight.mWeight)
                    && (weight.mJointIdx as usize) < skin.inverse_binds.len()
            })
        {
            return Err(HairError::InvalidScalp);
        }
        let joints: Vec<[f32; 16]> = skin
            .inverse_binds
            .iter()
            .map(|matrix| {
                // SAFETY: Jolt reads one matrix and writes another.
                read(|inverse| unsafe { Mat44_Inversed_into(matrix, inverse) })
            })
            .collect();
        if !joints.iter().flatten().all(|x| x.is_finite()) {
            return Err(HairError::InvalidScalp);
        }
        // SAFETY: As above.
        unsafe {
            Array_Mat44_write(
                HairSettings_mScalpInverseBindPose(settings),
                skin.inverse_binds.as_ptr(),
                skin.inverse_binds.len(),
            );
            Array_HairSettings_SkinWeight_write(
                HairSettings_mScalpSkinWeights(settings),
                weights.as_ptr(),
                weights.len(),
            );
            HairSettings_set_mScalpNumSkinWeightsPerVertex(settings, per_vertex as u32);
        }
        Ok(joints)
    }
}

/// Whether Jolt can compute the normal of a triangle.
fn has_area([a, b, c]: [[f32; 3]; 3]) -> bool {
    let normal = cross(delta(b, a), delta(c, a));
    let squared = dot(normal, normal);
    squared > 0. && squared.is_finite()
}
