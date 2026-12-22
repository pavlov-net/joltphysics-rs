use crate::{
    Activation, MotionQuality, ObjectLayer, Position, Real, Rotation, ShapeError, Vector,
    callbacks::Panics,
    jobs::{Jobs, Workers},
    math::{invertible, nonnegative, read, to_array, to_rotation, to_vector},
    sys::*,
};
use std::{
    fmt, ptr,
    sync::{Arc, OnceLock},
};

const STATIC: ObjectLayer = 0;
pub(crate) const MOVING: ObjectLayer = 1;

// Cloth divides by the square of its substep, at up to u32::MAX - 1 substeps per step.
// The quotient stays finite above this duration.
const MIN_STEP: f32 = 1e-9;

// Contact constraints dominate the scratch memory of a step. Jolt reserves this many bytes
// for each one it can hold, regardless of how many contacts there are.
const SCRATCH_PER_CONTACT: u32 = 520;
const SCRATCH_BASE: u32 = 4 << 20;
const SCRATCH_LIMIT: u32 = 64 << 20;

/// How the simulation moves a body.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Motion {
    /// Never moves.
    Static,
    /// Moves only by its velocity. Forces and collisions don't affect it.
    Kinematic,
    /// Responds to forces and collisions.
    Dynamic,
}

impl From<Motion> for EMotionType {
    fn from(motion: Motion) -> Self {
        match motion {
            Motion::Static => Self::Static,
            Motion::Kinematic => Self::Kinematic,
            Motion::Dynamic => Self::Dynamic,
        }
    }
}

/// Why an operation on a world failed.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum Error {
    /// A position is not finite.
    InvalidPosition,
    /// A rotation is not a unit quaternion.
    InvalidRotation,
    /// The operation doesn't support this type of body or motion.
    InvalidMotion,
    /// A friction or restitution is negative or not finite.
    InvalidMaterial,
    /// A scalar, vector or identifier is invalid.
    InvalidValue,
    /// A layer is outside the world's collision tables.
    InvalidLayer,
    /// A capacity of the world is outside Jolt's limits.
    InvalidCapacity,
    /// This shape has no usable mass or thickness for the body or character.
    InvalidShape,
    /// A soft body mesh has invalid indices, geometry or masses.
    InvalidMesh,
    /// The shape itself could not be created.
    Shape(ShapeError),
    /// A joint is missing, or its type doesn't support the operation.
    InvalidJoint,
    /// A ragdoll was removed or belongs to another world.
    InvalidRagdoll,
    /// A saved state doesn't match the world.
    InvalidState,
    /// A vehicle is missing, or its type doesn't support the operation.
    InvalidVehicle,
    /// The world already holds its maximum number of bodies.
    BodyLimit,
    /// The duration or number of substeps is out of range.
    InvalidTimeStep,
    /// The step completed, but ran out of space for some contacts.
    Update(EPhysicsUpdateError),
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::InvalidRotation => "rotation must be a normalized quaternion",
            Self::InvalidMotion => "body type or motion is incompatible with this operation",
            Self::InvalidMaterial => "invalid friction or restitution",
            Self::InvalidValue => "invalid scalar or vector",
            Self::InvalidLayer => "layer is outside the configured collision tables",
            Self::InvalidCapacity => "invalid body, contact, lock or worker count",
            Self::InvalidPosition => "position must be finite",
            Self::InvalidShape => "shape is unsuitable for this body or character",
            Self::InvalidMesh => "invalid soft body geometry or inverse mass",
            Self::Shape(error) => return error.fmt(f),
            Self::InvalidJoint => "joint is missing or doesn't support this operation",
            Self::InvalidRagdoll => "ragdoll was removed or belongs to another world",
            Self::InvalidState => "saved state doesn't match the world",
            Self::InvalidVehicle => "vehicle is missing or doesn't support this operation",
            Self::BodyLimit => "world has no remaining body slots",
            Self::InvalidTimeStep => "invalid time step or substep count",
            Self::Update(flags) => return write!(f, "Jolt update reported {flags:?}"),
        })
    }
}

impl std::error::Error for Error {}

impl From<ShapeError> for Error {
    fn from(error: ShapeError) -> Self {
        Self::Shape(error)
    }
}

/// A stable identity for one body in one world. Removing a body invalidates all its handles.
#[derive(Clone)]
pub struct BodyId(Arc<BodyHandle>);

struct BodyHandle {
    bits: u32,
    index: u32,
    epoch: u64,
}

impl BodyId {
    /// Slot number, reused after removal.
    pub fn index(&self) -> u32 {
        self.0.index
    }

    /// The native ID, which combines the slot and a sequence number. Jolt's sequence wraps after
    /// 256 uses.
    pub fn bits(&self) -> u32 {
        self.0.bits
    }
}

impl fmt::Debug for BodyId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_tuple("BodyId").field(&self.bits()).finish()
    }
}

impl PartialEq for BodyId {
    fn eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.0, &other.0)
    }
}
impl Eq for BodyId {}
impl std::hash::Hash for BodyId {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        ptr::hash(Arc::as_ptr(&self.0), state);
    }
}

/// Object layers are indices into `broad_phase_layers`. Each entry selects a broad-phase tree.
/// Only object-layer pairs in `collision_pairs` participate in simulation. Queries can still find all layers.
#[derive(Debug, Clone)]
pub struct WorldSettings {
    /// Maximum number of bodies.
    pub max_bodies: u32,
    /// Maximum number of nearby pairs of bodies per step. Jolt ignores any others.
    pub max_body_pairs: u32,
    /// Maximum number of contacts per step. Jolt ignores any others.
    pub max_contact_constraints: u32,
    /// Zero lets Jolt choose the lock count.
    pub body_mutexes: u32,
    /// The threads that help the calling thread with a step.
    pub workers: Workers,
    /// The broad-phase tree for each object layer.
    pub broad_phase_layers: Vec<u8>,
    /// Pairs of object layers that collide, in either order.
    pub collision_pairs: Vec<(ObjectLayer, ObjectLayer)>,
}

impl Default for WorldSettings {
    fn default() -> Self {
        Self {
            max_bodies: 65_536,
            max_body_pairs: 65_536,
            max_contact_constraints: 10_240,
            body_mutexes: 0,
            workers: Workers::None,
            broad_phase_layers: vec![0, 1],
            collision_pairs: vec![(STATIC, MOVING), (MOVING, MOVING)],
        }
    }
}

/// The position is the shape origin, which can differ from the center of mass.
#[derive(Debug, Clone, Copy)]
pub struct BodySettings {
    /// Initial world position.
    pub position: Position,
    /// Unit quaternion, in XYZW order with array math.
    pub rotation: Rotation,
    /// How the simulation moves the body.
    pub motion: Motion,
    /// The object layer used for collisions.
    pub layer: ObjectLayer,
    /// Whether the body starts awake.
    pub activation: Activation,
    /// How to detect collisions while the body moves.
    pub motion_quality: MotionQuality,
    /// A value of your own to store with the body.
    pub user_data: u64,
    /// Report contacts without responding to them.
    pub sensor: bool,
    /// Whether the body can fall asleep when it comes to rest.
    pub allow_sleeping: bool,
    /// Multiplier for gravity on this body.
    pub gravity_factor: f32,
    /// Friction coefficient, zero or more.
    pub friction: f32,
    /// Bounciness, normally from zero through one.
    pub restitution: f32,
    /// Initial velocity of the center of mass, in meters per second.
    pub linear_velocity: Vector,
    /// Initial angular velocity in radians per second.
    pub angular_velocity: Vector,
    /// Fraction of the linear velocity lost per second.
    pub linear_damping: f32,
    /// Fraction of the angular velocity lost per second.
    pub angular_damping: f32,
    /// Speed limit in meters per second.
    pub max_linear_velocity: f32,
    /// Speed limit in radians per second.
    pub max_angular_velocity: f32,
    /// Kilograms. None uses the density of the shape.
    pub mass: Option<f32>,
    /// How hard the body is to rotate. None derives it from the shape and the mass. A mesh, plane or
    /// height field has neither, so a body that moves with one needs both. It collides with convex
    /// shapes only.
    pub inertia: Option<Inertia>,
    /// The world axes along and around which a dynamic body can move.
    pub degrees_of_freedom: DegreesOfFreedom,
    /// Let a static body become kinematic or dynamic later.
    pub allow_motion_change: bool,
    /// Let a kinematic body collide with static and other kinematic bodies. Sensors use this to
    /// detect them.
    pub collide_kinematic_vs_non_dynamic: bool,
    /// Simulate the wobble of a spinning body with uneven inertia, such as a thrown racket.
    pub gyroscopic_force: bool,
    /// Avoid collisions with the internal edges of meshes and compounds, at some cost.
    pub enhanced_internal_edge_removal: bool,
    /// Merge contacts that share a normal, if the other body allows it too. A merged contact reports
    /// only the sub-shapes that touch most deeply, so turn this off if you use the materials or
    /// parts of contacts.
    pub merge_contacts: bool,
}

/// Resistance to rotation around the center of mass. [`World::set_shape`] replaces it with that of
/// the new shape.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Inertia {
    /// Moments of inertia around the principal axes, in kg m². One that is much smaller than the
    /// largest loses precision, because Jolt stores them in one `f32` tensor first.
    pub moments: Vector,
    /// Orientation of the principal axes relative to the body. A unit quaternion, in XYZW order
    /// with array math.
    pub axes: Rotation,
}

impl Inertia {
    /// Creates an inertia from its moments and the orientation of their axes. The rotation is in
    /// XYZW order.
    pub fn new(moments: impl Into<[f32; 3]>, axes: impl Into<[f32; 4]>) -> Self {
        Self {
            moments: to_vector(moments.into()),
            axes: to_rotation(axes.into()),
        }
    }

    /// The tensor in the space of the body, in column-major order.
    fn tensor(self) -> Result<[f32; 16], Error> {
        let moments = to_array(self.moments);
        let axes = checked_rotation(self.axes)?;
        if !moments.into_iter().all(invertible) {
            return Err(Error::InvalidValue);
        }
        // SAFETY: The arguments outlive the calls, and the quaternion is normalized.
        let tensor = unsafe {
            let rotation = read(|m| Mat44_sRotation_Quat_into(&raw const axes, m));
            let scaled = read(|m| Mat44_PreScaled_into(&raw const rotation, &raw const moments, m));
            read(|m| {
                Mat44_Multiply3x3RightTransposed_into(&raw const scaled, &raw const rotation, m);
            })
        };
        Ok(tensor)
    }
}

/// The world axes along and around which a dynamic body can move. Combine them with `|`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DegreesOfFreedom(EAllowedDOFs);

impl DegreesOfFreedom {
    /// Free movement and rotation.
    pub const ALL: Self = Self(EAllowedDOFs::All);
    /// Move in the X and Y directions and rotate around Z, as in a 2D game.
    pub const PLANE_2D: Self = Self(EAllowedDOFs::Plane2D);
    /// Move along X.
    pub const TRANSLATION_X: Self = Self(EAllowedDOFs::TranslationX);
    /// Move along Y.
    pub const TRANSLATION_Y: Self = Self(EAllowedDOFs::TranslationY);
    /// Move along Z.
    pub const TRANSLATION_Z: Self = Self(EAllowedDOFs::TranslationZ);
    /// Rotate around X.
    pub const ROTATION_X: Self = Self(EAllowedDOFs::RotationX);
    /// Rotate around Y.
    pub const ROTATION_Y: Self = Self(EAllowedDOFs::RotationY);
    /// Rotate around Z.
    pub const ROTATION_Z: Self = Self(EAllowedDOFs::RotationZ);
}

impl std::ops::BitOr for DegreesOfFreedom {
    type Output = Self;

    fn bitor(self, other: Self) -> Self {
        Self(EAllowedDOFs(self.0.0 | other.0.0))
    }
}

impl BodySettings {
    /// Uses Jolt's defaults, in the default static or moving layer.
    pub fn new(position: impl Into<[Real; 3]>, motion: Motion) -> Self {
        let position = position.into();
        let rotation = [0., 0., 0., 1.];
        let fixed = motion == Motion::Static;
        Self {
            position: crate::math::to_position(position),
            rotation: to_rotation(rotation),
            motion,
            layer: if fixed { STATIC } else { MOVING },
            activation: if fixed {
                Activation::DontActivate
            } else {
                Activation::Activate
            },
            motion_quality: MotionQuality::Discrete,
            user_data: 0,
            sensor: false,
            allow_sleeping: true,
            gravity_factor: 1.,
            friction: 0.2,
            restitution: 0.,
            linear_velocity: Vector::default(),
            angular_velocity: Vector::default(),
            linear_damping: 0.05,
            angular_damping: 0.05,
            max_linear_velocity: 500.,
            max_angular_velocity: 0.25 * std::f32::consts::PI * 60.,
            mass: None,
            inertia: None,
            degrees_of_freedom: DegreesOfFreedom::ALL,
            allow_motion_change: false,
            collide_kinematic_vs_non_dynamic: false,
            gyroscopic_force: false,
            enhanced_internal_edge_removal: false,
            merge_contacts: true,
        }
    }
}

// The native pair table uses quadratic storage and 32-bit triangular indices.
// Use only the enabled pairs, even when object layers are 32 bits wide.
struct LayerRules {
    pairs: Vec<(ObjectLayer, ObjectLayer)>,
    trees: Vec<(ObjectLayer, u8)>,
}

impl LayerRules {
    fn new(mapping: &[u8], mut pairs: Vec<(ObjectLayer, ObjectLayer)>) -> Self {
        let mut trees = Vec::with_capacity(pairs.len() * 2);
        for (a, b) in &mut pairs {
            trees.push((*a, mapping[*b as usize]));
            trees.push((*b, mapping[*a as usize]));
            if *a > *b {
                std::mem::swap(a, b);
            }
        }
        pairs.sort_unstable();
        pairs.dedup();
        trees.sort_unstable();
        trees.dedup();
        Self { pairs, trees }
    }

    unsafe extern "C" fn object(
        data: *mut std::ffi::c_void,
        a: ObjectLayer,
        b: ObjectLayer,
    ) -> bool {
        // SAFETY: The world owns these rules and drops them after the filters that use them.
        let rules = unsafe { &*data.cast::<Self>() };
        rules.pairs.binary_search(&(a.min(b), a.max(b))).is_ok()
    }

    unsafe extern "C" fn broad(data: *mut std::ffi::c_void, layer: ObjectLayer, tree: u8) -> bool {
        // SAFETY: The world owns these rules and drops them after the filters that use them.
        let rules = unsafe { &*data.cast::<Self>() };
        rules.trees.binary_search(&(layer, tree)).is_ok()
    }
}

/// The pairs that the next step must test for collisions, even if the bodies hardly moved.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Recheck {
    None,
    /// Those with a body that Jolt has marked.
    Marked,
    All,
}

/// Simulation and removal require exclusive access. Queries use Jolt's locking interfaces.
pub struct World {
    // Characters and ragdolls borrow the system, which in turn borrows the filters. Fields drop in order.
    pub(crate) characters: crate::handles::Store<crate::character::CharacterEntry>,
    // The characters that collide with each other refer to this list.
    pub(crate) crowd: Owned<CharacterVsCharacterCollisionSimple>,
    pub(crate) ragdolls: crate::handles::Store<crate::ragdoll::RagdollEntry>,
    pub(crate) ragdoll_bodies: std::collections::HashMap<u32, crate::RagdollId>,
    pub(crate) next_ragdoll_group: u32,
    pub(crate) structure: crate::state::Structure,
    system: Owned<PhysicsSystem>,
    _layers: Owned<BroadPhaseLayerInterfaceTable>,
    _pairs: Owned<ObjectLayerPairFilter>,
    _filter: Owned<ObjectVsBroadPhaseLayerFilter>,
    _rules: Arc<LayerRules>,
    pub(crate) shape_filter: Option<crate::filter::ShapeFilter>,
    max_substeps: u32,
    pub(crate) allocator: Owned<TempAllocator>,
    jobs: Jobs,
    /// The panics of every callback during a step.
    pub(crate) panics: Arc<Panics>,
    pub(crate) joints: crate::joint::Joints,
    pub(crate) vehicles: crate::handles::Store<crate::vehicle::VehicleEntry>,
    pub(crate) vehicle_bodies: std::collections::HashMap<u32, crate::VehicleId>,
    broad_phase_layers: Vec<u8>,
    body_index_mask: u32,
    slots: Box<[OnceLock<BodyId>]>,
    // The contact cache keys manifolds by native slot and wrapping sequence number.
    pub(crate) epoch: u64,
    pub(crate) retired: std::collections::HashMap<u32, u8>,
    pub(crate) recheck: Recheck,
    /// Counts changes of the shape filter.
    pub(crate) filter_version: u64,
    removals_since_rebuild: usize,
}

// SAFETY: The native body table has a fixed size before publication. Shared insertion publishes a
// handle before the broad phase can return its ID. Removal and simulation require exclusive access.
unsafe impl Send for World {}
// SAFETY: As above.
unsafe impl Sync for World {}

impl Default for World {
    fn default() -> Self {
        Self::new()
    }
}

impl World {
    /// Creates a world with the default settings.
    pub fn new() -> Self {
        Self::with_settings(WorldSettings::default()).expect("valid default world")
    }

    /// Creates a world with custom capacities, threads and collision layers.
    pub fn with_settings(settings: WorldSettings) -> Result<Self, Error> {
        crate::initialize();
        let count = settings.broad_phase_layers.len();
        let Some(&last_tree) = settings.broad_phase_layers.iter().max() else {
            return Err(Error::InvalidLayer);
        };
        // Jolt reserves 0xff and requires the layer count itself to fit below it.
        let trees = u32::from(last_tree) + 1;
        if trees >= u32::from(u8::MAX)
            || count > ObjectLayer::MAX as usize
            || settings
                .collision_pairs
                .iter()
                .any(|&(a, b)| (a.max(b) as usize) >= count)
        {
            return Err(Error::InvalidLayer);
        }
        let workers = settings.workers.count();
        // SAFETY: The settings are within Jolt's limits. The world owns everything the system
        // refers to and drops the system first.
        unsafe {
            if !(1..=PhysicsSystem_cMaxBodiesLimit()).contains(&settings.max_bodies)
                || !(1..=PhysicsSystem_cMaxBodyPairsLimit()).contains(&settings.max_body_pairs)
                || !(1..=PhysicsSystem_cMaxContactConstraintsLimit())
                    .contains(&settings.max_contact_constraints)
                || settings.body_mutexes > 64
                || i32::from(workers) >= PhysicsUpdateContext_cMaxConcurrency()
            {
                return Err(Error::InvalidCapacity);
            }
            let rules = Arc::new(LayerRules::new(
                &settings.broad_phase_layers,
                settings.collision_pairs,
            ));
            let data = Arc::as_ptr(&rules).cast_mut().cast();
            let layers = BroadPhaseLayerInterfaceTable_new(count as u32, trees);
            for (layer, &tree) in settings.broad_phase_layers.iter().enumerate() {
                BroadPhaseLayerInterfaceTable_MapObjectToBroadPhaseLayer(
                    layers.as_ptr(),
                    layer as ObjectLayer,
                    tree,
                );
            }
            let pairs = ObjectLayerPairFilter_from_callbacks(
                data,
                &ObjectLayerPairFilterCallbacks {
                    ShouldCollide: Some(LayerRules::object),
                },
            );
            let filter = ObjectVsBroadPhaseLayerFilter_from_callbacks(
                data,
                &ObjectVsBroadPhaseLayerFilterCallbacks {
                    ShouldCollide: Some(LayerRules::broad),
                },
            );
            let broad = BroadPhaseLayerInterfaceTable_as_BroadPhaseLayerInterface(layers.as_ptr());
            let system = PhysicsSystem_new();
            PhysicsSystem_Init(
                system.as_ptr(),
                settings.max_bodies,
                settings.body_mutexes,
                settings.max_body_pairs,
                settings.max_contact_constraints,
                broad,
                filter.as_ptr(),
                pairs.as_ptr(),
            );
            let max_jobs = JPH_cMaxPhysicsJobs() as u32;
            let panics = Arc::new(Panics::default());
            let jobs = Jobs::new(settings.workers, &panics);
            // Larger requests fall back to the heap.
            let scratch = settings
                .max_contact_constraints
                .saturating_mul(SCRATCH_PER_CONTACT)
                .saturating_add(SCRATCH_BASE)
                .min(SCRATCH_LIMIT);
            let allocator = TempAllocatorImplWithMallocFallback_new(scratch).upcast();
            Ok(Self {
                system,
                _layers: layers,
                _pairs: pairs,
                _filter: filter,
                _rules: rules,
                shape_filter: None,
                // PhysicsUpdateContext retains 12 handles and 10 job arrays per step.
                // Include transient collision and CCD jobs, plus the queue sentinel.
                max_substeps: (max_jobs - 1) / (12 + 12 * (1 + u32::from(workers))),
                jobs,
                panics,
                allocator,
                characters: Default::default(),
                crowd: CharacterVsCharacterCollisionSimple_new(),
                joints: Default::default(),
                vehicles: Default::default(),
                ragdolls: Default::default(),
                ragdoll_bodies: Default::default(),
                next_ragdoll_group: 0,
                structure: crate::state::Structure::new(),
                vehicle_bodies: Default::default(),
                broad_phase_layers: settings.broad_phase_layers,
                body_index_mask: BodyID_cMaxBodyIndex(),
                slots: (0..settings.max_bodies).map(|_| OnceLock::new()).collect(),
                retired: Default::default(),
                recheck: Recheck::None,
                filter_version: 0,
                removals_since_rebuild: 0,
                epoch: 0,
            })
        }
    }

    /// Acceleration in meters per second squared.
    pub fn gravity(&self) -> Vector {
        // SAFETY: The system lives as long as this world.
        to_vector(read(|v| unsafe {
            PhysicsSystem_GetGravity_into(self.as_raw(), v);
        }))
    }

    /// Sets the acceleration in meters per second squared. Sleeping bodies stay asleep.
    pub fn set_gravity(&mut self, gravity: impl Into<[f32; 3]>) -> Result<(), Error> {
        let gravity = checked_vector(gravity)?;
        // SAFETY: The system lives as long as this world. Jolt copies the vector.
        unsafe { PhysicsSystem_SetGravity(self.as_raw(), &raw const gravity) }
        Ok(())
    }

    pub(crate) fn max_bodies(&self) -> usize {
        self.slots.len()
    }

    /// The rigid bodies that are awake, for example to update what moved after a step.
    pub fn active_bodies(&self) -> impl Iterator<Item = &BodyId> {
        // SAFETY: The array has a fixed address and room for every body. Only an exclusive borrow
        // can remove bodies from it, and shared ones append before they raise the count. The
        // bridge asserts that a BodyID holds just these 32 bits.
        let active = unsafe {
            let count = PhysicsSystem_GetNumActiveBodies(self.as_raw(), EBodyType::RigidBody);
            let ids = PhysicsSystem_GetActiveBodiesUnsafe(self.as_raw(), EBodyType::RigidBody);
            if count == 0 {
                &[][..]
            } else {
                std::slice::from_raw_parts(ids.cast::<u32>(), count as usize)
            }
        };
        active.iter().filter_map(|&bits| self.slot(bits))
    }

    /// The number of bodies in this world.
    pub fn body_count(&self) -> u32 {
        // SAFETY: The system lives as long as this world.
        unsafe { PhysicsSystem_GetNumBodies(self.as_raw()) }
    }

    /// Rebuild the broad-phase trees after bulk loading bodies.
    pub fn optimize_broad_phase(&mut self) {
        // SAFETY: The system lives as long as this world. The exclusive borrow excludes queries.
        unsafe { PhysicsSystem_OptimizeBroadPhase(self.as_raw()) }
        self.removals_since_rebuild = 0;
    }

    // Removing a leaf leaves the internal nodes behind. Bound the number of
    // abandoned paths, even when a world never steps or a layer is never updated.
    fn record_removal(&mut self) {
        self.removals_since_rebuild += 1;
        if self.removals_since_rebuild == self.slots.len() {
            self.optimize_broad_phase();
        }
    }

    pub(crate) fn prepare_layer_change(&mut self, body: &BodyId, layer: ObjectLayer) {
        // SAFETY: `id` panics unless the body is live in this world.
        let old = unsafe { BodyInterface_GetObjectLayer(self.bodies_mut(), self.id(body)) };
        if self.broad_phase_layers[old as usize] != self.broad_phase_layers[layer as usize] {
            self.record_removal();
        }
    }

    pub(crate) fn check_layer(&self, layer: ObjectLayer) -> Result<(), Error> {
        if (layer as usize) < self.broad_phase_layers.len() {
            Ok(())
        } else {
            Err(Error::InvalidLayer)
        }
    }

    /// Borrow the native system until this world is dropped. Raw operations must
    /// preserve the world's bodies, filters and global Jolt registration.
    pub fn as_raw(&self) -> *mut PhysicsSystem {
        self.system.as_ptr()
    }

    /// Advances one collision step. Update errors report lost contacts after the step.
    pub fn step(&mut self, seconds: f32) -> Result<(), Error> {
        self.step_with_substeps(seconds, 1)
    }

    /// Maximum collision steps per update within the native job and barrier capacities.
    pub fn max_substeps(&self) -> u32 {
        self.max_substeps
    }

    /// Substeps shorter than a nanosecond are rejected, except for a duration of zero.
    pub fn step_with_substeps(&mut self, seconds: f32, steps: u16) -> Result<(), Error> {
        let result = self.update(seconds, steps);
        self.resume_panic();
        result
    }

    /// Steps the world, and leaves any panics for the caller to resume.
    pub(crate) fn update(&mut self, seconds: f32, steps: u16) -> Result<(), Error> {
        if !nonnegative(seconds)
            || steps == 0
            || u32::from(steps) > self.max_substeps
            || (seconds > 0. && seconds / f32::from(steps) < MIN_STEP)
        {
            return Err(Error::InvalidTimeStep);
        }
        // SAFETY: The world owns every object passed here and is borrowed exclusively. Jolt
        // finishes its jobs before it returns.
        let flags = unsafe {
            let settings = PhysicsSystem_GetPhysicsSettings(self.as_raw()).cast_mut();
            let recheck =
                self.recheck == Recheck::All && PhysicsSettings_mUseBodyPairContactCache(settings);
            if recheck {
                PhysicsSettings_set_mUseBodyPairContactCache(settings, false);
            }
            let flags = PhysicsSystem_Update(
                self.as_raw(),
                seconds,
                i32::from(steps),
                self.allocator.as_ptr(),
                self.jobs.as_ptr(),
            );
            self.jobs.finish();
            if recheck {
                PhysicsSettings_set_mUseBodyPairContactCache(settings, true);
            }
            flags
        };
        // A zero-duration update rebuilds the broad phase but keeps the contact cache.
        if seconds > 0.0 {
            self.epoch = self.epoch.wrapping_add(1);
            self.retired.clear();
            self.recheck = Recheck::None;
        }
        if flags == EPhysicsUpdateError::None {
            Ok(())
        } else {
            Err(Error::Update(flags))
        }
    }

    /// Returns the body origin. For cloth, Jolt recenters it on the vertex bounds.
    ///
    /// # Panics
    /// Panics if the identifier belongs to a different world.
    pub fn position(&self, body: &BodyId) -> Position {
        // SAFETY: `id` panics unless the body is live in this world.
        crate::math::to_position(read(|p| unsafe {
            BodyInterface_GetPosition_into(self.bodies(), self.id(body), p);
        }))
    }

    /// Returns the body origin and orientation under one body lock.
    ///
    /// # Panics
    /// Panics if the identifier belongs to a different world.
    pub fn pose(&self, body: &BodyId) -> (Position, Rotation) {
        let mut position = [0.; 3];
        let mut rotation = [0.; 4];
        // SAFETY: `id` panics unless the body is live in this world.
        unsafe {
            BodyInterface_GetPositionAndRotation(
                self.bodies(),
                self.id(body),
                &raw mut position,
                &raw mut rotation,
            );
        }
        (crate::math::to_position(position), to_rotation(rotation))
    }

    /// World-space orientation, in XYZW order with array math.
    pub fn rotation(&self, body: &BodyId) -> Rotation {
        // SAFETY: `id` panics unless the body is live in this world.
        to_rotation(read(|q| unsafe {
            BodyInterface_GetRotation_into(self.bodies(), self.id(body), q);
        }))
    }

    /// Velocity of the center of mass, in meters per second.
    pub fn linear_velocity(&self, body: &BodyId) -> Vector {
        // SAFETY: `id` panics unless the body is live in this world.
        to_vector(read(|v| unsafe {
            BodyInterface_GetLinearVelocity_into(self.bodies(), self.id(body), v);
        }))
    }

    /// Checks the rigid-body contact cache from the last step. At least one of
    /// the two bodies must have been active for a contact to be detected.
    ///
    /// # Panics
    /// Panics if either identifier belongs to a different world.
    pub fn were_in_contact(&self, first: &BodyId, second: &BodyId) -> bool {
        let (a, b) = (self.id(first), self.id(second));
        // SAFETY: `id` checked both bodies.
        unsafe { PhysicsSystem_WereBodiesInContact(self.as_raw(), a, b) }
    }

    /// The part of a body's compound shape that holds a sub-shape from a query, as an index into
    /// the parts it was created from. For nested compounds, this is a part of the outermost one.
    /// None if the shape isn't a compound, or has changed so that the ID is no longer valid. A
    /// compound of a single part doesn't count, so this looks inside that part.
    ///
    /// # Panics
    /// Panics if the identifier belongs to a different world.
    pub fn part(&self, body: &BodyId, sub_shape: u32) -> Option<u32> {
        // SAFETY: `id` panics unless the body is live in this world. The reference keeps its shape
        // alive.
        unsafe {
            let shape = BodyInterface_GetShape(self.bodies(), self.id(body));
            crate::shape::part(RefConst_Shape_GetPtr(shape.as_ptr()), sub_shape)
        }
    }

    /// Resolve an ID reported by a native callback against the current occupants.
    /// Retain the returned handle for later use. Native sequence numbers wrap.
    pub fn body_id_from_bits(&self, bits: u32) -> Option<BodyId> {
        self.slot(bits).cloned()
    }

    fn slot(&self, bits: u32) -> Option<&BodyId> {
        let index = bits & self.body_index_mask;
        self.slots
            .get(index as usize)?
            .get()
            .filter(|handle| handle.bits() == bits)
    }

    /// Returns false for a removed body or a handle from another world.
    pub fn contains(&self, body: &BodyId) -> bool {
        self.slots
            .get(body.index() as usize)
            .and_then(OnceLock::get)
            == Some(body)
    }

    /// Removes a body and frees its slot. Returns false if the body is no longer present.
    pub fn remove(&mut self, body: &BodyId) -> bool {
        if !self.contains(body) {
            return false;
        }
        if let Some(ragdoll) = self.ragdoll_of(body) {
            self.release_ragdoll(&ragdoll);
        }
        self.remove_body_joints(body);
        if let Some(vehicle) = self.vehicle_of(body) {
            self.remove_vehicle(&vehicle);
        }
        let index = body.index();
        // SAFETY: `contains` checked the body, its joints are gone and the world is borrowed
        // exclusively.
        unsafe {
            let interface = self.bodies_mut();
            BodyInterface_RemoveBody(interface, body.bits());
            let sequence = BodyID_GetSequenceNumber(body.bits());
            if body.0.epoch != self.epoch {
                self.retired.insert(index, sequence);
            }
            if self.retired.get(&index) == Some(&sequence.wrapping_add(1)) {
                // Consume the cached ID while the slot is private. Invalidating the
                // pair cache alone still lets Jolt reuse the old contact manifold.
                let detached = BodyInterface_UnassignBodyID(interface, body.bits());
                let reserved = BodyID_new_u32_u8(index, sequence.wrapping_add(1));
                assert!(BodyInterface_AssignBodyID_Body_BodyID(
                    interface, detached, reserved
                ));
                BodyInterface_DestroyBody(interface, reserved);
            } else {
                BodyInterface_DestroyBody(interface, body.bits());
            }
        }
        self.slots[index as usize].take();
        self.structure_changed();
        self.record_removal();
        true
    }

    /// The native ID of a body that is live in this world.
    pub(crate) fn id(&self, body: &BodyId) -> u32 {
        assert!(self.contains(body), "foreign or removed body");
        body.bits()
    }

    /// Adds a sphere with default settings.
    pub fn add_sphere(
        &self,
        center: impl Into<[Real; 3]>,
        radius: f32,
        motion: Motion,
    ) -> Result<BodyId, Error> {
        self.add_body(
            &crate::Shape::sphere(radius)?,
            BodySettings::new(center, motion),
        )
    }

    /// Adds an axis-aligned box with sharp corners.
    pub fn add_box(
        &self,
        center: impl Into<[Real; 3]>,
        half_extents: impl Into<[f32; 3]>,
        motion: Motion,
    ) -> Result<BodyId, Error> {
        self.add_body(
            &crate::Shape::cuboid(half_extents)?,
            BodySettings::new(center, motion),
        )
    }

    /// Adds a rigid body. Jolt retains its own reference to the shape.
    pub fn add_body(&self, shape: &crate::Shape, settings: BodySettings) -> Result<BodyId, Error> {
        self.check_layer(settings.layer)?;
        let data = body_data(shape, &settings)?;
        // SAFETY: Jolt copies the settings and retains the shape. `CreateBody` returns null or a
        // new body.
        unsafe {
            let native = BodyCreationSettings_from_data(&raw const data);
            BodyCreationSettings_SetShape(native.as_ptr(), shape.as_raw());
            let interface = self.bodies();
            self.publish(
                interface,
                BodyInterface_CreateBody(interface, native.as_ptr()),
                settings.activation,
            )
        }
    }

    pub(crate) unsafe fn insert_soft_body(
        &self,
        settings: *const SoftBodyCreationSettings,
        activation: Activation,
    ) -> Result<BodyId, Error> {
        // SAFETY: The caller supplies live settings. `CreateSoftBody` returns null or a new body.
        unsafe {
            let interface = self.bodies();
            self.publish(
                interface,
                BodyInterface_CreateSoftBody(interface, settings),
                activation,
            )
        }
    }

    unsafe fn publish(
        &self,
        interface: *mut BodyInterface,
        body: *mut Body,
        activation: Activation,
    ) -> Result<BodyId, Error> {
        if body.is_null() {
            return Err(Error::BodyLimit);
        }
        // SAFETY: The body is new, so nothing else can remove it. Its handle is stored before the
        // broad phase can return its ID.
        unsafe {
            let handle = self.register(Body_GetID(body));
            BodyInterface_AddBody(interface, handle.bits(), activation.into());
            Ok(handle)
        }
    }

    /// Stores the handle of a new body that isn't in the broad phase yet.
    pub(crate) fn register(&self, bits: u32) -> BodyId {
        let index = bits & self.body_index_mask;
        let handle = BodyId(Arc::new(BodyHandle {
            index,
            bits,
            epoch: self.epoch,
        }));
        self.slots[index as usize]
            .set(handle.clone())
            .expect("Jolt allocated an occupied slot");
        self.structure_changed();
        handle
    }
}

/// Checks the settings against the shape, and converts them. The caller checks the layer.
pub(crate) fn body_data(
    shape: &crate::Shape,
    settings: &BodySettings,
) -> Result<BodyCreationSettingsData, Error> {
    let moves = settings.motion != Motion::Static || settings.allow_motion_change;
    // Otherwise the shape supplies what is missing.
    if moves && (settings.mass.is_none() || settings.inertia.is_none()) {
        if shape.must_be_static() {
            return Err(Error::InvalidMotion);
        }
        shape.check_mass()?;
    }
    // SAFETY: The handle keeps the shape alive.
    unsafe {
        Sweep {
            dynamic: settings.motion == Motion::Dynamic,
            sensor: settings.sensor,
            linear_cast: settings.motion_quality == MotionQuality::LinearCast,
            shape: shape.as_raw(),
        }
        .check()?;
    }
    if !settings.gravity_factor.is_finite()
        || ![
            settings.linear_damping,
            settings.angular_damping,
            settings.max_linear_velocity,
            settings.max_angular_velocity,
        ]
        .into_iter()
        .all(nonnegative)
        || settings.mass.is_some_and(|mass| !invertible(mass))
        || settings.degrees_of_freedom.0 == EAllowedDOFs::None
    {
        return Err(Error::InvalidValue);
    }
    check_material(settings.friction)?;
    check_material(settings.restitution)?;
    // SAFETY: Creating the world registered Jolt's allocator.
    let mut data = BodyCreationSettingsData {
        mPosition: checked_position(settings.position)?,
        mRotation: checked_rotation(settings.rotation)?,
        mLinearVelocity: limited(settings.linear_velocity, settings.max_linear_velocity)?,
        mAngularVelocity: limited(settings.angular_velocity, settings.max_angular_velocity)?,
        mUserData: settings.user_data,
        mObjectLayer: settings.layer,
        mMotionType: settings.motion.into(),
        mAllowedDOFs: settings.degrees_of_freedom.0,
        mAllowDynamicOrKinematic: settings.allow_motion_change,
        mIsSensor: settings.sensor,
        mCollideKinematicVsNonDynamic: settings.collide_kinematic_vs_non_dynamic,
        mApplyGyroscopicForce: settings.gyroscopic_force,
        mMotionQuality: settings.motion_quality.into(),
        mEnhancedInternalEdgeRemoval: settings.enhanced_internal_edge_removal,
        mUseManifoldReduction: settings.merge_contacts,
        mAllowSleeping: settings.allow_sleeping,
        mFriction: settings.friction,
        mRestitution: settings.restitution,
        mLinearDamping: settings.linear_damping,
        mAngularDamping: settings.angular_damping,
        mMaxLinearVelocity: settings.max_linear_velocity,
        mMaxAngularVelocity: settings.max_angular_velocity,
        mGravityFactor: settings.gravity_factor,
        ..unsafe { BodyCreationSettingsData::defaults() }
    };
    if let Some(inertia) = settings.inertia {
        data.mOverrideMassProperties = EOverrideMassProperties::MassAndInertiaProvided;
        data.mMassPropertiesOverride = MassPropertiesData {
            mMass: settings.mass.unwrap_or_else(|| shape.mass()),
            mInertia: inertia.tensor()?,
        };
    } else if let Some(mass) = settings.mass {
        data.mOverrideMassProperties = EOverrideMassProperties::CalculateInertia;
        data.mMassPropertiesOverride.mMass = mass;
    }
    Ok(data)
}

/// Clamps a velocity, because creating a body with one above its limit trips an assertion in Jolt.
fn limited(velocity: impl Into<[f32; 3]>, max: f32) -> Result<[f32; 3], Error> {
    let v = checked_vector(velocity)?;
    // Stay just below the limit, so that rounding can't exceed it.
    let max = f64::from(max) * (1. - 1e-6);
    let length = v.iter().map(|&x| f64::from(x).powi(2)).sum::<f64>().sqrt();
    if length <= max {
        return Ok(v);
    }
    Ok(v.map(|x| (f64::from(x) * max / length) as f32))
}

/// The body state that decides whether Jolt sweeps its shape during a step.
pub(crate) struct Sweep {
    pub dynamic: bool,
    pub sensor: bool,
    pub linear_cast: bool,
    pub shape: *const Shape,
}

impl Sweep {
    /// A swept shape needs an inner radius. The shape pointer must be live.
    pub(crate) unsafe fn check(&self) -> Result<(), Error> {
        let swept = self.dynamic && !self.sensor && self.linear_cast;
        // SAFETY: The caller supplies a live shape.
        if !swept || unsafe { Shape_GetInnerRadius(self.shape) } > 0. {
            Ok(())
        } else {
            Err(Error::InvalidShape)
        }
    }
}

pub(crate) fn check(valid: bool) -> Result<(), Error> {
    if valid {
        Ok(())
    } else {
        Err(Error::InvalidValue)
    }
}

pub(crate) fn check_material(value: f32) -> Result<(), Error> {
    if nonnegative(value) {
        Ok(())
    } else {
        Err(Error::InvalidMaterial)
    }
}

pub(crate) fn checked_rotation(q: impl Into<[f32; 4]>) -> Result<[f32; 4], Error> {
    let q = q.into();
    let length_squared: f32 = q.iter().map(|x| x * x).sum();
    if (length_squared - 1.).abs() <= 1e-5 {
        Ok(q)
    } else {
        Err(Error::InvalidRotation)
    }
}

pub(crate) fn checked_position(p: impl Into<[Real; 3]>) -> Result<[Real; 3], Error> {
    let p = p.into();
    if p.into_iter().all(Real::is_finite) {
        Ok(p)
    } else {
        Err(Error::InvalidPosition)
    }
}

pub(crate) fn checked_vector(v: impl Into<[f32; 3]>) -> Result<[f32; 3], Error> {
    let v = v.into();
    if v.into_iter().all(f32::is_finite) {
        Ok(v)
    } else {
        Err(Error::InvalidValue)
    }
}
