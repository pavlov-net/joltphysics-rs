use crate::{
    Activation, MotionQuality, ObjectLayer, Position, Real, Rotation, ShapeError, Vector,
    math::{NativePosition, make_position, nonnegative, read, set_position},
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
    /// Borrows the native ID until the last clone of this handle is dropped.
    pub fn as_raw(&self) -> *const BodyID {
        // The bridge asserts that BodyID holds just these 32 bits.
        ptr::from_ref(&self.0.bits).cast()
    }

    /// Slot number, reused after removal.
    pub fn index(&self) -> u32 {
        self.0.index
    }

    /// Native slot and sequence number. Jolt's sequence wraps after 256 uses.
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
    /// Additional simulation threads. Zero runs the update on the calling thread.
    pub worker_threads: u16,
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
            worker_threads: 0,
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
}

impl BodySettings {
    /// Uses Jolt's defaults, in the default static or moving layer.
    pub fn new(position: impl Into<[Real; 3]>, motion: Motion) -> Self {
        let position = position.into();
        let rotation = [0., 0., 0., 1.];
        let fixed = motion == Motion::Static;
        Self {
            position: crate::math::to_position(position),
            rotation: crate::math::to_rotation(rotation),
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

    unsafe extern "C" fn broad(
        data: *mut std::ffi::c_void,
        layer: ObjectLayer,
        tree: *const BroadPhaseLayer,
    ) -> bool {
        // SAFETY: The world owns these rules and drops them after the filters that use them.
        let rules = unsafe { &*data.cast::<Self>() };
        // SAFETY: Jolt passes a live layer.
        let value = unsafe { BroadPhaseLayer_GetValue(tree) };
        rules.trees.binary_search(&(layer, value)).is_ok()
    }
}

/// Simulation and removal require exclusive access. Queries use Jolt's locking interfaces.
pub struct World {
    // Characters borrow the system, which in turn borrows the filters. Fields drop in order.
    pub(crate) characters: crate::handles::Store<crate::character::CharacterEntry>,
    system: Owned<PhysicsSystem>,
    _layers: Owned<BroadPhaseLayerInterfaceTable>,
    _pairs: Owned<ObjectLayerPairFilter>,
    _filter: Owned<ObjectVsBroadPhaseLayerFilter>,
    _rules: Arc<LayerRules>,
    max_substeps: u32,
    pub(crate) allocator: Owned<TempAllocator>,
    jobs: Owned<JobSystem>,
    pub(crate) joints: crate::joint::Joints,
    broad_phase_layers: Vec<u8>,
    body_index_mask: u32,
    slots: Box<[OnceLock<BodyId>]>,
    // The contact cache keys manifolds by native slot and wrapping sequence number.
    epoch: u64,
    retired: std::collections::HashMap<u32, u8>,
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
        // SAFETY: The settings are within Jolt's limits. The world owns everything the system
        // refers to and drops the system first.
        unsafe {
            if !(1..=PhysicsSystem_cMaxBodiesLimit()).contains(&settings.max_bodies)
                || !(1..=PhysicsSystem_cMaxBodyPairsLimit()).contains(&settings.max_body_pairs)
                || !(1..=PhysicsSystem_cMaxContactConstraintsLimit())
                    .contains(&settings.max_contact_constraints)
                || settings.body_mutexes > 64
                || i32::from(settings.worker_threads) >= PhysicsUpdateContext_cMaxConcurrency()
            {
                return Err(Error::InvalidCapacity);
            }
            let rules = Arc::new(LayerRules::new(
                &settings.broad_phase_layers,
                settings.collision_pairs,
            ));
            let data = Arc::as_ptr(&rules).cast_mut().cast();
            let layers = BroadPhaseLayerInterfaceTable_new(count as u32, trees);
            let native_trees: Vec<_> = (0..trees)
                .map(|tree| BroadPhaseLayer_new_u8(tree as u8))
                .collect();
            for (layer, &tree) in settings.broad_phase_layers.iter().enumerate() {
                BroadPhaseLayerInterfaceTable_MapObjectToBroadPhaseLayer(
                    layers.as_ptr(),
                    layer as ObjectLayer,
                    native_trees[tree as usize].as_ptr(),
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
            // Both upcast pointers are destroyed through the base class's virtual destructor.
            let jobs = Owned::from_raw(if settings.worker_threads == 0 {
                JobSystemSingleThreaded_as_JobSystem(
                    JobSystemSingleThreaded_new_u32(max_jobs).into_raw(),
                )
            } else {
                JobSystemWithBarrier_as_JobSystem(JobSystemThreadPool_as_JobSystemWithBarrier(
                    JobSystemThreadPool_new_u32_u32_i32(
                        max_jobs,
                        JPH_cMaxPhysicsBarriers() as u32,
                        i32::from(settings.worker_threads),
                    )
                    .into_raw(),
                ))
            });
            // Larger requests fall back to the heap.
            let scratch = settings
                .max_contact_constraints
                .saturating_mul(SCRATCH_PER_CONTACT)
                .saturating_add(SCRATCH_BASE)
                .min(SCRATCH_LIMIT);
            let allocator = Owned::from_raw(TempAllocatorImplWithMallocFallback_as_TempAllocator(
                TempAllocatorImplWithMallocFallback_new(scratch).into_raw(),
            ));
            Ok(Self {
                system,
                _layers: layers,
                _pairs: pairs,
                _filter: filter,
                _rules: rules,
                // PhysicsUpdateContext retains 12 handles and 10 job arrays per step.
                // Include transient collision and CCD jobs, plus the queue sentinel.
                max_substeps: (max_jobs - 1) / (12 + 12 * (1 + u32::from(settings.worker_threads))),
                jobs,
                allocator,
                characters: Default::default(),
                joints: Default::default(),
                broad_phase_layers: settings.broad_phase_layers,
                body_index_mask: BodyID_cMaxBodyIndex(),
                slots: (0..settings.max_bodies).map(|_| OnceLock::new()).collect(),
                retired: Default::default(),
                removals_since_rebuild: 0,
                epoch: 0,
            })
        }
    }

    /// Acceleration in meters per second squared.
    pub fn gravity(&self) -> Vector {
        // SAFETY: The system lives as long as this world.
        crate::math::to_vector(read(|v| unsafe {
            PhysicsSystem_GetGravity_into(self.as_raw(), v);
        }))
    }

    /// Sets the acceleration in meters per second squared. Sleeping bodies stay asleep.
    pub fn set_gravity(&mut self, gravity: impl Into<[f32; 3]>) -> Result<(), Error> {
        let g = vector(gravity)?;
        // SAFETY: The system lives as long as this world. Jolt copies the vector.
        unsafe {
            PhysicsSystem_SetGravity(self.as_raw(), g.as_ptr());
        }
        Ok(())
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
            PhysicsSystem_Update(
                self.as_raw(),
                seconds,
                i32::from(steps),
                self.allocator.as_ptr(),
                self.jobs.as_ptr(),
            )
        };
        // A zero-duration update rebuilds the broad phase but keeps the contact cache.
        if seconds > 0.0 {
            self.epoch = self.epoch.wrapping_add(1);
            self.retired.clear();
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
            BodyInterface_GetPositionAndRotation_components(
                self.bodies(),
                self.id(body),
                &raw mut position,
                &raw mut rotation,
            );
        }
        (
            crate::math::to_position(position),
            crate::math::to_rotation(rotation),
        )
    }

    /// World-space orientation, in XYZW order with array math.
    pub fn rotation(&self, body: &BodyId) -> Rotation {
        // SAFETY: `id` panics unless the body is live in this world.
        crate::math::to_rotation(read(|q| unsafe {
            BodyInterface_GetRotation_into(self.bodies(), self.id(body), q);
        }))
    }

    /// Velocity of the center of mass, in meters per second.
    pub fn linear_velocity(&self, body: &BodyId) -> Vector {
        // SAFETY: `id` panics unless the body is live in this world.
        crate::math::to_vector(read(|v| unsafe {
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

    /// Resolve an ID reported by a native callback against the current occupants.
    /// Retain the returned handle for later use. Native sequence numbers wrap.
    pub fn body_id_from_bits(&self, bits: u32) -> Option<BodyId> {
        let index = bits & self.body_index_mask;
        self.slots
            .get(index as usize)?
            .get()
            .filter(|handle| handle.bits() == bits)
            .cloned()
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
        self.remove_body_joints(body);
        let index = body.index();
        // SAFETY: `contains` checked the body, its joints are gone and the world is borrowed
        // exclusively.
        unsafe {
            let interface = self.bodies_mut();
            BodyInterface_RemoveBody(interface, body.as_raw());
            let sequence = BodyID_GetSequenceNumber(body.as_raw());
            if body.0.epoch != self.epoch {
                self.retired.insert(index, sequence);
            }
            if self.retired.get(&index) == Some(&sequence.wrapping_add(1)) {
                // Consume the cached ID while the slot is private. Invalidating the
                // pair cache alone still lets Jolt reuse the old contact manifold.
                let detached = BodyInterface_UnassignBodyID(interface, body.as_raw());
                let reserved = BodyID_new_u32_u8(index, sequence.wrapping_add(1));
                assert!(BodyInterface_AssignBodyID_Body_BodyID(
                    interface,
                    detached,
                    reserved.as_ptr()
                ));
                BodyInterface_DestroyBody(interface, reserved.as_ptr());
            } else {
                BodyInterface_DestroyBody(interface, body.as_raw());
            }
        }
        self.slots[index as usize].take();
        self.record_removal();
        true
    }

    pub(crate) fn id(&self, body: &BodyId) -> *const BodyID {
        assert!(self.contains(body), "foreign or removed body");
        body.as_raw()
    }

    /// Like [Self::id], for native calls that take the ID by value.
    pub(crate) fn bits(&self, body: &BodyId) -> u32 {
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
        if settings.motion != Motion::Static {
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
        if !settings.gravity_factor.is_finite() {
            return Err(Error::InvalidValue);
        }
        check_material(settings.friction)?;
        check_material(settings.restitution)?;
        let [px, py, pz] = checked_position(settings.position)?;
        let [x, y, z, w] = checked_rotation(settings.rotation)?;
        // SAFETY: Jolt copies the settings and retains the shape. `CreateBody` returns null or a
        // new body.
        unsafe {
            let native = BodyCreationSettings_new();
            let s = native.as_ptr();
            BodyCreationSettings_SetShape(s, shape.as_raw());
            set_position(BodyCreationSettings_mPosition(s), px, py, pz);
            Quat_Set(BodyCreationSettings_mRotation(s), x, y, z, w);
            BodyCreationSettings_set_mMotionType(s, settings.motion.into());
            BodyCreationSettings_set_mObjectLayer(s, settings.layer);
            BodyCreationSettings_set_mUserData(s, settings.user_data);
            BodyCreationSettings_set_mMotionQuality(s, settings.motion_quality.into());
            BodyCreationSettings_set_mAllowSleeping(s, settings.allow_sleeping);
            BodyCreationSettings_set_mGravityFactor(s, settings.gravity_factor);
            BodyCreationSettings_set_mIsSensor(s, settings.sensor);
            BodyCreationSettings_set_mFriction(s, settings.friction);
            BodyCreationSettings_set_mRestitution(s, settings.restitution);
            let interface = self.bodies();
            self.publish(
                interface,
                BodyInterface_CreateBody(interface, s),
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
        // SAFETY: The body is new, so its slot is free and nothing else can remove it.
        unsafe {
            let native = Body_GetID(body);
            let index = BodyID_GetIndex(native);
            let bits = BodyID_GetIndexAndSequenceNumber(native);
            let handle = BodyId(Arc::new(BodyHandle {
                index,
                bits,
                epoch: self.epoch,
            }));
            self.slots[index as usize]
                .set(handle.clone())
                .expect("Jolt allocated an occupied slot");
            BodyInterface_AddBody(interface, handle.as_raw(), activation.into());
            Ok(handle)
        }
    }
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

pub(crate) fn check_material(value: f32) -> Result<(), Error> {
    if nonnegative(value) {
        Ok(())
    } else {
        Err(Error::InvalidMaterial)
    }
}

pub(crate) fn quaternion(rotation: impl Into<[f32; 4]>) -> Result<Owned<Quat>, Error> {
    let [x, y, z, w] = checked_rotation(rotation)?;
    // SAFETY: The constructor takes plain values.
    Ok(unsafe { Quat_new_f32_f32_f32_f32(x, y, z, w) })
}

pub(crate) fn checked_rotation(q: impl Into<[f32; 4]>) -> Result<[f32; 4], Error> {
    let q = q.into();
    // SAFETY: The components outlive the call.
    if unsafe { Quat_is_normalized_components(&raw const q) } {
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

pub(crate) fn native_position(
    position: impl Into<[Real; 3]>,
) -> Result<Owned<NativePosition>, Error> {
    let [x, y, z] = checked_position(position)?;
    // SAFETY: The constructor takes plain values.
    Ok(unsafe { make_position(x, y, z) })
}

pub(crate) fn checked_vector(v: impl Into<[f32; 3]>) -> Result<[f32; 3], Error> {
    let v = v.into();
    if v.into_iter().all(f32::is_finite) {
        Ok(v)
    } else {
        Err(Error::InvalidValue)
    }
}

pub(crate) fn vector(v: impl Into<[f32; 3]>) -> Result<Owned<Vec3>, Error> {
    let [x, y, z] = checked_vector(v)?;
    // SAFETY: The constructor takes plain values.
    Ok(unsafe { Vec3_new_f32_f32_f32(x, y, z) })
}
