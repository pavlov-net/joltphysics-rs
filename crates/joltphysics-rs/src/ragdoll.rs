//! Articulated characters made of bodies and joints.

use crate::{
    Activation, BodyId, BodySettings, Error, Joint, JointId, Motion, ObjectLayer, Position, Real,
    Shape, World,
    group::RAGDOLL_GROUPS,
    handles::Handle,
    joint::JointSpace,
    math::{invertible, read, to_local, to_position},
    sys::{Ragdoll as NativeRagdoll, *},
    world::{body_data, checked_position, checked_rotation, checked_vector},
};
use std::{fmt, mem::offset_of, ptr, ptr::NonNull, slice, sync::Arc};

// Jolt keeps an array of this many pointers on the stack.
const MAX_PARTS: usize = 1024;

/// One body of a [`Ragdoll`].
#[derive(Debug, Clone)]
pub struct RagdollPart {
    /// Index of the part that this one hangs from, which must come earlier.
    pub parent: Option<usize>,
    /// Shape of the body.
    pub shape: Shape,
    /// Other properties of the body, including its pose in the world when `joint` was described.
    /// It can't be static.
    pub body: BodySettings,
    /// Connects the parent as the first body to this one as the second. Usually a
    /// [`Joint::SwingTwist`] or [`Joint::Hinge`], which can have motors. Gears aren't supported.
    pub joint: Option<Joint>,
}

/// Describes an articulated character. Any number of worlds can share it.
#[derive(Clone)]
pub struct Ragdoll(Arc<Template>);

struct Template {
    native: Owned<RagdollSettings>,
    skeleton: Owned<Skeleton>,
    rest: Vec<JointPose>,
    origin: [Real; 3],
    parents: Vec<Option<(usize, bool)>>,
    user_data: Vec<u64>,
    last_layer: ObjectLayer,
    motors: bool,
}

// SAFETY: The settings are immutable after construction and use atomic reference counts.
unsafe impl Send for Template {}
// SAFETY: As above.
unsafe impl Sync for Template {}

impl fmt::Debug for Ragdoll {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Ragdoll")
            .field("parts", &self.part_count())
            .finish()
    }
}

impl PartialEq for Ragdoll {
    fn eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.0, &other.0)
    }
}
impl Eq for Ragdoll {}

impl Ragdoll {
    /// Creates a ragdoll from its parts. Parts don't collide with their parents.
    ///
    /// `stabilize` changes the masses and inertias so that no part is much lighter than its
    /// children, which stops the joints from stretching.
    pub fn new(parts: &[RagdollPart], stabilize: bool) -> Result<Self, Error> {
        let Some(root) = parts.first() else {
            return Err(Error::InvalidValue);
        };
        if parts.len() > MAX_PARTS {
            return Err(Error::InvalidCapacity);
        }
        crate::initialize();
        let origin = checked_position(root.body.position)?;
        let mut world: Vec<[f32; 16]> = Vec::with_capacity(parts.len());
        // SAFETY: Jolt copies the values and retains the shapes, joints and skeleton. Nothing else
        // refers to the new objects yet.
        unsafe {
            let skeleton = Skeleton_new();
            let native = RagdollSettings_new();
            let settings = native.as_ptr();
            Ref_Skeleton_set(RagdollSettings_mSkeleton(settings), skeleton.as_ptr());
            // Jolt only uses names to load and map animations.
            let name = std_basic_string_view_char_new();
            let list = RagdollSettings_mParts(settings);
            Array_RagdollSettings_Part_reserve(list, parts.len());
            for (i, part) in parts.iter().enumerate() {
                if part.parent.is_some_and(|parent| parent >= i)
                    || (part.joint.is_some() && part.parent.is_none())
                {
                    return Err(Error::InvalidValue);
                }
                if part.body.motion == Motion::Static {
                    return Err(Error::InvalidMotion);
                }
                let data = body_data(&part.shape, &part.body)?;
                Skeleton_AddJoint_std_basic_string_view_char_i32(
                    skeleton.as_ptr(),
                    name.as_ptr(),
                    part.parent.map_or(-1, |parent| parent as i32),
                );
                let slot = Array_RagdollSettings_Part_emplace(list);
                let body = RagdollSettings_Part_as_BodyCreationSettings(slot);
                BodyCreationSettings_write(body, &raw const data);
                BodyCreationSettings_SetShape(body, part.shape.as_raw());
                if let Some(joint) = part.joint {
                    if matches!(joint, Joint::Gear { .. } | Joint::RackAndPinion { .. }) {
                        return Err(Error::InvalidJoint);
                    }
                    let (joint, _) = joint.settings(JointSpace::World)?;
                    Ref_TwoBodyConstraintSettings_set(
                        RagdollSettings_Part_mToParent(slot),
                        joint.as_ptr(),
                    );
                }
                let offset: [f32; 3] =
                    std::array::from_fn(|axis| to_local(data.mPosition[axis] - origin[axis]));
                world.push(read(|m| {
                    Mat44_sRotationTranslation_into(
                        &raw const data.mRotation,
                        &raw const offset,
                        m,
                    );
                }));
            }
            if stabilize && !RagdollSettings_Stabilize(settings) {
                return Err(Error::InvalidShape);
            }
            RagdollSettings_CalculateConstraintPriorities(settings, 0);
            RagdollSettings_DisableParentChildCollisions(settings, ptr::null(), 0.);
            RagdollSettings_CalculateBodyIndexToConstraintIndex(settings);
            RagdollSettings_CalculateConstraintIndexToBodyIdxPair(settings);

            let pose = new_pose(&skeleton);
            Array_Mat44_write(
                SkeletonPose_GetJointMatrices(pose.as_ptr()),
                world.as_ptr(),
                world.len(),
            );
            SkeletonPose_CalculateJointStates(pose.as_ptr());
            let mut rest = vec![JointPose::default(); parts.len()];
            read_joints(&pose, &mut rest);
            Ok(Self(Arc::new(Template {
                native,
                skeleton,
                rest,
                origin,
                parents: parts
                    .iter()
                    .map(|part| Some((part.parent?, part.joint.is_some())))
                    .collect(),
                user_data: parts.iter().map(|part| part.body.user_data).collect(),
                last_layer: parts.iter().map(|part| part.body.layer).max().unwrap_or(0),
                motors: parts.iter().all(|part| {
                    matches!(
                        part.joint,
                        None | Some(Joint::SwingTwist { .. } | Joint::Hinge { .. })
                    )
                }),
            })))
        }
    }

    /// The number of bodies.
    pub fn part_count(&self) -> usize {
        self.0.parents.len()
    }

    /// The pose in which the parts were described.
    pub fn rest_pose(&self) -> RagdollPose {
        let mut pose = RagdollPose {
            native: new_pose(&self.0.skeleton),
            ragdoll: self.clone(),
        };
        pose.write_joints(&self.0.rest);
        pose.set_origin(self.0.origin).expect("checked position");
        pose
    }
}

fn new_pose(skeleton: &Owned<Skeleton>) -> Owned<SkeletonPose> {
    // SAFETY: The pose retains the skeleton.
    unsafe {
        let pose = SkeletonPose_new();
        SkeletonPose_SetSkeleton(pose.as_ptr(), skeleton.as_ptr());
        pose
    }
}

/// The slice must have an element for each joint.
unsafe fn read_joints(pose: &Owned<SkeletonPose>, joints: &mut [JointPose]) {
    // SAFETY: The caller supplies enough room, and `JointPose` has the layout of the native data.
    unsafe {
        Array_SkeletalAnimation_JointState_read(
            SkeletonPose_GetJoints_const(pose.as_ptr()),
            joints.as_mut_ptr().cast(),
        );
    }
}

/// Where a part is, relative to its parent. The root is relative to the origin of the pose.
#[derive(Debug, Clone, Copy, PartialEq)]
#[repr(C)]
pub struct JointPose {
    /// Unit quaternion in XYZW order.
    pub rotation: [f32; 4],
    /// Offset between the origins of the bodies, in the space of the parent.
    pub translation: [f32; 3],
}

const _: () = {
    type Native = SkeletalAnimation_JointStateData;
    assert!(size_of::<JointPose>() == size_of::<Native>());
    assert!(align_of::<JointPose>() == align_of::<Native>());
    assert!(offset_of!(JointPose, rotation) == offset_of!(Native, mRotation));
    assert!(offset_of!(JointPose, translation) == offset_of!(Native, mTranslation));
};

impl Default for JointPose {
    fn default() -> Self {
        Self {
            rotation: [0., 0., 0., 1.],
            translation: [0.; 3],
        }
    }
}

/// The pose of every part of a [`Ragdoll`]. Reuse one to avoid allocations.
pub struct RagdollPose {
    // The matrices always match the joints.
    native: Owned<SkeletonPose>,
    ragdoll: Ragdoll,
}

// SAFETY: The pose owns its arrays and shares an immutable skeleton.
unsafe impl Send for RagdollPose {}
// SAFETY: Only exclusive borrows change it.
unsafe impl Sync for RagdollPose {}

impl fmt::Debug for RagdollPose {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let mut joints = vec![JointPose::default(); self.ragdoll.part_count()];
        self.joints(&mut joints);
        f.debug_struct("RagdollPose")
            .field("origin", &self.origin())
            .field("joints", &joints)
            .finish()
    }
}

impl RagdollPose {
    /// The point in the world that the pose is relative to.
    pub fn origin(&self) -> Position {
        // SAFETY: The pose is live.
        to_position(read(|p| unsafe {
            SkeletonPose_GetRootOffset_into(self.native.as_ptr(), p);
        }))
    }

    /// Moves the whole pose.
    pub fn set_origin(&mut self, origin: impl Into<[Real; 3]>) -> Result<(), Error> {
        let origin = checked_position(origin)?;
        // SAFETY: The pose is live and borrowed exclusively. Jolt copies the position.
        unsafe { SkeletonPose_SetRootOffset(self.native.as_ptr(), &raw const origin) }
        Ok(())
    }

    /// Copies the pose of each part, relative to its parent.
    ///
    /// # Panics
    /// Panics unless the slice has an element for each part.
    pub fn joints(&self, out: &mut [JointPose]) {
        assert_eq!(out.len(), self.ragdoll.part_count(), "one element per part");
        // SAFETY: The slice has the right length.
        unsafe { read_joints(&self.native, out) }
    }

    /// Changes the pose of every part, relative to its parent.
    pub fn set_joints(&mut self, joints: &[JointPose]) -> Result<(), Error> {
        if joints.len() != self.ragdoll.part_count() {
            return Err(Error::InvalidValue);
        }
        // Rotations keep lengths, so no part can end up further away than this.
        let mut reach = 0.;
        for joint in joints {
            checked_rotation(joint.rotation)?;
            let offset = checked_vector(joint.translation)?;
            reach += offset.iter().map(|x| x.abs()).sum::<f32>();
        }
        if !(reach * 2.).is_finite() {
            return Err(Error::InvalidValue);
        }
        self.write_joints(joints);
        Ok(())
    }

    fn write_joints(&mut self, joints: &[JointPose]) {
        // SAFETY: `JointPose` has the layout of the native data. The pose is borrowed exclusively.
        unsafe {
            let native = self.native.as_ptr();
            Array_SkeletalAnimation_JointState_write(
                SkeletonPose_GetJoints(native),
                joints.as_ptr().cast(),
                joints.len(),
            );
            SkeletonPose_CalculateJointMatrices(native);
        }
    }

    /// The transform of each part relative to the origin, for example to skin a mesh. The matrices
    /// are in column-major order.
    pub fn matrices(&self) -> &[[f32; 16]] {
        // SAFETY: The bridge asserts that a matrix has this layout. The pose owns the array, and
        // only an exclusive borrow changes it.
        unsafe {
            let list = SkeletonPose_GetJointMatrices_const(self.native.as_ptr());
            slice::from_raw_parts(Array_Mat44_data_const(list).cast(), Array_Mat44_len(list))
        }
    }
}

/// A ragdoll in one world. Removing the ragdoll or one of its bodies invalidates all its handles.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct RagdollId(Handle);

pub(crate) struct RagdollEntry {
    // Dropping this would destroy the bodies, which belong to the world.
    native: Owned<NativeRagdoll>,
    ragdoll: Ragdoll,
    bodies: Vec<BodyId>,
    joints: Vec<Option<JointId>>,
}

impl Drop for RagdollEntry {
    fn drop(&mut self) {
        // SAFETY: Only this entry refers to the native ragdoll. The world drops it before the
        // system.
        unsafe { Array_BodyID_clear(Ragdoll_GetBodyIDs(self.native.as_ptr()).cast_mut()) }
    }
}

/// Methods that take a [`RagdollId`] return [`Error::InvalidRagdoll`] or None for a ragdoll that was
/// removed or belongs to another world. A pose must be of the same [`Ragdoll`].
impl World {
    /// Adds the bodies and joints of a ragdoll in the given pose.
    pub fn add_ragdoll(
        &mut self,
        pose: &RagdollPose,
        activation: Activation,
    ) -> Result<RagdollId, Error> {
        let ragdoll = &pose.ragdoll;
        let template = &*ragdoll.0;
        let count = ragdoll.part_count();
        self.check_layer(template.last_layer)?;
        // Creating only some of the bodies would use up their sequence numbers.
        if self.body_count() as usize + count > self.max_bodies() {
            return Err(Error::BodyLimit);
        }
        let group = RAGDOLL_GROUPS | self.next_ragdoll_group;
        self.next_ragdoll_group = (self.next_ragdoll_group + 1) % (RAGDOLL_GROUPS - 1);
        // SAFETY: The world is borrowed exclusively and has room for the bodies. It owns them and
        // the joints from here on, and releases the ragdoll before any of its bodies.
        unsafe {
            let system = self.as_raw();
            let native = RagdollSettings_CreateRagdoll(template.native.as_ptr(), group, 0, system);
            assert!(!native.is_null(), "Jolt has too few body slots");
            Ragdoll_AddRef(native);
            let native = Owned::from_raw(native);
            let n = native.as_ptr();
            Ragdoll_SetPose_SkeletonPose_bool(n, pose.native.as_ptr(), false);
            let bodies: Vec<BodyId> = (0..count)
                .map(|i| self.register(Ragdoll_GetBodyID(n, i as i32)))
                .collect();
            for (body, &data) in bodies.iter().zip(&template.user_data) {
                self.set_user_data(body, data);
            }
            let mut constraints = 0;
            let joints = template
                .parents
                .iter()
                .enumerate()
                .map(|(i, parent)| {
                    let (parent, true) = (*parent)? else {
                        return None;
                    };
                    let joint = Ragdoll_GetConstraint_i32(n, constraints);
                    constraints += 1;
                    let joint = NonNull::new(joint).expect("joint of the ragdoll");
                    Some(self.joints.insert(&bodies[parent], Some(&bodies[i]), joint))
                })
                .collect();
            Ragdoll_AddToPhysicsSystem(n, activation.into(), false);
            self.structure_changed();
            let id = RagdollId(self.ragdolls.insert_with(|_| RagdollEntry {
                native,
                ragdoll: ragdoll.clone(),
                bodies,
                joints,
            }));
            for body in &self.ragdolls.get(&id.0).expect("new ragdoll").bodies {
                self.ragdoll_bodies.insert(body.bits(), id.clone());
            }
            Ok(id)
        }
    }

    /// Removes a ragdoll with its bodies and joints. Returns false if it is no longer present.
    pub fn remove_ragdoll(&mut self, id: &RagdollId) -> bool {
        let Some(bodies) = self.release_ragdoll(id) else {
            return false;
        };
        for body in &bodies {
            self.remove(body);
        }
        true
    }

    /// Turns a ragdoll into ordinary bodies and joints. Removing one of its bodies does the same to
    /// the others. Returns the bodies, or None if it is no longer present.
    pub fn release_ragdoll(&mut self, id: &RagdollId) -> Option<Vec<BodyId>> {
        let mut entry = self.ragdolls.remove(&id.0)?;
        for body in &entry.bodies {
            self.ragdoll_bodies.remove(&body.bits());
        }
        Some(std::mem::take(&mut entry.bodies))
    }

    /// The ragdoll that a body is part of.
    pub fn ragdoll_of(&self, body: &BodyId) -> Option<RagdollId> {
        let id = self.ragdoll_bodies.get(&body.bits())?;
        self.contains(body).then(|| id.clone())
    }

    /// The body of each part.
    pub fn ragdoll_bodies(&self, id: &RagdollId) -> Option<&[BodyId]> {
        Some(&self.ragdolls.get(&id.0)?.bodies)
    }

    /// The joint between each part and its parent. Removing a joint detaches the limb, but keeps the
    /// ragdoll.
    pub fn ragdoll_joints(&self, id: &RagdollId) -> Option<&[Option<JointId>]> {
        Some(&self.ragdolls.get(&id.0)?.joints)
    }

    fn ragdoll(
        &self,
        id: &RagdollId,
        pose: &RagdollPose,
    ) -> Result<(*mut NativeRagdoll, *mut SkeletonPose), Error> {
        let entry = self.ragdolls.get(&id.0).ok_or(Error::InvalidRagdoll)?;
        // Jolt compares the skeletons by address.
        if entry.ragdoll != pose.ragdoll {
            return Err(Error::InvalidValue);
        }
        Ok((entry.native.as_ptr(), pose.native.as_ptr()))
    }

    /// Copies the current pose of a ragdoll. This locks the bodies.
    pub fn ragdoll_pose(&self, id: &RagdollId, pose: &mut RagdollPose) -> Result<(), Error> {
        let (ragdoll, pose) = self.ragdoll(id, pose)?;
        // SAFETY: Both are live and share a skeleton. The pose is borrowed exclusively, and Jolt
        // only reads the ragdoll.
        unsafe {
            Ragdoll_GetPose_SkeletonPose_bool(ragdoll, pose, true);
            SkeletonPose_CalculateJointStates(pose);
        }
        Ok(())
    }

    /// Moves a ragdoll to a pose without changing its velocities. Sleeping bodies stay asleep.
    pub fn set_ragdoll_pose(&mut self, id: &RagdollId, pose: &RagdollPose) -> Result<(), Error> {
        let (ragdoll, pose) = self.ragdoll(id, pose)?;
        // SAFETY: Both are live and share a skeleton. The world is borrowed exclusively.
        unsafe { Ragdoll_SetPose_SkeletonPose_bool(ragdoll, pose, false) }
        Ok(())
    }

    /// Sets velocities that move a ragdoll to a pose over this many seconds, as
    /// [`World::move_kinematic`] does for one body.
    pub fn move_ragdoll(
        &mut self,
        id: &RagdollId,
        pose: &RagdollPose,
        seconds: f32,
    ) -> Result<(), Error> {
        let (ragdoll, pose) = self.ragdoll(id, pose)?;
        if !invertible(seconds) {
            return Err(Error::InvalidTimeStep);
        }
        // SAFETY: Both are live and share a skeleton. The world is borrowed exclusively, and
        // `set_motion` keeps the bodies from being static.
        unsafe {
            Ragdoll_DriveToPoseUsingKinematics_SkeletonPose_f32_bool(ragdoll, pose, seconds, false);
        }
        Ok(())
    }

    /// Turns on the motors of a ragdoll to pull its joints towards a pose, and wakes it. All joints
    /// must be hinges or swing-twist joints.
    ///
    /// Use [`World::set_joint_motor`] to change their strength or turn them off. The motors don't
    /// move the root.
    pub fn drive_ragdoll(&mut self, id: &RagdollId, pose: &RagdollPose) -> Result<(), Error> {
        let (ragdoll, native) = self.ragdoll(id, pose)?;
        if !pose.ragdoll.0.motors {
            return Err(Error::InvalidJoint);
        }
        // SAFETY: Both are live and share a skeleton. The world is borrowed exclusively.
        unsafe {
            Ragdoll_DriveToPoseUsingMotors_SkeletonPose(ragdoll, native);
            Ragdoll_Activate(ragdoll, false);
        }
        Ok(())
    }
}
