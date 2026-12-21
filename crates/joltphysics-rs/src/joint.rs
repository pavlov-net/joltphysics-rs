//! Mechanical constraints between rigid bodies.

use crate::{
    BodyId, Error, Position, Real, Vector, World,
    handles::{Handle, Store},
    math::{NativePosition, set_position, to_position, to_vector},
    sys::*,
    world::checked_position,
};
use std::{collections::HashMap, f32::consts::PI, ptr::NonNull};

/// Anchors and axes are in world space. Distances use meters and angles use radians.
/// The initial relative orientation defines zero rotation.
#[derive(Debug, Clone, Copy)]
#[non_exhaustive]
pub enum Joint {
    /// Preserve the current relative pose.
    Fixed,
    /// Keep a common point coincident while allowing free rotation.
    Point {
        /// World-space point shared by both bodies.
        anchor: Position,
    },
    /// Keep two attachment points between the minimum and maximum distances.
    Distance {
        /// World-space attachment point on the first body.
        first: Position,
        /// World-space attachment point on the second body.
        second: Position,
        /// Minimum distance.
        min: f32,
        /// Maximum distance.
        max: f32,
    },
    /// Rotate about one axis through the anchor. Limits must include zero.
    Hinge {
        /// World-space point that the axis passes through.
        anchor: Position,
        /// World-space axis of any nonzero length.
        axis: Vector,
        /// Lowest angle, from -π through zero.
        min_angle: f32,
        /// Highest angle, from zero through π.
        max_angle: f32,
    },
    /// Slide along an axis from the initial position without rotating.
    Slider {
        /// World-space axis of any nonzero length.
        axis: Vector,
        /// Lowest displacement, zero or less.
        min: f32,
        /// Highest displacement, zero or more.
        max: f32,
    },
    /// Allow free twist about the axis and limit the angle between the two axes.
    Cone {
        /// World-space point shared by both bodies.
        anchor: Position,
        /// World-space axis of any nonzero length.
        axis: Vector,
        /// Largest angle between the axes, from zero through π.
        half_angle: f32,
    },
}

impl Joint {
    /// Creates a [`Joint::Point`].
    pub fn point(anchor: impl Into<[Real; 3]>) -> Self {
        Self::Point {
            anchor: to_position(anchor.into()),
        }
    }

    /// Creates a [`Joint::Distance`].
    pub fn distance(
        first: impl Into<[Real; 3]>,
        second: impl Into<[Real; 3]>,
        min: f32,
        max: f32,
    ) -> Self {
        Self::Distance {
            first: to_position(first.into()),
            second: to_position(second.into()),
            min,
            max,
        }
    }

    /// Creates a [`Joint::Hinge`].
    pub fn hinge(
        anchor: impl Into<[Real; 3]>,
        axis: impl Into<[f32; 3]>,
        min_angle: f32,
        max_angle: f32,
    ) -> Self {
        Self::Hinge {
            anchor: to_position(anchor.into()),
            axis: to_vector(axis.into()),
            min_angle,
            max_angle,
        }
    }

    /// Creates a [`Joint::Slider`].
    pub fn slider(axis: impl Into<[f32; 3]>, min: f32, max: f32) -> Self {
        Self::Slider {
            axis: to_vector(axis.into()),
            min,
            max,
        }
    }

    /// Creates a [`Joint::Cone`].
    pub fn cone(anchor: impl Into<[Real; 3]>, axis: impl Into<[f32; 3]>, half_angle: f32) -> Self {
        Self::Cone {
            anchor: to_position(anchor.into()),
            axis: to_vector(axis.into()),
            half_angle,
        }
    }

    unsafe fn create(
        self,
        bodies: *mut BodyInterface,
        first: *const BodyID,
        second: *const BodyID,
    ) -> Result<NonNull<TwoBodyConstraint>, Error> {
        // SAFETY: The caller supplies a live interface and body IDs. Jolt copies the settings.
        unsafe {
            let create = |settings| {
                NonNull::new(BodyInterface_CreateConstraint(
                    bodies, settings, first, second,
                ))
                .expect("Jolt constraint constructor returned null")
            };
            Ok(match self {
                Joint::Fixed => {
                    let s = FixedConstraintSettings_new();
                    FixedConstraintSettings_set_mAutoDetectPoint(s.as_ptr(), true);
                    create(FixedConstraintSettings_as_TwoBodyConstraintSettings(
                        s.as_ptr(),
                    ))
                }
                Joint::Point { anchor } => {
                    let s = PointConstraintSettings_new();
                    for end in [
                        PointConstraintSettings_mPoint1(s.as_ptr()),
                        PointConstraintSettings_mPoint2(s.as_ptr()),
                    ] {
                        point(end, anchor)?;
                    }
                    create(PointConstraintSettings_as_TwoBodyConstraintSettings(
                        s.as_ptr(),
                    ))
                }
                Joint::Distance {
                    first,
                    second,
                    min,
                    max,
                } => {
                    if !max.is_finite() || !(0.0..=max).contains(&min) {
                        return Err(Error::InvalidValue);
                    }
                    let s = DistanceConstraintSettings_new();
                    point(DistanceConstraintSettings_mPoint1(s.as_ptr()), first)?;
                    point(DistanceConstraintSettings_mPoint2(s.as_ptr()), second)?;
                    DistanceConstraintSettings_set_mMinDistance(s.as_ptr(), min);
                    DistanceConstraintSettings_set_mMaxDistance(s.as_ptr(), max);
                    create(DistanceConstraintSettings_as_TwoBodyConstraintSettings(
                        s.as_ptr(),
                    ))
                }
                Joint::Hinge {
                    anchor,
                    axis,
                    min_angle,
                    max_angle,
                } => {
                    if !(-PI..=0.).contains(&min_angle)
                        || !(0.0..=PI).contains(&max_angle)
                        || min_angle == max_angle
                    {
                        return Err(Error::InvalidValue);
                    }
                    let axis = unit_axis(axis)?;
                    let normal = Vec3_GetNormalizedPerpendicular(axis.as_ptr());
                    let s = HingeConstraintSettings_new();
                    for end in [
                        HingeConstraintSettings_mPoint1(s.as_ptr()),
                        HingeConstraintSettings_mPoint2(s.as_ptr()),
                    ] {
                        point(end, anchor)?;
                    }
                    for (end, value) in [
                        (HingeConstraintSettings_mHingeAxis1(s.as_ptr()), &axis),
                        (HingeConstraintSettings_mHingeAxis2(s.as_ptr()), &axis),
                        (HingeConstraintSettings_mNormalAxis1(s.as_ptr()), &normal),
                        (HingeConstraintSettings_mNormalAxis2(s.as_ptr()), &normal),
                    ] {
                        Vec3_assign(end, value.as_ptr());
                    }
                    HingeConstraintSettings_set_mLimitsMin(s.as_ptr(), min_angle);
                    HingeConstraintSettings_set_mLimitsMax(s.as_ptr(), max_angle);
                    create(HingeConstraintSettings_as_TwoBodyConstraintSettings(
                        s.as_ptr(),
                    ))
                }
                Joint::Slider { axis, min, max } => {
                    if !(-f32::MAX..=0.).contains(&min)
                        || !(0.0..=f32::MAX).contains(&max)
                        || min == max
                    {
                        return Err(Error::InvalidValue);
                    }
                    let axis = unit_axis(axis)?;
                    let s = SliderConstraintSettings_new();
                    SliderConstraintSettings_set_mAutoDetectPoint(s.as_ptr(), true);
                    SliderConstraintSettings_SetSliderAxis(s.as_ptr(), axis.as_ptr());
                    SliderConstraintSettings_set_mLimitsMin(s.as_ptr(), min);
                    SliderConstraintSettings_set_mLimitsMax(s.as_ptr(), max);
                    create(SliderConstraintSettings_as_TwoBodyConstraintSettings(
                        s.as_ptr(),
                    ))
                }
                Joint::Cone {
                    anchor,
                    axis,
                    half_angle,
                } => {
                    if !(0.0..=PI).contains(&half_angle) {
                        return Err(Error::InvalidValue);
                    }
                    let axis = unit_axis(axis)?;
                    let s = ConeConstraintSettings_new();
                    for end in [
                        ConeConstraintSettings_mPoint1(s.as_ptr()),
                        ConeConstraintSettings_mPoint2(s.as_ptr()),
                    ] {
                        point(end, anchor)?;
                    }
                    for end in [
                        ConeConstraintSettings_mTwistAxis1(s.as_ptr()),
                        ConeConstraintSettings_mTwistAxis2(s.as_ptr()),
                    ] {
                        Vec3_assign(end, axis.as_ptr());
                    }
                    ConeConstraintSettings_set_mHalfConeAngle(s.as_ptr(), half_angle);
                    create(ConeConstraintSettings_as_TwoBodyConstraintSettings(
                        s.as_ptr(),
                    ))
                }
            })
        }
    }
}

unsafe fn point(dest: *mut NativePosition, value: impl Into<[Real; 3]>) -> Result<(), Error> {
    let [x, y, z] = checked_position(value)?;
    // SAFETY: The caller supplies a live, writable position.
    unsafe { set_position(dest, x, y, z) };
    Ok(())
}

fn unit_axis(value: impl Into<[f32; 3]>) -> Result<Owned<Vec3>, Error> {
    // Squaring a finite f32 axis in single precision can overflow or underflow.
    let v = value.into().map(f64::from);
    let length = v.iter().map(|x| x * x).sum::<f64>().sqrt();
    if !length.is_finite() || length == 0. {
        return Err(Error::InvalidValue);
    }
    crate::world::vector(v.map(|x| (x / length) as f32))
}

/// A stable identity in one world. Removing either body invalidates the joint.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct JointId(Handle);

struct Endpoint {
    body: BodyId,
    slot: usize,
}

struct JointEntry {
    first: Endpoint,
    second: Option<Endpoint>,
    // ConstraintManager owns the native constraint until removal.
    native: NonNull<TwoBodyConstraint>,
}

impl JointEntry {
    fn constraint(&self) -> *mut Constraint {
        // SAFETY: Jolt keeps the constraint until `remove_joint` has taken its entry.
        unsafe { TwoBodyConstraint_as_Constraint(self.native.as_ptr()) }
    }
}

#[derive(Default)]
pub(crate) struct Joints {
    entries: Store<JointEntry>,
    by_body: HashMap<u32, Vec<JointId>>,
}

impl Joints {
    fn insert(
        &mut self,
        first: &BodyId,
        second: Option<&BodyId>,
        native: NonNull<TwoBodyConstraint>,
    ) -> JointId {
        JointId(self.entries.insert_with(|id| {
            let mut attach = |body: &BodyId| {
                let list = self.by_body.entry(body.bits()).or_default();
                let slot = list.len();
                list.push(JointId(id.clone()));
                Endpoint {
                    body: body.clone(),
                    slot,
                }
            };
            JointEntry {
                first: attach(first),
                second: second.map(attach),
                native,
            }
        }))
    }

    fn detach(&mut self, endpoint: &Endpoint) {
        let key = endpoint.body.bits();
        let list = self.by_body.get_mut(&key).expect("connected body");
        list.swap_remove(endpoint.slot);
        if let Some(moved) = list.get(endpoint.slot) {
            let entry = self.entries.get_mut(&moved.0).expect("connected joint");
            let end = if entry.first.body == endpoint.body {
                &mut entry.first
            } else {
                entry.second.as_mut().expect("connected endpoint")
            };
            end.slot = endpoint.slot;
        }
        if list.is_empty() {
            self.by_body.remove(&key);
        }
    }

    fn remove(&mut self, id: &JointId) -> Option<JointEntry> {
        let entry = self.entries.remove(&id.0)?;
        self.detach(&entry.first);
        if let Some(second) = &entry.second {
            self.detach(second);
        }
        Some(entry)
    }

    pub(crate) unsafe fn shape_delta(
        &self,
        body: &BodyId,
        old: *const Shape,
        new: *const Shape,
    ) -> Option<Owned<Vec3>> {
        // SAFETY: The caller supplies live shapes.
        self.by_body.contains_key(&body.bits()).then(|| unsafe {
            let old = Shape_GetCenterOfMass(old);
            let delta = Shape_GetCenterOfMass(new);
            Vec3_sub_assign(delta.as_ptr(), old.as_ptr());
            delta
        })
    }

    pub(crate) fn notify_shape_changed(&self, body: &BodyId, delta: Owned<Vec3>) {
        for id in &self.by_body[&body.bits()] {
            let entry = self.entries.get(&id.0).expect("connected joint");
            // SAFETY: The constraint and its body are live. Jolt copies the delta.
            unsafe {
                Constraint_NotifyShapeChanged(entry.constraint(), body.as_raw(), delta.as_ptr());
            }
        }
    }
}

impl World {
    /// Attach a pair of rigid bodies, or use Jolt's fixed world body when second is None.
    /// Jolt stores body-local offsets in single precision. For high precision far from
    /// the origin, attach the joint to a nearby static body.
    pub fn add_joint(
        &mut self,
        first: &BodyId,
        second: Option<&BodyId>,
        joint: Joint,
    ) -> Result<JointId, Error> {
        if !self.contains(first)
            || second.is_some_and(|other| other == first || !self.contains(other))
        {
            return Err(Error::InvalidValue);
        }
        self.rigid(first)?;
        if let Some(body) = second {
            self.rigid(body)?;
        }
        if self.joint_count() >= u32::MAX as usize {
            return Err(Error::InvalidCapacity);
        }
        // SAFETY: `rigid` checked both bodies, and the world is borrowed exclusively.
        unsafe {
            let bodies = self.bodies_mut();
            let invalid;
            let end = if let Some(body) = second {
                body.as_raw()
            } else {
                invalid = BodyID_new();
                invalid.as_ptr()
            };
            // CreateConstraint returns a fresh object with zero references.
            // AddConstraint stores the first reference in Jolt's constraint manager.
            let native = joint.create(bodies, first.as_raw(), end)?;
            PhysicsSystem_AddConstraint(
                self.as_raw(),
                TwoBodyConstraint_as_Constraint(native.as_ptr()),
            );
            let id = self.joints.insert(first, second, native);
            BodyInterface_ActivateConstraint(bodies, native.as_ptr());
            Ok(id)
        }
    }

    /// The number of joints in this world.
    pub fn joint_count(&self) -> usize {
        self.joints.entries.len()
    }

    /// Whether the joint is still in this world.
    pub fn contains_joint(&self, id: &JointId) -> bool {
        self.joints.entries.get(&id.0).is_some()
    }

    /// The bodies connected by a joint. The second is None if it is attached to the world.
    pub fn joint_bodies(&self, id: &JointId) -> Option<(&BodyId, Option<&BodyId>)> {
        let entry = self.joints.entries.get(&id.0)?;
        Some((
            &entry.first.body,
            entry.second.as_ref().map(|end| &end.body),
        ))
    }

    /// Whether a joint is enabled, or None if it is no longer present.
    pub fn joint_enabled(&self, id: &JointId) -> Option<bool> {
        let entry = self.joints.entries.get(&id.0)?;
        // SAFETY: A stored entry has a live constraint.
        Some(unsafe { Constraint_GetEnabled(entry.constraint()) })
    }

    /// Returns false for a removed joint or one belonging to another world.
    pub fn set_joint_enabled(&mut self, id: &JointId, enabled: bool) -> bool {
        let Some(entry) = self.joints.entries.get(&id.0) else {
            return false;
        };
        // SAFETY: A stored entry has a live constraint, and the world is borrowed exclusively.
        unsafe {
            let constraint = entry.constraint();
            if Constraint_GetEnabled(constraint) != enabled {
                Constraint_SetEnabled(constraint, enabled);
                Constraint_ResetWarmStart(constraint);
                let native = entry.native.as_ptr();
                BodyInterface_ActivateConstraint(self.bodies_mut(), native);
            }
        }
        true
    }

    /// Removes a joint and wakes its bodies. Returns false if it is no longer present.
    pub fn remove_joint(&mut self, id: &JointId) -> bool {
        let Some(entry) = self.joints.remove(id) else {
            return false;
        };
        // SAFETY: The constraint and its bodies are live until this releases the constraint.
        unsafe {
            BodyInterface_ActivateConstraint(self.bodies_mut(), entry.native.as_ptr());
            PhysicsSystem_RemoveConstraint(self.as_raw(), entry.constraint());
        }
        true
    }

    pub(crate) fn remove_body_joints(&mut self, body: &BodyId) {
        while let Some(last) = self
            .joints
            .by_body
            .get(&body.bits())
            .and_then(|list| list.last())
            .cloned()
        {
            self.remove_joint(&last);
        }
    }
}
