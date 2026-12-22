//! Motors, limits and measurements for joints.

use crate::{
    Error, JointId, JointLimits, Rotation, Vector, World,
    joint::{Native, Origin},
    math::{conjugate, delta, nonnegative, product, read, to_rotation},
    sys::*,
    world::{check, checked_rotation, checked_vector},
};
use std::f32::consts::{PI, TAU};

/// How strongly a soft limit or a motor pulls towards its target.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Spring {
    /// Behaves the same for any mass. Zero hertz makes a limit rigid.
    Frequency {
        /// Oscillations per second.
        hertz: f32,
        /// Zero oscillates forever, and one settles as fast as possible without overshooting.
        damping: f32,
    },
    /// The usual spring constants, which move heavy bodies less.
    Stiffness {
        /// Newtons per meter, or newton meters per radian.
        stiffness: f32,
        /// Newton seconds per meter, or newton meter seconds per radian.
        damping: f32,
    },
    /// Spring constants per unit of the mass or inertia that the joint moves. Also behaves the same
    /// for any mass. Physics formats call this acceleration mode.
    Acceleration {
        /// Meters per second squared for each meter, or radians per second squared for each radian.
        stiffness: f32,
        /// Meters per second squared for each meter per second, or the same in radians.
        damping: f32,
    },
}

impl Spring {
    /// As hard as the solver can make it.
    pub const RIGID: Self = Self::Frequency {
        hertz: 0.,
        damping: 0.,
    };

    pub(crate) fn data(self) -> Result<SpringSettingsData, Error> {
        let (mode, value, damping) = match self {
            Self::Frequency { hertz, damping } => {
                (ESpringMode::FrequencyAndDamping, hertz, damping)
            }
            Self::Stiffness { stiffness, damping } => {
                (ESpringMode::StiffnessAndDamping, stiffness, damping)
            }
            Self::Acceleration { stiffness, damping } => (
                ESpringMode::MassNormalizedStiffnessAndDamping,
                stiffness,
                damping,
            ),
        };
        if !nonnegative(value) || !nonnegative(damping) {
            return Err(Error::InvalidValue);
        }
        Ok(SpringSettingsData {
            mMode: mode,
            // Jolt stores the stiffness in the same place.
            mFrequency: value,
            mDamping: damping,
        })
    }
}

/// The strength of a joint motor.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Motor {
    /// Pulls towards a target position. Velocity motors ignore it.
    pub spring: Spring,
    /// Lowest force in newtons, or torque in newton meters. Usually the negative of `max_force`.
    pub min_force: f32,
    /// Highest force in newtons, or torque in newton meters.
    pub max_force: f32,
}

impl Motor {
    /// A motor with Jolt's default spring and this much force or torque in both directions.
    pub fn new(max_force: f32) -> Self {
        Self {
            min_force: -max_force,
            max_force,
            ..Self::default()
        }
    }

    pub(crate) fn data(self) -> Result<MotorSettingsData, Error> {
        let limits = JointLimits::new(self.min_force, self.max_force);
        if !limits.within(-f32::MAX, f32::MAX) {
            return Err(Error::InvalidValue);
        }
        Ok(MotorSettingsData {
            mSpringSettings: self.spring.data()?,
            // Each motor reads only the pair that applies to it.
            mMinForceLimit: self.min_force,
            mMaxForceLimit: self.max_force,
            mMinTorqueLimit: self.min_force,
            mMaxTorqueLimit: self.max_force,
        })
    }
}

impl Default for Motor {
    /// As strong as needed.
    fn default() -> Self {
        Self {
            spring: Spring::Frequency {
                hertz: 2.,
                damping: 1.,
            },
            min_force: -f32::MAX,
            max_force: f32::MAX,
        }
    }
}

/// What a joint motor drives towards.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum MotorMode {
    /// Nothing. The joint moves freely, apart from its friction.
    #[default]
    Off,
    /// The target velocity.
    Velocity,
    /// The target position or rotation.
    Position,
    /// Both targets. Use this to follow an animation.
    PositionAndVelocity,
}

impl From<MotorMode> for EMotorState {
    fn from(mode: MotorMode) -> Self {
        match mode {
            MotorMode::Off => Self::Off,
            MotorMode::Velocity => Self::Velocity,
            MotorMode::Position => Self::Position,
            MotorMode::PositionAndVelocity => Self::PositionAndVelocity,
        }
    }
}

/// Part of a joint that has its own motor, limits or friction.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum JointAxis {
    /// The only one, for hinges, sliders, distances, pulleys and paths.
    Main,
    /// Both swing axes of a swing-twist joint.
    Swing,
    /// The twist of a swing-twist joint.
    Twist,
    /// Movement along X, for a joint with six degrees of freedom.
    TranslationX,
    /// Movement along Y.
    TranslationY,
    /// Movement along Z.
    TranslationZ,
    /// Rotation around X.
    RotationX,
    /// Rotation around Y.
    RotationY,
    /// Rotation around Z.
    RotationZ,
}

impl JointAxis {
    fn six_dof(self) -> Option<SixDOFConstraintSettings_EAxis> {
        Some(match self {
            Self::Main | Self::Swing | Self::Twist => return None,
            Self::TranslationX => SixDOFConstraintSettings_EAxis::TranslationX,
            Self::TranslationY => SixDOFConstraintSettings_EAxis::TranslationY,
            Self::TranslationZ => SixDOFConstraintSettings_EAxis::TranslationZ,
            Self::RotationX => SixDOFConstraintSettings_EAxis::RotationX,
            Self::RotationY => SixDOFConstraintSettings_EAxis::RotationY,
            Self::RotationZ => SixDOFConstraintSettings_EAxis::RotationZ,
        })
    }
}

/// Where a motor moves its joint. The space is that of the joint, as seen from the first body.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum JointTarget {
    /// The angle of a hinge in radians, the position of a slider in meters, or the fraction along
    /// a path.
    Position(f32),
    /// The speed of a hinge, slider or path, in radians or meters per second.
    Velocity(f32),
    /// The offset of a joint with six degrees of freedom, in meters.
    Translation(Vector),
    /// The velocity of a joint with six degrees of freedom, in meters per second.
    LinearVelocity(Vector),
    /// The rotation of a swing-twist joint or one with six degrees of freedom.
    Rotation(Rotation),
    /// The angular velocity of a swing-twist joint or one with six degrees of freedom, in radians
    /// per second.
    AngularVelocity(Vector),
}

/// The size of the impulses that a joint applied during the last collision step. Divide by the
/// duration of that step for the force or torque, for example to break a joint under load.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct JointImpulse {
    /// Newton seconds that held the bodies in place.
    pub linear: f32,
    /// Newton meter seconds that held their orientation.
    pub angular: f32,
    /// Newton seconds from motors or friction.
    pub linear_motor: f32,
    /// Newton meter seconds from motors or friction.
    pub angular_motor: f32,
}

fn length(parts: &[f32]) -> f32 {
    parts.iter().map(|x| x * x).sum::<f32>().sqrt()
}

fn size<const N: usize>(get: impl FnOnce(*mut [f32; N])) -> f32 {
    length(&read(get))
}

/// Jolt has no direct way to read this. The caller supplies a live constraint.
unsafe fn swing_shape(joint: *const SixDOFConstraint) -> ESwingType {
    // SAFETY: The caller supplies a live constraint. Its settings have the matching type.
    unsafe {
        let settings = SixDOFConstraint_GetConstraintSettings(joint);
        let base = Ref_ConstraintSettings_GetPtr(settings.as_ptr());
        let base = TwoBodyConstraintSettings_from_ConstraintSettings(base);
        let settings = SixDOFConstraintSettings_from_TwoBodyConstraintSettings(base);
        SixDOFConstraintSettings_mSwingType(settings)
    }
}

impl World {
    fn native_joint(&self, id: &JointId) -> Result<Native, Error> {
        self.joints.native(id).ok_or(Error::InvalidJoint)
    }

    fn native_with_origin(&self, id: &JointId) -> Result<(Native, Origin), Error> {
        let joint = self.joints.native_with_origin(id);
        joint.ok_or(Error::InvalidJoint)
    }

    fn wake_joint(&mut self, id: &JointId) {
        let joint = self.joint_as_raw(id).expect("checked joint");
        // SAFETY: The joint and its bodies are live, and the world is borrowed exclusively.
        unsafe { BodyInterface_ActivateConstraint(self.bodies_mut(), joint) }
    }

    /// Sets a motor's strength and turns it on or off. Wakes the joint's bodies.
    ///
    /// Hinges, sliders and paths have one motor. Swing-twist joints have one for the swing and one
    /// for the twist. Joints with six degrees of freedom have one for each axis that isn't fixed.
    pub fn set_joint_motor(
        &mut self,
        id: &JointId,
        axis: JointAxis,
        mode: MotorMode,
        motor: Motor,
    ) -> Result<(), Error> {
        let native = self.native_joint(id)?;
        let data = motor.data()?;
        let data = &raw const data;
        let state = mode.into();
        // SAFETY: A stored joint is live and the world is borrowed exclusively. The settings are
        // part of the constraint.
        unsafe {
            match (native, axis) {
                (Native::Hinge(c), JointAxis::Main) => {
                    MotorSettings_write(HingeConstraint_GetMotorSettings(c), data);
                    HingeConstraint_SetMotorState(c, state);
                }
                (Native::Slider(c), JointAxis::Main) => {
                    MotorSettings_write(SliderConstraint_GetMotorSettings(c), data);
                    SliderConstraint_SetMotorState(c, state);
                }
                (Native::Path(c), JointAxis::Main) => {
                    MotorSettings_write(PathConstraint_GetPositionMotorSettings(c), data);
                    PathConstraint_SetPositionMotorState(c, state);
                }
                (Native::SwingTwist(c), JointAxis::Swing) => {
                    MotorSettings_write(SwingTwistConstraint_GetSwingMotorSettings(c), data);
                    SwingTwistConstraint_SetSwingMotorState(c, state);
                }
                (Native::SwingTwist(c), JointAxis::Twist) => {
                    MotorSettings_write(SwingTwistConstraint_GetTwistMotorSettings(c), data);
                    SwingTwistConstraint_SetTwistMotorState(c, state);
                }
                (Native::SixDof(c), _) => {
                    let axis = axis.six_dof().ok_or(Error::InvalidJoint)?;
                    if SixDOFConstraint_IsFixedAxis(c, axis) {
                        return Err(Error::InvalidJoint);
                    }
                    let settings =
                        SixDOFConstraint_GetMotorSettings_SixDOFConstraintSettings_EAxis(c, axis);
                    MotorSettings_write(settings, data);
                    SixDOFConstraint_SetMotorState(c, axis, state);
                }
                _ => return Err(Error::InvalidJoint),
            }
        }
        self.wake_joint(id);
        Ok(())
    }

    /// Sets what the joint's motors drive towards, and wakes its bodies. This has no effect until
    /// [`Self::set_joint_motor`] turns a motor on.
    pub fn set_joint_target(&mut self, id: &JointId, target: JointTarget) -> Result<(), Error> {
        let finite = |v: f32| v.is_finite().then_some(v).ok_or(Error::InvalidValue);
        let (native, origin) = self.native_with_origin(id)?;
        // SAFETY: A stored joint is live and the world is borrowed exclusively. Jolt copies the
        // values.
        unsafe {
            match (native, target) {
                (Native::Hinge(c), JointTarget::Position(v)) => {
                    let mut angle = finite(v)? - origin.main();
                    if !HingeConstraint_HasLimits(c) {
                        // Jolt takes off one turn at a time.
                        angle %= TAU;
                    }
                    HingeConstraint_SetTargetAngle(c, angle);
                }
                (Native::Hinge(c), JointTarget::Velocity(v)) => {
                    HingeConstraint_SetTargetAngularVelocity(c, finite(v)?);
                }
                (Native::Slider(c), JointTarget::Position(v)) => {
                    SliderConstraint_SetTargetPosition(c, finite(v)? - origin.main());
                }
                (Native::Slider(c), JointTarget::Velocity(v)) => {
                    SliderConstraint_SetTargetVelocity(c, finite(v)?);
                }
                (Native::Path(c), JointTarget::Position(v)) => {
                    let path = PathConstraint_GetPath(c);
                    let end = PathConstraintPath_GetPathMaxFraction(path);
                    if !PathConstraintPath_IsLooping(path) && !(0.0..=end).contains(&v) {
                        return Err(Error::InvalidValue);
                    }
                    PathConstraint_SetTargetPathFraction(c, finite(v)?);
                }
                (Native::Path(c), JointTarget::Velocity(v)) => {
                    PathConstraint_SetTargetVelocity(c, finite(v)?);
                }
                (Native::SwingTwist(c), JointTarget::Rotation(q)) => {
                    SwingTwistConstraint_SetTargetOrientationCS(c, &checked_rotation(q)?);
                }
                (Native::SwingTwist(c), JointTarget::AngularVelocity(v)) => {
                    SwingTwistConstraint_SetTargetAngularVelocityCS(c, &checked_vector(v)?);
                }
                (Native::SixDof(c), JointTarget::Translation(v)) => {
                    let v = delta(checked_vector(v)?, origin.linear());
                    SixDOFConstraint_SetTargetPositionCS(c, &raw const v);
                }
                (Native::SixDof(c), JointTarget::LinearVelocity(v)) => {
                    SixDOFConstraint_SetTargetVelocityCS(c, &checked_vector(v)?);
                }
                (Native::SixDof(c), JointTarget::Rotation(q)) => {
                    let q = product(checked_rotation(q)?, conjugate(origin.rotation()));
                    SixDOFConstraint_SetTargetOrientationCS(c, &raw const q);
                }
                (Native::SixDof(c), JointTarget::AngularVelocity(v)) => {
                    SixDOFConstraint_SetTargetAngularVelocityCS(c, &checked_vector(v)?);
                }
                _ => return Err(Error::InvalidJoint),
            }
        }
        self.wake_joint(id);
        Ok(())
    }

    /// Changes how far a joint can move, and wakes its bodies. The ranges are those of the
    /// [`crate::Joint`] that created it.
    ///
    /// Hinges and sliders need zero in the new range, and other axes can only be fixed at zero. If
    /// the axis didn't start with such a range (see [`Self::add_joint_with_frames`]), this holds
    /// for the middle of the range it started with instead.
    ///
    /// For a swing-twist joint, `Twist` sets the range of the twist and `Swing` isn't supported. For
    /// six degrees of freedom with [`crate::SwingShape::Cone`], the limits around Y and Z must be
    /// symmetric.
    pub fn set_joint_limits(
        &mut self,
        id: &JointId,
        axis: JointAxis,
        limits: JointLimits,
    ) -> Result<(), Error> {
        let JointLimits { min, max } = limits;
        let (native, origin) = self.native_with_origin(id)?;
        // SAFETY: A stored joint is live and the world is borrowed exclusively. The limits are in
        // the range that each type of constraint accepts.
        unsafe {
            match (native, axis) {
                (Native::Hinge(c), JointAxis::Main) => {
                    let limits = origin.hinge(limits)?;
                    HingeConstraint_SetLimits(c, limits.min, limits.max);
                }
                (Native::Slider(c), JointAxis::Main) => {
                    let limits = origin.limits(Origin::SLIDER, limits, true)?;
                    SliderConstraint_SetLimits(c, limits.min, limits.max);
                }
                (Native::Distance(c), JointAxis::Main) => {
                    check(limits.within(0., f32::MAX))?;
                    DistanceConstraint_SetDistance(c, min, max);
                }
                (Native::Pulley(c), JointAxis::Main) => {
                    check(limits.within(0., f32::MAX))?;
                    PulleyConstraint_SetLength(c, min, max);
                }
                (Native::SwingTwist(c), JointAxis::Twist) => {
                    check(limits.within(-PI, PI))?;
                    // Jolt checks the order of the limits after each change.
                    if min <= SwingTwistConstraint_GetTwistMaxAngle(c) {
                        SwingTwistConstraint_SetTwistMinAngle(c, min);
                        SwingTwistConstraint_SetTwistMaxAngle(c, max);
                    } else {
                        SwingTwistConstraint_SetTwistMaxAngle(c, max);
                        SwingTwistConstraint_SetTwistMinAngle(c, min);
                    }
                }
                (Native::SixDof(c), _) => {
                    let axis = axis.six_dof().ok_or(Error::InvalidJoint)?.0 as usize;
                    let JointLimits { min, max } = origin.limits(axis, limits, false)?;
                    if axis > 3 && min != -max && swing_shape(c) == ESwingType::Cone {
                        return Err(Error::InvalidValue);
                    }
                    let (mut low, mut high) = if axis < 3 {
                        (
                            read(|v| SixDOFConstraint_GetTranslationLimitsMin_into(c, v)),
                            read(|v| SixDOFConstraint_GetTranslationLimitsMax_into(c, v)),
                        )
                    } else {
                        (
                            read(|v| SixDOFConstraint_GetRotationLimitsMin_into(c, v)),
                            read(|v| SixDOFConstraint_GetRotationLimitsMax_into(c, v)),
                        )
                    };
                    low[axis % 3] = min;
                    high[axis % 3] = max;
                    if axis < 3 {
                        SixDOFConstraint_SetTranslationLimits(c, &raw const low, &raw const high);
                    } else {
                        SixDOFConstraint_SetRotationLimits(c, &raw const low, &raw const high);
                    }
                }
                _ => return Err(Error::InvalidJoint),
            }
        }
        self.wake_joint(id);
        Ok(())
    }

    /// Makes the limits of a hinge, slider, distance or translation axis soft, or rigid again.
    /// Wakes the joint's bodies.
    pub fn set_joint_limit_spring(
        &mut self,
        id: &JointId,
        axis: JointAxis,
        spring: Spring,
    ) -> Result<(), Error> {
        let spring = spring.data()?;
        let spring = &raw const spring;
        // SAFETY: A stored joint is live and the world is borrowed exclusively. Jolt copies the
        // spring.
        unsafe {
            match (self.native_joint(id)?, axis) {
                (Native::Hinge(c), JointAxis::Main) => {
                    HingeConstraint_SetLimitsSpringSettings(c, spring);
                }
                (Native::Slider(c), JointAxis::Main) => {
                    SliderConstraint_SetLimitsSpringSettings(c, spring);
                }
                (Native::Distance(c), JointAxis::Main) => {
                    DistanceConstraint_SetLimitsSpringSettings(c, spring);
                }
                (
                    Native::SixDof(c),
                    JointAxis::TranslationX | JointAxis::TranslationY | JointAxis::TranslationZ,
                ) => {
                    let axis = axis.six_dof().expect("translation axis");
                    SixDOFConstraint_SetLimitsSpringSettings(c, axis, spring);
                }
                _ => return Err(Error::InvalidJoint),
            }
        }
        self.wake_joint(id);
        Ok(())
    }

    /// Sets the largest force in newtons, or torque in newton meters, with which a joint resists
    /// movement while its motor is off. Swing-twist joints share one value for all axes.
    pub fn set_joint_friction(
        &mut self,
        id: &JointId,
        axis: JointAxis,
        max_force: f32,
    ) -> Result<(), Error> {
        if !nonnegative(max_force) {
            return Err(Error::InvalidValue);
        }
        // SAFETY: A stored joint is live and the world is borrowed exclusively.
        unsafe {
            match (self.native_joint(id)?, axis) {
                (Native::Hinge(c), JointAxis::Main) => {
                    HingeConstraint_SetMaxFrictionTorque(c, max_force);
                }
                (Native::Slider(c), JointAxis::Main) => {
                    SliderConstraint_SetMaxFrictionForce(c, max_force);
                }
                (Native::Path(c), JointAxis::Main) => {
                    PathConstraint_SetMaxFrictionForce(c, max_force);
                }
                (Native::SwingTwist(c), JointAxis::Swing | JointAxis::Twist) => {
                    SwingTwistConstraint_SetMaxFrictionTorque(c, max_force);
                }
                (Native::SixDof(c), _) => {
                    let axis = axis.six_dof().ok_or(Error::InvalidJoint)?;
                    SixDOFConstraint_SetMaxFriction(c, axis, max_force);
                }
                _ => return Err(Error::InvalidJoint),
            }
        }
        Ok(())
    }

    /// The angle of a hinge in radians, the position of a slider in meters, the fraction along a
    /// path, or the length of a pulley's rope. Returns None for other joints and removed ones.
    ///
    /// Exclusive access to the world lets this read the bodies without locking them.
    pub fn joint_position(&mut self, id: &JointId) -> Option<f32> {
        // SAFETY: A stored joint and its bodies are live, and the world is borrowed exclusively.
        unsafe {
            let (native, origin) = self.joints.native_with_origin(id)?;
            Some(match native {
                Native::Hinge(c) => HingeConstraint_GetCurrentAngle(c) + origin.main(),
                Native::Slider(c) => SliderConstraint_GetCurrentPosition(c) + origin.main(),
                Native::Path(c) => PathConstraint_GetPathFraction(c),
                Native::Pulley(c) => PulleyConstraint_GetCurrentLength(c),
                _ => return None,
            })
        }
    }

    /// The rotation of a swing-twist joint or one with six degrees of freedom, in the space that
    /// [`JointTarget::Rotation`] uses. Returns None for other joints and removed ones.
    pub fn joint_rotation(&mut self, id: &JointId) -> Option<Rotation> {
        // SAFETY: A stored joint and its bodies are live, and the world is borrowed exclusively.
        unsafe {
            let (native, origin) = self.joints.native_with_origin(id)?;
            Some(to_rotation(match native {
                Native::SwingTwist(c) => {
                    read(|q| SwingTwistConstraint_GetRotationInConstraintSpace_into(c, q))
                }
                Native::SixDof(c) => product(
                    read(|q| SixDOFConstraint_GetRotationInConstraintSpace_into(c, q)),
                    origin.rotation(),
                ),
                _ => return None,
            }))
        }
    }

    /// The impulses that the joint applied during the last collision step, or None if it was
    /// removed.
    pub fn joint_impulse(&self, id: &JointId) -> Option<JointImpulse> {
        let mut out = JointImpulse::default();
        // SAFETY: A stored joint is live. Only a step, which needs exclusive access, changes its
        // impulses.
        unsafe {
            match self.joints.native(id)? {
                Native::Fixed(c) => {
                    out.linear = size(|v| FixedConstraint_GetTotalLambdaPosition_into(c, v));
                    out.angular = size(|v| FixedConstraint_GetTotalLambdaRotation_into(c, v));
                }
                Native::Point(c) => {
                    out.linear = size(|v| PointConstraint_GetTotalLambdaPosition_into(c, v));
                }
                Native::Distance(c) => {
                    out.linear = DistanceConstraint_GetTotalLambdaPosition(c).abs();
                }
                Native::Hinge(c) => {
                    out.linear = size(|v| HingeConstraint_GetTotalLambdaPosition_into(c, v));
                    out.angular = length(&[
                        size(|v| HingeConstraint_GetTotalLambdaRotation_into(c, v)),
                        HingeConstraint_GetTotalLambdaRotationLimits(c),
                    ]);
                    out.angular_motor = HingeConstraint_GetTotalLambdaMotor(c).abs();
                }
                Native::Slider(c) => {
                    out.linear = length(&[
                        size(|v| SliderConstraint_GetTotalLambdaPosition_into(c, v)),
                        SliderConstraint_GetTotalLambdaPositionLimits(c),
                    ]);
                    out.angular = size(|v| SliderConstraint_GetTotalLambdaRotation_into(c, v));
                    out.linear_motor = SliderConstraint_GetTotalLambdaMotor(c).abs();
                }
                Native::Cone(c) => {
                    out.linear = size(|v| ConeConstraint_GetTotalLambdaPosition_into(c, v));
                    out.angular = ConeConstraint_GetTotalLambdaRotation(c).abs();
                }
                Native::SwingTwist(c) => {
                    out.linear = size(|v| SwingTwistConstraint_GetTotalLambdaPosition_into(c, v));
                    out.angular = length(&[
                        SwingTwistConstraint_GetTotalLambdaTwist(c),
                        SwingTwistConstraint_GetTotalLambdaSwingY(c),
                        SwingTwistConstraint_GetTotalLambdaSwingZ(c),
                    ]);
                    out.angular_motor =
                        size(|v| SwingTwistConstraint_GetTotalLambdaMotor_into(c, v));
                }
                Native::SixDof(c) => {
                    out.linear = size(|v| SixDOFConstraint_GetTotalLambdaPosition_into(c, v));
                    out.angular = size(|v| SixDOFConstraint_GetTotalLambdaRotation_into(c, v));
                    out.linear_motor =
                        size(|v| SixDOFConstraint_GetTotalLambdaMotorTranslation_into(c, v));
                    out.angular_motor =
                        size(|v| SixDOFConstraint_GetTotalLambdaMotorRotation_into(c, v));
                }
                Native::Path(c) => {
                    out.linear = length(&[
                        size(|v| PathConstraint_GetTotalLambdaPosition_into(c, v)),
                        PathConstraint_GetTotalLambdaPositionLimits(c),
                    ]);
                    // Jolt uses one or the other, depending on how the rotation is constrained.
                    out.angular = size(|v| PathConstraint_GetTotalLambdaRotationHinge_into(c, v))
                        + size(|v| PathConstraint_GetTotalLambdaRotation_into(c, v));
                    out.linear_motor = PathConstraint_GetTotalLambdaMotor(c).abs();
                }
                Native::Pulley(c) => {
                    out.linear = PulleyConstraint_GetTotalLambdaPosition(c).abs();
                }
                Native::Gear(c) => out.angular = GearConstraint_GetTotalLambda(c).abs(),
                Native::RackAndPinion(c) => {
                    out.angular = RackAndPinionConstraint_GetTotalLambda(c).abs();
                }
            }
        }
        Some(out)
    }

    /// Makes the solver work harder on a joint. Higher priorities are solved last, which makes
    /// them more accurate. Zero steps use the world's settings. The bodies touching each other
    /// use the most steps that any of their joints asks for.
    pub fn set_joint_solver(
        &mut self,
        id: &JointId,
        priority: u32,
        velocity_steps: u8,
        position_steps: u8,
    ) -> Result<(), Error> {
        let joint = self.joint_as_raw(id).ok_or(Error::InvalidJoint)?;
        // SAFETY: A stored joint is live and the world is borrowed exclusively. Jolt stores the
        // step counts in eight bits.
        unsafe {
            let constraint = TwoBodyConstraint_as_Constraint(joint);
            Constraint_SetConstraintPriority(constraint, priority);
            Constraint_SetNumVelocityStepsOverride(constraint, velocity_steps.into());
            Constraint_SetNumPositionStepsOverride(constraint, position_steps.into());
        }
        Ok(())
    }
}
