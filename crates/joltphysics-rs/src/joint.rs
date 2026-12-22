//! Mechanical constraints between rigid bodies.

use crate::{
    BodyId, Error, Motion, Position, Real, Rotation, Vector, World,
    handles::{Handle, Store},
    math::{
        about, conjugate, cross, product, read, rotate, to_local, to_position, to_rotation,
        to_vector,
    },
    shape::center_of_mass,
    sys::*,
    world::{check, checked_position, checked_rotation},
};
use std::{
    collections::HashMap,
    f32::consts::{PI, TAU},
    ptr::{self, NonNull},
};

/// Anchors and axes are in world space. Distances use meters and angles use radians. A range of at
/// least a full turn doesn't limit an angle.
///
/// The initial pose of the bodies defines zero, which the limits of a hinge or slider must include.
/// With [`World::add_joint_with_frames`], the frames replace world space and define zero instead,
/// and any range works.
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
    /// Rotate about one axis through the anchor.
    Hinge {
        /// World-space point that the axis passes through.
        anchor: Position,
        /// World-space axis of any nonzero length.
        axis: Vector,
        /// Lowest angle.
        min_angle: f32,
        /// Highest angle, above the lowest.
        max_angle: f32,
    },
    /// Slide along an axis from the initial position without rotating.
    Slider {
        /// World-space axis of any nonzero length.
        axis: Vector,
        /// Lowest displacement.
        min: f32,
        /// Highest displacement, above the lowest.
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
    /// Hold a limb by its anchor, limiting how far it swings and twists. Ragdolls use this for
    /// shoulders and hips.
    SwingTwist {
        /// World-space point shared by both bodies.
        anchor: Position,
        /// World-space axis along the limb, of any nonzero length.
        twist_axis: Vector,
        /// World-space axis of the swing measured by `plane_half_angle`, across the limb.
        plane_axis: Vector,
        /// Largest swing around the axis perpendicular to the other two, from zero through π.
        normal_half_angle: f32,
        /// Largest swing around `plane_axis`, from zero through π.
        plane_half_angle: f32,
        /// Range of the twist, between -π and π.
        twist: JointLimits,
        /// How the two swings combine.
        swing: SwingShape,
    },
    /// Limit, free or fix each axis separately.
    SixDof {
        /// World-space point shared by both bodies.
        anchor: Position,
        /// World-space X axis of the joint, of any nonzero length.
        x_axis: Vector,
        /// World-space Y axis of the joint, across the X axis.
        y_axis: Vector,
        /// Meters along X, Y and Z, then radians around them. The rotation is a twist around X,
        /// then a swing around an axis between Y and Z.
        limits: [JointLimits; 6],
        /// How rotations around Y and Z combine. A cone needs symmetric limits for both.
        swing: SwingShape,
    },
    /// Hang two bodies from a rope that runs over two fixed points.
    Pulley {
        /// World-space attachment point on the first body.
        first: Position,
        /// World-space attachment point on the second body.
        second: Position,
        /// World-space point above the first body.
        first_pulley: Position,
        /// World-space point above the second body.
        second_pulley: Position,
        /// How many times the second side of the rope counts, as in a block and tackle.
        ratio: f32,
        /// Range of the first length plus `ratio` times the second. None makes the initial length
        /// the maximum.
        length: Option<JointLimits>,
    },
    /// Make two bodies turn together. Also connect each to its axle with a hinge, and pass both
    /// hinges to [`World::link_gears`] to stop the gears from drifting. Both bodies must stay
    /// dynamic.
    Gear {
        /// World-space axis of the first gear, of any nonzero length.
        first_axis: Vector,
        /// World-space axis of the second gear, of any nonzero length.
        second_axis: Vector,
        /// Turns of the first gear for each turn of the second, in the opposite direction.
        /// Equals the teeth of the second divided by the teeth of the first.
        ratio: f32,
    },
    /// Make the first body turn as the second slides. Also connect them to their frame with a hinge
    /// and a slider, and pass both to [`World::link_gears`] to stop the gears from drifting. Both
    /// bodies must stay dynamic.
    RackAndPinion {
        /// World-space axis of the pinion, of any nonzero length.
        pinion_axis: Vector,
        /// World-space direction in which the rack slides, of any nonzero length.
        rack_axis: Vector,
        /// Radians that the pinion turns for each meter the rack moves.
        ratio: f32,
    },
}

/// Where a joint attaches to a body: the origin and axes of the joint, relative to the body's
/// origin.
#[derive(Debug, Clone, Copy)]
pub struct JointFrame {
    /// Origin of the joint in the space of the body.
    pub position: Position,
    /// Orientation of the joint relative to the body. A unit quaternion, in XYZW order with array
    /// math.
    pub rotation: Rotation,
}

impl JointFrame {
    /// Creates a frame from its origin and orientation. The rotation is in XYZW order.
    pub fn new(position: impl Into<[Real; 3]>, rotation: impl Into<[f32; 4]>) -> Self {
        Self {
            position: to_position(position.into()),
            rotation: to_rotation(rotation.into()),
        }
    }

    /// Jolt measures from the center of mass of a body instead of its origin.
    fn relative_to(self, center: [f32; 3]) -> Result<([Real; 3], [f32; 4]), Error> {
        let origin = checked_position(self.position)?;
        Ok((
            std::array::from_fn(|i| origin[i] - Real::from(center[i])),
            checked_rotation(self.rotation)?,
        ))
    }
}

/// The space that the anchors and axes of a joint are in.
#[derive(Clone, Copy)]
pub(crate) enum JointSpace {
    World,
    /// The pose of the joint relative to the center of mass of each body.
    Bodies([([Real; 3], [f32; 4]); 2]),
}

impl JointSpace {
    fn native(self) -> EConstraintSpace {
        match self {
            Self::World => EConstraintSpace::WorldSpace,
            Self::Bodies(_) => EConstraintSpace::LocalToBodyCOM,
        }
    }

    /// The point relative to one of the bodies.
    fn point(self, body: usize, point: Position) -> Result<[Real; 3], Error> {
        let point = checked_position(point)?;
        let Self::Bodies(frames) = self else {
            return Ok(point);
        };
        let (origin, rotation) = frames[body];
        let offset = rotate(rotation, point.map(to_local));
        checked_position(std::array::from_fn(|i| origin[i] + Real::from(offset[i])))
    }

    /// The point relative to both bodies.
    fn points(self, point: Position) -> Result<[[Real; 3]; 2], Error> {
        Ok([self.point(0, point)?, self.point(1, point)?])
    }

    /// The unit axis relative to one of the bodies.
    fn axis(self, body: usize, axis: [f32; 3]) -> Result<[f32; 3], Error> {
        match self {
            Self::World => Ok(axis),
            Self::Bodies(frames) => unit_axis(rotate(frames[body].1, axis)),
        }
    }

    /// The unit axis relative to both bodies.
    fn axes(self, axis: [f32; 3]) -> Result<[[f32; 3]; 2], Error> {
        Ok([self.axis(0, axis)?, self.axis(1, axis)?])
    }
}

/// A range of movement for a joint, in meters or radians.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct JointLimits {
    /// Lowest value.
    pub min: f32,
    /// Highest value.
    pub max: f32,
}

impl JointLimits {
    /// Any movement.
    pub const FREE: Self = Self::new(-f32::MAX, f32::MAX);
    /// No movement.
    pub const FIXED: Self = Self::new(0., 0.);

    /// Creates limits from the lowest and highest values.
    pub const fn new(min: f32, max: f32) -> Self {
        Self { min, max }
    }

    /// Both limits are inside the range and in order.
    pub(crate) fn within(self, min: f32, max: f32) -> bool {
        min <= self.min && self.min <= self.max && self.max <= max
    }

    /// Whether Jolt can limit `axis` to this range, with axes as in [`Joint::SixDof`]. `only` is
    /// for the axis of a hinge or slider, which starts at zero and needs room to move. A joint with
    /// six degrees of freedom only holds an axis at zero.
    fn fits(self, axis: usize, only: bool) -> bool {
        let end = if axis < 3 || self == Self::FREE {
            f32::MAX
        } else {
            PI
        };
        self.within(-end, end)
            && (self.min < self.max || (self == Self::FIXED && !only))
            && (!only || (self.min <= 0. && self.max >= 0.))
    }

    /// Rotations don't have limits a full turn apart. Jolt couldn't tell those just below from
    /// them.
    fn wrapped(self, axis: usize) -> Self {
        if axis >= 3 && self.max - self.min > TAU - 1e-4 {
            Self::FREE
        } else {
            self
        }
    }

    /// The middle, or the end if there is only one.
    fn middle(self) -> f32 {
        if self.min == -f32::MAX {
            self.max
        } else if self.max == f32::MAX {
            self.min
        } else {
            0.5 * self.min + 0.5 * self.max
        }
    }
}

/// What a joint measures on each axis where Jolt measures zero, with axes as in [`Joint::SixDof`].
/// Hinges turn around X, and sliders move along it.
///
/// This is zero for limits that Jolt takes as they are. For others, the joint attaches to the
/// bodies in a different place.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub(crate) struct Origin([f32; 6]);

impl Origin {
    pub(crate) const SLIDER: usize = 0;
    pub(crate) const HINGE: usize = 3;

    fn of(joint: &Joint) -> Self {
        let on = |axis, limits: JointLimits, only| {
            let limits = limits.wrapped(axis);
            if limits.fits(axis, only) {
                0.
            } else {
                limits.middle()
            }
        };
        let mut origin = Self::default();
        match *joint {
            Joint::Hinge {
                min_angle,
                max_angle,
                ..
            } => {
                let limits = JointLimits::new(min_angle, max_angle);
                origin.0[Self::HINGE] = on(Self::HINGE, limits, true);
            }
            Joint::Slider { min, max, .. } => {
                origin.0[Self::SLIDER] = on(Self::SLIDER, JointLimits::new(min, max), true);
            }
            Joint::SixDof { limits, .. } => {
                origin.0 = std::array::from_fn(|axis| on(axis, limits[axis], false));
            }
            _ => {}
        }
        origin
    }

    pub(crate) fn linear(self) -> [f32; 3] {
        std::array::from_fn(|axis| self.0[axis])
    }

    /// What the only axis of a hinge or slider measures at Jolt's zero.
    pub(crate) fn main(self) -> f32 {
        self.0[Self::SLIDER] + self.0[Self::HINGE]
    }

    /// The rotation at Jolt's zero.
    pub(crate) fn rotation(self) -> [f32; 4] {
        let [_, _, _, x, y, z] = self.0;
        let twist = about([1., 0., 0.], x);
        let angle = y.hypot(z);
        if angle == 0. {
            return twist;
        }
        product(about([0., y / angle, z / angle], angle), twist)
    }

    /// The limits of an axis for Jolt. `only` is as in [`JointLimits::fits`].
    pub(crate) fn limits(
        self,
        axis: usize,
        limits: JointLimits,
        only: bool,
    ) -> Result<JointLimits, Error> {
        let limits = limits.wrapped(axis);
        // Ends that don't limit anything stay.
        let end = |end: f32| {
            if end.abs() == f32::MAX {
                end
            } else {
                end - self.0[axis]
            }
        };
        let limits = JointLimits::new(end(limits.min), end(limits.max));
        check(limits.fits(axis, only))?;
        Ok(limits)
    }

    /// The limits of a hinge for Jolt, which counts half a turn to each side as free.
    pub(crate) fn hinge(self, limits: JointLimits) -> Result<JointLimits, Error> {
        let JointLimits { min, max } = self.limits(Self::HINGE, limits, true)?;
        Ok(JointLimits::new(min.max(-PI), max.min(PI)))
    }
}

/// How a joint combines the limits of its two swing axes.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum SwingShape {
    /// Swing within an elliptical cone.
    #[default]
    Cone,
    /// Limit each axis separately. This stays stable for large swings.
    Pyramid,
}

impl From<SwingShape> for ESwingType {
    fn from(shape: SwingShape) -> Self {
        match shape {
            SwingShape::Cone => Self::Cone,
            SwingShape::Pyramid => Self::Pyramid,
        }
    }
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

    /// Creates a [`Joint::SwingTwist`]. The half angles limit the swings around the normal and
    /// plane axes.
    pub fn swing_twist(
        anchor: impl Into<[Real; 3]>,
        twist_axis: impl Into<[f32; 3]>,
        plane_axis: impl Into<[f32; 3]>,
        [normal_half_angle, plane_half_angle]: [f32; 2],
        twist: JointLimits,
    ) -> Self {
        Self::SwingTwist {
            anchor: to_position(anchor.into()),
            twist_axis: to_vector(twist_axis.into()),
            plane_axis: to_vector(plane_axis.into()),
            normal_half_angle,
            plane_half_angle,
            twist,
            swing: SwingShape::Cone,
        }
    }

    /// Creates a [`Joint::SixDof`] with pyramid swing limits.
    pub fn six_dof(
        anchor: impl Into<[Real; 3]>,
        x_axis: impl Into<[f32; 3]>,
        y_axis: impl Into<[f32; 3]>,
        limits: [JointLimits; 6],
    ) -> Self {
        Self::SixDof {
            anchor: to_position(anchor.into()),
            x_axis: to_vector(x_axis.into()),
            y_axis: to_vector(y_axis.into()),
            limits,
            swing: SwingShape::Pyramid,
        }
    }

    /// Creates a [`Joint::Pulley`] whose rope keeps its initial length.
    pub fn pulley(
        first: impl Into<[Real; 3]>,
        second: impl Into<[Real; 3]>,
        first_pulley: impl Into<[Real; 3]>,
        second_pulley: impl Into<[Real; 3]>,
        ratio: f32,
    ) -> Self {
        Self::Pulley {
            first: to_position(first.into()),
            second: to_position(second.into()),
            first_pulley: to_position(first_pulley.into()),
            second_pulley: to_position(second_pulley.into()),
            ratio,
            length: None,
        }
    }

    /// Creates a [`Joint::Gear`].
    pub fn gear(
        first_axis: impl Into<[f32; 3]>,
        second_axis: impl Into<[f32; 3]>,
        ratio: f32,
    ) -> Self {
        Self::Gear {
            first_axis: to_vector(first_axis.into()),
            second_axis: to_vector(second_axis.into()),
            ratio,
        }
    }

    /// Creates a [`Joint::RackAndPinion`].
    pub fn rack_and_pinion(
        pinion_axis: impl Into<[f32; 3]>,
        rack_axis: impl Into<[f32; 3]>,
        ratio: f32,
    ) -> Self {
        Self::RackAndPinion {
            pinion_axis: to_vector(pinion_axis.into()),
            rack_axis: to_vector(rack_axis.into()),
            ratio,
        }
    }

    /// The caller must have registered Jolt's allocator.
    pub(crate) unsafe fn settings(
        self,
        space: JointSpace,
    ) -> Result<Owned<TwoBodyConstraintSettings>, Error> {
        // Creates native settings with these fields and Jolt's defaults for the others.
        macro_rules! native {
            ($data:ident { $($field:ident: $value:expr,)* }) => {{
                let data = $data {
                    mSpace: space.native(),
                    $($field: $value,)*
                    // SAFETY: The caller registered Jolt's allocator.
                    ..unsafe { $data::defaults() }
                };
                // SAFETY: As above.
                unsafe { data.create() }.upcast()
            }};
        }
        // The bodies' own positions define zero in world space.
        let detect = matches!(space, JointSpace::World);
        let origin = Origin::of(&self);
        check(!detect || origin == Origin::default())?;
        Ok(match self {
            Joint::Fixed => {
                let [point1, point2] = space.points(Position::default())?;
                let [x1, x2] = space.axes([1., 0., 0.])?;
                let [y1, y2] = space.axes([0., 1., 0.])?;
                native!(FixedConstraintSettingsData {
                    mAutoDetectPoint: detect,
                    mPoint1: point1,
                    mPoint2: point2,
                    mAxisX1: x1,
                    mAxisX2: x2,
                    mAxisY1: y1,
                    mAxisY2: y2,
                })
            }
            Joint::Point { anchor } => {
                let [point1, point2] = space.points(anchor)?;
                native!(PointConstraintSettingsData {
                    mPoint1: point1,
                    mPoint2: point2,
                })
            }
            Joint::Distance {
                first,
                second,
                min,
                max,
            } => {
                if !JointLimits::new(min, max).within(0., f32::MAX) {
                    return Err(Error::InvalidValue);
                }
                native!(DistanceConstraintSettingsData {
                    mPoint1: space.point(0, first)?,
                    mPoint2: space.point(1, second)?,
                    mMinDistance: min,
                    mMaxDistance: max,
                })
            }
            Joint::Hinge {
                anchor,
                axis,
                min_angle,
                max_angle,
            } => {
                let limits = origin.hinge(JointLimits::new(min_angle, max_angle))?;
                let axis = unit_axis(axis)?;
                let [point1, point2] = space.points(anchor)?;
                let [axis1, axis2] = space.axes(axis)?;
                let normal = perpendicular(axis);
                let turned = rotate(about(axis, -origin.main()), normal);
                native!(HingeConstraintSettingsData {
                    mPoint1: point1,
                    mPoint2: point2,
                    mHingeAxis1: axis1,
                    mHingeAxis2: axis2,
                    mNormalAxis1: space.axis(0, normal)?,
                    mNormalAxis2: space.axis(1, turned)?,
                    mLimitsMin: limits.min,
                    mLimitsMax: limits.max,
                })
            }
            Joint::Slider { axis, min, max } => {
                let limits = origin.limits(Origin::SLIDER, JointLimits::new(min, max), true)?;
                let axis = unit_axis(axis)?;
                let start = axis.map(|x| Real::from(x * origin.main()));
                let [axis1, axis2] = space.axes(axis)?;
                let [normal1, normal2] = space.axes(perpendicular(axis))?;
                native!(SliderConstraintSettingsData {
                    mAutoDetectPoint: detect,
                    mPoint1: space.point(0, to_position(start))?,
                    mPoint2: space.point(1, Position::default())?,
                    mSliderAxis1: axis1,
                    mSliderAxis2: axis2,
                    mNormalAxis1: normal1,
                    mNormalAxis2: normal2,
                    mLimitsMin: limits.min,
                    mLimitsMax: limits.max,
                })
            }
            Joint::Cone {
                anchor,
                axis,
                half_angle,
            } => {
                if !(0.0..=PI).contains(&half_angle) {
                    return Err(Error::InvalidValue);
                }
                let [point1, point2] = space.points(anchor)?;
                let [axis1, axis2] = space.axes(unit_axis(axis)?)?;
                native!(ConeConstraintSettingsData {
                    mPoint1: point1,
                    mPoint2: point2,
                    mTwistAxis1: axis1,
                    mTwistAxis2: axis2,
                    mHalfConeAngle: half_angle,
                })
            }
            Joint::SwingTwist {
                anchor,
                twist_axis,
                plane_axis,
                normal_half_angle,
                plane_half_angle,
                twist,
                swing,
            } => {
                if ![normal_half_angle, plane_half_angle]
                    .iter()
                    .all(|angle| (0.0..=PI).contains(angle))
                    || !twist.within(-PI, PI)
                {
                    return Err(Error::InvalidValue);
                }
                let (twist_axis, plane_axis) = unit_axes(twist_axis, plane_axis)?;
                let [point1, point2] = space.points(anchor)?;
                let [twist1, twist2] = space.axes(twist_axis)?;
                let [plane1, plane2] = space.axes(plane_axis)?;
                native!(SwingTwistConstraintSettingsData {
                    mPosition1: point1,
                    mPosition2: point2,
                    mTwistAxis1: twist1,
                    mTwistAxis2: twist2,
                    mPlaneAxis1: plane1,
                    mPlaneAxis2: plane2,
                    mSwingType: swing.into(),
                    mNormalHalfConeAngle: normal_half_angle,
                    mPlaneHalfConeAngle: plane_half_angle,
                    mTwistMinAngle: twist.min,
                    mTwistMaxAngle: twist.max,
                })
            }
            Joint::SixDof {
                anchor,
                x_axis,
                y_axis,
                limits,
                swing,
            } => {
                let mut native = [JointLimits::FIXED; 6];
                for (axis, native) in native.iter_mut().enumerate() {
                    *native = origin.limits(axis, limits[axis], false)?;
                }
                let limits = native;
                check(swing != SwingShape::Cone || limits[4..].iter().all(|l| l.min == -l.max))?;
                let (x_axis, y_axis) = unit_axes(x_axis, y_axis)?;
                let axes = [x_axis, y_axis, cross(x_axis, y_axis)];
                let along = |v: [f32; 3]| {
                    std::array::from_fn(|i| (0..3).map(|n| axes[n][i] * v[n]).sum::<f32>())
                };
                let start = along(origin.linear());
                let point = checked_position(anchor)?;
                let moved = std::array::from_fn(|i| point[i] + Real::from(start[i]));
                let undo = conjugate(origin.rotation());
                let [x, y] = [[1., 0., 0.], [0., 1., 0.]].map(|axis| along(rotate(undo, axis)));
                native!(SixDOFConstraintSettingsData {
                    mPosition1: space.point(0, to_position(moved))?,
                    mPosition2: space.point(1, anchor)?,
                    mAxisX1: space.axis(0, x_axis)?,
                    mAxisX2: space.axis(1, x)?,
                    mAxisY1: space.axis(0, y_axis)?,
                    mAxisY2: space.axis(1, y)?,
                    mSwingType: swing.into(),
                    mLimitMin: limits.map(|l| l.min),
                    mLimitMax: limits.map(|l| l.max),
                })
            }
            Joint::Pulley {
                first,
                second,
                first_pulley,
                second_pulley,
                ratio,
                length,
            } => {
                if !(ratio > 0. && ratio.is_finite())
                    || length.is_some_and(|l| !l.within(0., f32::MAX))
                {
                    return Err(Error::InvalidValue);
                }
                // Jolt replaces a negative length with the current one.
                let length = length.unwrap_or(JointLimits::new(0., -1.));
                native!(PulleyConstraintSettingsData {
                    mBodyPoint1: space.point(0, first)?,
                    mBodyPoint2: space.point(1, second)?,
                    mFixedPoint1: checked_position(first_pulley)?,
                    mFixedPoint2: checked_position(second_pulley)?,
                    mRatio: ratio,
                    mMinLength: length.min,
                    mMaxLength: length.max,
                })
            }
            Joint::Gear {
                first_axis,
                second_axis,
                ratio,
            } => {
                check_ratio(ratio)?;
                native!(GearConstraintSettingsData {
                    mHingeAxis1: space.axis(0, unit_axis(first_axis)?)?,
                    mHingeAxis2: space.axis(1, unit_axis(second_axis)?)?,
                    mRatio: ratio,
                })
            }
            Joint::RackAndPinion {
                pinion_axis,
                rack_axis,
                ratio,
            } => {
                check_ratio(ratio)?;
                native!(RackAndPinionConstraintSettingsData {
                    mHingeAxis: space.axis(0, unit_axis(pinion_axis)?)?,
                    mSliderAxis: space.axis(1, unit_axis(rack_axis)?)?,
                    mRatio: ratio,
                })
            }
        })
    }
}

fn check_ratio(ratio: f32) -> Result<(), Error> {
    if ratio.is_finite() && ratio != 0. {
        Ok(())
    } else {
        Err(Error::InvalidValue)
    }
}

fn unit(v: [f64; 3]) -> Result<[f64; 3], Error> {
    let length = v.iter().map(|x| x * x).sum::<f64>().sqrt();
    if !length.is_finite() || length == 0. {
        return Err(Error::InvalidValue);
    }
    Ok(v.map(|x| x / length))
}

pub(crate) fn unit_axis(value: impl Into<[f32; 3]>) -> Result<[f32; 3], Error> {
    // Squaring a finite f32 axis in single precision can overflow or underflow.
    Ok(unit(value.into().map(f64::from))?.map(|x| x as f32))
}

/// Two unit axes at right angles. The second only loses its part along the first.
pub(crate) fn unit_axes(
    first: impl Into<[f32; 3]>,
    second: impl Into<[f32; 3]>,
) -> Result<([f32; 3], [f32; 3]), Error> {
    let a = unit(first.into().map(f64::from))?;
    let b = unit(second.into().map(f64::from))?;
    let along: f64 = (0..3).map(|i| a[i] * b[i]).sum();
    if along.abs() > 0.999 {
        return Err(Error::InvalidValue);
    }
    let b = unit(std::array::from_fn(|i| b[i] - along * a[i]))?;
    Ok((a.map(|x| x as f32), b.map(|x| x as f32)))
}

fn perpendicular(axis: [f32; 3]) -> [f32; 3] {
    // SAFETY: The axis is a unit vector and outlives the call.
    read(|v| unsafe { Vec3_GetNormalizedPerpendicular_into(&raw const axis, v) })
}

/// A stable identity in one world. Removing either body invalidates the joint.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct JointId(Handle);

struct Endpoint {
    body: BodyId,
    slot: usize,
}

/// The constraint by its concrete type, so using it needs no lookup.
#[derive(Clone, Copy)]
pub(crate) enum Native {
    Fixed(*mut FixedConstraint),
    Point(*mut PointConstraint),
    Distance(*mut DistanceConstraint),
    Hinge(*mut HingeConstraint),
    Slider(*mut SliderConstraint),
    Cone(*mut ConeConstraint),
    SwingTwist(*mut SwingTwistConstraint),
    SixDof(*mut SixDOFConstraint),
    Path(*mut PathConstraint),
    Pulley(*mut PulleyConstraint),
    Gear(*mut GearConstraint),
    RackAndPinion(*mut RackAndPinionConstraint),
}

impl Native {
    /// The caller supplies a live constraint of a type that this crate creates.
    unsafe fn new(joint: *mut TwoBodyConstraint) -> Self {
        // SAFETY: Each cast follows the type that Jolt reports.
        unsafe {
            match Constraint_GetSubType(TwoBodyConstraint_as_Constraint(joint)) {
                EConstraintSubType::Fixed => {
                    Self::Fixed(FixedConstraint_from_TwoBodyConstraint(joint))
                }
                EConstraintSubType::Point => {
                    Self::Point(PointConstraint_from_TwoBodyConstraint(joint))
                }
                EConstraintSubType::Distance => {
                    Self::Distance(DistanceConstraint_from_TwoBodyConstraint(joint))
                }
                EConstraintSubType::Hinge => {
                    Self::Hinge(HingeConstraint_from_TwoBodyConstraint(joint))
                }
                EConstraintSubType::Slider => {
                    Self::Slider(SliderConstraint_from_TwoBodyConstraint(joint))
                }
                EConstraintSubType::Cone => {
                    Self::Cone(ConeConstraint_from_TwoBodyConstraint(joint))
                }
                EConstraintSubType::SwingTwist => {
                    Self::SwingTwist(SwingTwistConstraint_from_TwoBodyConstraint(joint))
                }
                EConstraintSubType::SixDOF => {
                    Self::SixDof(SixDOFConstraint_from_TwoBodyConstraint(joint))
                }
                EConstraintSubType::Path => {
                    Self::Path(PathConstraint_from_TwoBodyConstraint(joint))
                }
                EConstraintSubType::Pulley => {
                    Self::Pulley(PulleyConstraint_from_TwoBodyConstraint(joint))
                }
                EConstraintSubType::Gear => {
                    Self::Gear(GearConstraint_from_TwoBodyConstraint(joint))
                }
                EConstraintSubType::RackAndPinion => {
                    Self::RackAndPinion(RackAndPinionConstraint_from_TwoBodyConstraint(joint))
                }
                _ => unreachable!("unknown Jolt constraint type"),
            }
        }
    }
}

impl Native {
    /// The caller supplies a live gear or rack and pinion, with null or live joints of the
    /// matching types.
    unsafe fn set_gears(self, first: *const Constraint, second: *const Constraint) {
        // SAFETY: As above.
        unsafe {
            match self {
                Self::Gear(gear) => GearConstraint_SetConstraints(gear, first, second),
                Self::RackAndPinion(rack) => {
                    RackAndPinionConstraint_SetConstraints(rack, first, second);
                }
                _ => {}
            }
        }
    }
}

struct JointEntry {
    first: Endpoint,
    second: Option<Endpoint>,
    // ConstraintManager owns the native constraint until removal.
    joint: NonNull<TwoBodyConstraint>,
    native: Native,
    origin: Origin,
}

impl JointEntry {
    fn constraint(&self) -> *mut Constraint {
        // SAFETY: Jolt keeps the constraint until `remove_joint` has taken its entry.
        unsafe { TwoBodyConstraint_as_Constraint(self.joint.as_ptr()) }
    }
}

#[derive(Default)]
pub(crate) struct Joints {
    entries: Store<JointEntry>,
    by_body: HashMap<u32, Vec<JointId>>,
    // Each gear with the hinges or slider that it reads.
    links: Vec<(JointId, [JointId; 2])>,
}

impl Joints {
    /// The caller supplies a live constraint between these bodies.
    pub(crate) unsafe fn insert(
        &mut self,
        first: &BodyId,
        second: Option<&BodyId>,
        joint: NonNull<TwoBodyConstraint>,
    ) -> JointId {
        // SAFETY: The caller supplies a live constraint.
        let native = unsafe { Native::new(joint.as_ptr()) };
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
                joint,
                native,
                origin: Origin::default(),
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
        // Gears read the bodies of the joints they are linked to, so those joints must exist.
        self.links.retain(|(gear, joints)| {
            if joints.contains(id) {
                let native = self.entries.get(&gear.0).expect("linked gear").native;
                // SAFETY: A stored entry has a live constraint. Null detaches the other two.
                unsafe { native.set_gears(ptr::null(), ptr::null()) };
                return false;
            }
            gear != id
        });
        Some(entry)
    }

    /// Whether gears act on the body, which fails without inertia.
    pub(crate) fn has_gears(&self, body: &BodyId) -> bool {
        self.by_body.get(&body.bits()).is_some_and(|joints| {
            joints.iter().any(|id| {
                matches!(
                    self.native(id),
                    Some(Native::Gear(_) | Native::RackAndPinion(_))
                )
            })
        })
    }

    pub(crate) fn native(&self, id: &JointId) -> Option<Native> {
        Some(self.entries.get(&id.0)?.native)
    }

    /// As [`Self::native`], with what the joint measures at Jolt's zero.
    pub(crate) fn native_with_origin(&self, id: &JointId) -> Option<(Native, Origin)> {
        let entry = self.entries.get(&id.0)?;
        Some((entry.native, entry.origin))
    }

    pub(crate) unsafe fn shape_delta(
        &self,
        body: &BodyId,
        old: *const Shape,
        new: *const Shape,
    ) -> Option<[f32; 3]> {
        self.by_body.contains_key(&body.bits()).then(|| {
            // SAFETY: The caller supplies live shapes.
            let (old, new) = unsafe { (center_of_mass(old), center_of_mass(new)) };
            std::array::from_fn(|i| new[i] - old[i])
        })
    }

    pub(crate) fn notify_shape_changed(&self, body: &BodyId, delta: [f32; 3]) {
        for id in &self.by_body[&body.bits()] {
            let entry = self.entries.get(&id.0).expect("connected joint");
            // SAFETY: The constraint and its body are live. Jolt copies the delta.
            unsafe {
                Constraint_NotifyShapeChanged(entry.constraint(), body.bits(), &raw const delta);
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
        self.check_joint_bodies(first, second)?;
        self.create_joint(first, second, JointSpace::World, joint)
    }

    /// As [`Self::add_joint`], for bodies that aren't where the joint wants them yet. The anchors
    /// and axes of the joint are in the space of the frames, which it pulls together. Its limits
    /// and motors measure how far the second frame has moved from the first. Without a second body,
    /// the second frame is in world space. So are the fixed points of a pulley, in either case.
    ///
    /// Jolt can't start a hinge or slider outside of its limits, or hold another axis anywhere but
    /// at zero. Such a joint attaches elsewhere, so that the native one has the middle of the range
    /// at zero. The functions of this crate still measure from the frames.
    pub fn add_joint_with_frames(
        &mut self,
        first: &BodyId,
        second: Option<&BodyId>,
        [first_frame, second_frame]: [JointFrame; 2],
        joint: Joint,
    ) -> Result<JointId, Error> {
        self.check_joint_bodies(first, second)?;
        // SAFETY: `check_joint_bodies` checked the bodies, which keep their shapes alive.
        let mut center = |body| unsafe { center_of_mass(Body_GetShape(self.exclusive_body(body))) };
        let space = JointSpace::Bodies([
            first_frame.relative_to(center(first))?,
            second_frame.relative_to(second.map_or([0.; 3], &mut center))?,
        ]);
        self.create_joint(first, second, space, joint)
    }

    /// The caller has checked the bodies.
    fn create_joint(
        &mut self,
        first: &BodyId,
        second: Option<&BodyId>,
        space: JointSpace,
        joint: Joint,
    ) -> Result<JointId, Error> {
        if matches!(joint, Joint::Gear { .. } | Joint::RackAndPinion { .. }) {
            // Jolt reads the inertia of both bodies without checking that they have one.
            let dynamic = |body| self.motion(body) == Motion::Dynamic;
            if !dynamic(first) || !second.is_some_and(dynamic) {
                return Err(Error::InvalidMotion);
            }
        }
        // SAFETY: Creating the world registered Jolt's allocator.
        let settings = unsafe { joint.settings(space)? };
        let id = self.connect(first, second, false, &settings);
        self.joints
            .entries
            .get_mut(&id.0)
            .expect("new joint")
            .origin = Origin::of(&joint);
        Ok(id)
    }

    pub(crate) fn check_joint_bodies(
        &mut self,
        first: &BodyId,
        second: Option<&BodyId>,
    ) -> Result<(), Error> {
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
        Ok(())
    }

    /// Creates a constraint between bodies that `check_joint_bodies` accepted. Without a second
    /// body, the world takes its place, or the place of the first if `world_first` is set.
    pub(crate) fn connect(
        &mut self,
        first: &BodyId,
        second: Option<&BodyId>,
        world_first: bool,
        settings: &Owned<TwoBodyConstraintSettings>,
    ) -> JointId {
        // SAFETY: Both bodies are live and rigid, and the world is borrowed exclusively. Jolt
        // attaches a constraint with an invalid body ID to the world.
        unsafe {
            let bodies = self.bodies_mut();
            let mut ends = [
                first.bits(),
                second.map_or_else(|| BodyID_cInvalidBodyID(), BodyId::bits),
            ];
            if world_first && second.is_none() {
                ends.swap(0, 1);
            }
            // CreateConstraint returns a fresh object with zero references.
            // AddConstraint stores the first reference in Jolt's constraint manager.
            let joint = NonNull::new(BodyInterface_CreateConstraint(
                bodies,
                settings.as_ptr(),
                ends[0],
                ends[1],
            ))
            .expect("Jolt constraint constructor returned null");
            PhysicsSystem_AddConstraint(
                self.as_raw(),
                TwoBodyConstraint_as_Constraint(joint.as_ptr()),
            );
            let id = self.joints.insert(first, second, joint);
            BodyInterface_ActivateConstraint(bodies, joint.as_ptr());
            self.structure_changed();
            id
        }
    }

    /// Stops a [`Joint::Gear`] or [`Joint::RackAndPinion`] from drifting, by comparing the angles
    /// of the joints that hold its bodies. Pass the hinge of the first body, then the hinge or
    /// slider of the second, along the same axes. The gears must be second in those joints, so
    /// attach them to a static body rather than to the world. The limits of both must have included
    /// zero from the start.
    pub fn link_gears(
        &mut self,
        gears: &JointId,
        first: &JointId,
        second: &JointId,
    ) -> Result<(), Error> {
        let entry = |id: &JointId| self.joints.entries.get(&id.0).ok_or(Error::InvalidJoint);
        let (native, a, b) = (entry(gears)?.native, entry(first)?, entry(second)?);
        match (native, a.native, b.native) {
            (Native::Gear(_), Native::Hinge(_), Native::Hinge(_))
            | (Native::RackAndPinion(_), Native::Hinge(_), Native::Slider(_)) => {}
            _ => return Err(Error::InvalidJoint),
        }
        if [a.origin, b.origin] != [Origin::default(); 2] {
            return Err(Error::InvalidJoint);
        }
        let (first_gear, second_gear) = self.joint_bodies(gears).expect("checked joint");
        for (hinge, gear) in [(first, Some(first_gear)), (second, second_gear)] {
            // Jolt measures how the second body moves relative to the first.
            if self.joint_bodies(hinge).expect("checked joint").1 != gear {
                return Err(Error::InvalidJoint);
            }
        }
        let (a, b) = (a.constraint(), b.constraint());
        // SAFETY: All three constraints are live. Removing a linked joint detaches the gears.
        unsafe { native.set_gears(a, b) };
        let links = &mut self.joints.links;
        links.retain(|(gear, _)| gear != gears);
        links.push((gears.clone(), [first.clone(), second.clone()]));
        Ok(())
    }

    /// The native constraint, until the joint is removed. Raw operations must keep it in the world
    /// and preserve its bodies.
    pub fn joint_as_raw(&self, id: &JointId) -> Option<*mut TwoBodyConstraint> {
        Some(self.joints.entries.get(&id.0)?.joint.as_ptr())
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

    /// The joints connected to a body, in no particular order.
    pub fn body_joints(&self, body: &BodyId) -> &[JointId] {
        let joints = self.joints.by_body.get(&self.id(body));
        joints.map_or(&[], Vec::as_slice)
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
                let native = entry.joint.as_ptr();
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
            BodyInterface_ActivateConstraint(self.bodies_mut(), entry.joint.as_ptr());
            PhysicsSystem_RemoveConstraint(self.as_raw(), entry.constraint());
        }
        self.structure_changed();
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
