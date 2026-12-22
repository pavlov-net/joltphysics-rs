//! Joints that follow a curve.

use crate::{
    BodyId, Error, JointId, Rotation, Vector, World,
    joint::unit_axes,
    math::{to_rotation, to_vector},
    sys::*,
    world::{checked_rotation, checked_vector},
};
use std::{fmt, sync::Arc};

/// One point of a [`JointPath`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PathPoint {
    /// Position in the space of the path.
    pub position: Vector,
    /// Direction of the path. Its length sets how far the curve follows it.
    pub tangent: Vector,
    /// Direction that a follower keeps pointing up, across the path.
    pub normal: Vector,
}

/// A smooth curve through a list of points, shared by any number of joints.
#[derive(Clone)]
pub struct JointPath(Arc<Path>);

struct Path {
    native: Owned<PathConstraintPathHermite>,
    max_fraction: f32,
    looping: bool,
}

// SAFETY: The path is immutable after construction and uses atomic reference counts.
unsafe impl Send for Path {}
// SAFETY: As above.
unsafe impl Sync for Path {}

impl fmt::Debug for JointPath {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("JointPath")
            .field("max_fraction", &self.0.max_fraction)
            .field("looping", &self.0.looping)
            .finish()
    }
}

impl JointPath {
    /// Creates a path from two or more points. A looping path connects the last to the first, so
    /// don't repeat that point.
    pub fn new(points: &[PathPoint], looping: bool) -> Result<Self, Error> {
        let ends_meet = match points {
            [first, .., last] => first.position == last.position,
            _ => return Err(Error::InvalidValue),
        };
        if looping && ends_meet {
            return Err(Error::InvalidValue);
        }
        crate::initialize();
        // SAFETY: Jolt copies the values. Nothing else refers to the path yet.
        unsafe {
            let native = PathConstraintPathHermite_new();
            for point in points {
                let position = checked_vector(point.position)?;
                let tangent = checked_vector(point.tangent)?;
                let (_, normal) = unit_axes(tangent, point.normal)?;
                PathConstraintPathHermite_AddPoint(
                    native.as_ptr(),
                    &raw const position,
                    &raw const tangent,
                    &raw const normal,
                );
            }
            let base = PathConstraintPathHermite_as_PathConstraintPath(native.as_ptr());
            PathConstraintPath_SetIsLooping(base, looping);
            Ok(Self(Arc::new(Path {
                max_fraction: PathConstraintPath_GetPathMaxFraction(base),
                native,
                looping,
            })))
        }
    }

    /// The fraction at the end of the path. Each point is at a whole number, starting from zero.
    pub fn max_fraction(&self) -> f32 {
        self.0.max_fraction
    }

    fn as_raw(&self) -> *const PathConstraintPath {
        // SAFETY: The handle keeps the path alive.
        unsafe { PathConstraintPathHermite_as_const_PathConstraintPath(self.0.native.as_ptr()) }
    }
}

/// How a body turns as it follows a path.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum PathRotation {
    /// Freely.
    #[default]
    Free,
    /// Only around the tangent.
    AroundTangent,
    /// Only around the normal.
    AroundNormal,
    /// Only around the axis across the tangent and the normal.
    AroundBinormal,
    /// With the path.
    FollowPath,
    /// Not at all, relative to the base.
    Fixed,
}

impl From<PathRotation> for EPathRotationConstraintType {
    fn from(rotation: PathRotation) -> Self {
        match rotation {
            PathRotation::Free => Self::Free,
            PathRotation::AroundTangent => Self::ConstrainAroundTangent,
            PathRotation::AroundNormal => Self::ConstrainAroundNormal,
            PathRotation::AroundBinormal => Self::ConstrainAroundBinormal,
            PathRotation::FollowPath => Self::ConstrainToPath,
            PathRotation::Fixed => Self::FullyConstrained,
        }
    }
}

/// Where a path starts and how a body follows it.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PathSettings {
    /// Origin of the path, relative to the base.
    pub position: Vector,
    /// Orientation of the path, relative to the base.
    pub rotation: Rotation,
    /// Where on the path the follower is now, up to [`JointPath::max_fraction`].
    pub fraction: f32,
    /// How the follower turns.
    pub follower_rotation: PathRotation,
}

impl Default for PathSettings {
    fn default() -> Self {
        Self {
            position: Vector::default(),
            rotation: to_rotation([0., 0., 0., 1.]),
            fraction: 0.,
            follower_rotation: PathRotation::Free,
        }
    }
}

impl PathSettings {
    /// Places the path at an offset from the base.
    pub fn at(position: impl Into<[f32; 3]>) -> Self {
        Self {
            position: to_vector(position.into()),
            ..Self::default()
        }
    }
}

impl World {
    /// Makes the center of mass of a rigid body follow a path. The path moves with the base, or
    /// stays fixed in the world if the base is None.
    ///
    /// A motor on [`crate::JointAxis::Main`] drives the body along the path.
    pub fn add_path_joint(
        &mut self,
        base: Option<&BodyId>,
        follower: &BodyId,
        path: &JointPath,
        settings: PathSettings,
    ) -> Result<JointId, Error> {
        self.check_joint_bodies(follower, base)?;
        if !(0.0..=path.0.max_fraction).contains(&settings.fraction) {
            return Err(Error::InvalidValue);
        }
        let position = checked_vector(settings.position)?;
        let rotation = checked_rotation(settings.rotation)?;
        // SAFETY: Creating the world registered Jolt's allocator. Jolt copies the data and retains
        // the path.
        let native = unsafe {
            let data = PathConstraintSettingsData {
                mPathPosition: position,
                mPathRotation: rotation,
                mPathFraction: settings.fraction,
                mRotationConstraintType: settings.follower_rotation.into(),
                ..PathConstraintSettingsData::defaults()
            };
            let native = data.create();
            RefConst_PathConstraintPath_set(
                PathConstraintSettings_mPath(native.as_ptr()),
                path.as_raw(),
            );
            native.upcast()
        };
        Ok(match base {
            Some(base) => self.connect(base, Some(follower), false, &native),
            None => self.connect(follower, None, true, &native),
        })
    }
}
