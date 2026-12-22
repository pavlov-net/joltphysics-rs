use crate::{Position, Real, Rotation, Vector};

#[cfg(jolt_double_precision)]
pub(crate) use crate::sys::DVec3 as NativePosition;
#[cfg(not(jolt_double_precision))]
pub(crate) use crate::sys::Vec3 as NativePosition;

/// Collects the value a native getter writes through its output pointer.
pub(crate) fn read<T: Copy + Default, const N: usize>(get: impl FnOnce(*mut [T; N])) -> [T; N] {
    let mut value = [T::default(); N];
    get(&raw mut value);
    value
}

pub(crate) fn nonnegative(value: f32) -> bool {
    value.is_finite() && value >= 0.
}

/// A mass or duration with a finite, positive inverse.
pub(crate) fn invertible(value: f32) -> bool {
    value > 0. && value.is_finite() && value.recip().is_finite()
}

/// Narrows a difference between positions.
pub(crate) fn to_local(value: Real) -> f32 {
    #[cfg(jolt_double_precision)]
    return value as f32;
    #[cfg(not(jolt_double_precision))]
    value
}

pub(crate) fn to_position(value: [Real; 3]) -> Position {
    #[cfg(feature = "glam")]
    return Position::from_array(value);
    #[cfg(not(feature = "glam"))]
    value
}

pub(crate) fn to_vector(value: [f32; 3]) -> Vector {
    #[cfg(feature = "glam")]
    return Vector::from_array(value);
    #[cfg(not(feature = "glam"))]
    value
}

pub(crate) fn to_array(value: Vector) -> [f32; 3] {
    #[cfg(feature = "glam")]
    return value.to_array();
    #[cfg(not(feature = "glam"))]
    value
}

pub(crate) fn to_rotation(value: [f32; 4]) -> Rotation {
    #[cfg(feature = "glam")]
    return Rotation::from_array(value);
    #[cfg(not(feature = "glam"))]
    value
}
