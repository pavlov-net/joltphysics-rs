use crate::{Position, Real, Rotation, Vector, sys};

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

pub(crate) fn delta(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    std::array::from_fn(|n| a[n] - b[n])
}

pub(crate) fn cross([x, y, z]: [f32; 3], [u, v, w]: [f32; 3]) -> [f32; 3] {
    [y * w - z * v, z * u - x * w, x * v - y * u]
}

pub(crate) fn dot(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

/// Rotates a vector by a unit quaternion.
pub(crate) fn rotate(rotation: [f32; 4], vector: [f32; 3]) -> [f32; 3] {
    // SAFETY: Both arguments outlive the call.
    read(|v| unsafe { sys::Quat_mul_Vec3_const_into(&raw const rotation, &raw const vector, v) })
}

/// The rotation around a unit axis.
pub(crate) fn about(axis: [f32; 3], angle: f32) -> [f32; 4] {
    // SAFETY: The axis outlives the call.
    read(|q| unsafe { sys::Quat_sRotation_into(&raw const axis, angle, q) })
}

/// The rotation by `b`, then by `a`.
pub(crate) fn product(a: [f32; 4], b: [f32; 4]) -> [f32; 4] {
    // SAFETY: Both arguments outlive the call.
    read(|q| unsafe { sys::Quat_mul_Quat_const_into(&raw const a, &raw const b, q) })
}

pub(crate) fn conjugate([x, y, z, w]: [f32; 4]) -> [f32; 4] {
    [-x, -y, -z, w]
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
