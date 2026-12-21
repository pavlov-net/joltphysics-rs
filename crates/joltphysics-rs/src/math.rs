use crate::{Position, Real, Rotation, Vector};

#[cfg(jolt_double_precision)]
pub(crate) use crate::sys::{
    DVec3 as NativePosition, DVec3_GetX as position_x, DVec3_GetY as position_y,
    DVec3_GetZ as position_z, DVec3_Set as set_position, DVec3_new_f64_f64_f64 as make_position,
};
#[cfg(not(jolt_double_precision))]
pub(crate) use crate::sys::{
    Vec3 as NativePosition, Vec3_GetX as position_x, Vec3_GetY as position_y,
    Vec3_GetZ as position_z, Vec3_Set as set_position, Vec3_new_f32_f32_f32 as make_position,
};

/// Collects the components a native getter writes through its output pointer.
pub(crate) fn read<T: Copy + Default, const N: usize>(get: impl FnOnce(*mut T)) -> [T; N] {
    let mut value = [T::default(); N];
    get(value.as_mut_ptr());
    value
}

pub(crate) fn nonnegative(value: f32) -> bool {
    value.is_finite() && value >= 0.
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
