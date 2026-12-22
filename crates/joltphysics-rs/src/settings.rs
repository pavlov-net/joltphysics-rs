//! Settings that mirror a plain Jolt struct. Defaults and layout come from the generated binding.

use crate::{
    Spring, Vector,
    math::{to_array, to_vector},
    sys::{ESpringMode, ETransmissionMode, SpringSettingsData},
};

/// Converts between a public field and the native field it stands for.
pub(crate) trait Field<T> {
    fn from_native(value: T) -> Self;
    /// None if a number isn't finite.
    fn to_native(&self) -> Option<T>;
}

impl Field<f32> for f32 {
    fn from_native(value: f32) -> Self {
        value
    }

    fn to_native(&self) -> Option<f32> {
        self.is_finite().then_some(*self)
    }
}

impl Field<[f32; 4]> for [f32; 4] {
    fn from_native(value: [f32; 4]) -> Self {
        value
    }

    fn to_native(&self) -> Option<[f32; 4]> {
        self.iter().all(|x| x.is_finite()).then_some(*self)
    }
}

impl Field<bool> for bool {
    fn from_native(value: bool) -> Self {
        value
    }

    fn to_native(&self) -> Option<bool> {
        Some(*self)
    }
}

impl Field<u32> for u32 {
    fn from_native(value: u32) -> Self {
        value
    }

    fn to_native(&self) -> Option<u32> {
        Some(*self)
    }
}

impl Field<i32> for u32 {
    fn from_native(value: i32) -> Self {
        value as Self
    }

    fn to_native(&self) -> Option<i32> {
        i32::try_from(*self).ok()
    }
}

/// Jolt uses -1 for a missing index.
impl Field<i32> for Option<u32> {
    fn from_native(value: i32) -> Self {
        u32::try_from(value).ok()
    }

    fn to_native(&self) -> Option<i32> {
        self.map_or(Some(-1), |index| i32::try_from(index).ok())
    }
}

impl Field<[f32; 3]> for Vector {
    fn from_native(value: [f32; 3]) -> Self {
        to_vector(value)
    }

    fn to_native(&self) -> Option<[f32; 3]> {
        let value = to_array(*self);
        value.iter().all(|x| x.is_finite()).then_some(value)
    }
}

impl Field<SpringSettingsData> for Spring {
    fn from_native(value: SpringSettingsData) -> Self {
        let SpringSettingsData {
            mMode,
            mFrequency: value,
            mDamping: damping,
        } = value;
        match mMode {
            ESpringMode::StiffnessAndDamping => Self::Stiffness {
                stiffness: value,
                damping,
            },
            ESpringMode::MassNormalizedStiffnessAndDamping => Self::Acceleration {
                stiffness: value,
                damping,
            },
            _ => Self::Frequency {
                hertz: value,
                damping,
            },
        }
    }

    fn to_native(&self) -> Option<SpringSettingsData> {
        self.data().ok()
    }
}

/// Whether gears shift by themselves.
impl Field<ETransmissionMode> for bool {
    fn from_native(value: ETransmissionMode) -> Self {
        value == ETransmissionMode::Auto
    }

    fn to_native(&self) -> Option<ETransmissionMode> {
        Some(if *self {
            ETransmissionMode::Auto
        } else {
            ETransmissionMode::Manual
        })
    }
}

/// Declares a settings struct whose fields each name the native field they stand for. Fields after
/// the semicolon have no native counterpart of a plain type, so they give their own default.
macro_rules! settings {
    (
        $(#[$meta:meta])*
        $name:ident: $data:ident {
            $($(#[$doc:meta])* $field:ident = $native:ident: $ty:ty,)*
            $(; $($(#[$other_doc:meta])* $other:ident: $other_ty:ty = $default:expr,)*)?
        }
    ) => {
        $(#[$meta])*
        #[derive(Debug, Clone, PartialEq)]
        pub struct $name {
            $($(#[$doc])* pub $field: $ty,)*
            $($($(#[$other_doc])* pub $other: $other_ty,)*)?
        }

        impl Default for $name {
            fn default() -> Self {
                crate::initialize();
                // SAFETY: `initialize` registered Jolt's allocator.
                Self::from_data(unsafe { $data::defaults() })
            }
        }

        impl $name {
            fn from_data(data: $data) -> Self {
                Self {
                    $($field: $crate::settings::Field::from_native(data.$native),)*
                    $($($other: $default,)*)?
                }
            }

            /// Fails if a number isn't finite. The caller checks the ranges.
            fn data(&self) -> Result<$data, $crate::Error> {
                crate::initialize();
                // SAFETY: `initialize` registered Jolt's allocator.
                let mut data = unsafe { $data::defaults() };
                $(
                    data.$native = $crate::settings::Field::to_native(&self.$field)
                        .ok_or($crate::Error::InvalidValue)?;
                )*
                Ok(data)
            }
        }
    };
}
pub(crate) use settings;
