//! A physics world and the generated Jolt API it uses.
//!
//! Positions and lengths use meters, time uses seconds, and Y points up.

mod body;
mod character;
mod contact;
#[cfg(feature = "debug-renderer")]
mod debug;
mod hair;
mod handles;
mod joint;
mod math;
mod query;
mod shape;
mod soft_body;
mod world;

pub use body::{Activation, MotionQuality};
pub use character::{CharacterId, CharacterSettings, GroundState};
pub use contact::{
    Contact, ContactCandidate, ContactListener, ContactSettings, ContactValidation, RemovedContact,
};
#[cfg(feature = "debug-renderer")]
pub use debug::{
    DebugConstraintColor, DebugDrawSettings, DebugFrame, DebugLine, DebugShapeColor, DebugText,
    DebugTriangle,
};
pub use hair::{CpuHair, HairError};
pub use joint::{Joint, JointId};
pub use joltphysics_sys as sys;
pub use query::{PointHit, Query, RayHit, ShapeHit};
pub use shape::{
    CompoundPart, DEFAULT_CONVEX_RADIUS, HEIGHT_FIELD_HOLE, HeightFieldOptions, Shape, ShapeError,
};
pub use soft_body::{
    Bend, SoftBodyConstraints, SoftBodyMesh, SoftBodySettings, SoftBodyVertex, Tetrahedron,
};
pub use sys::SoftBodyVertexView;
pub use world::{BodyId, BodySettings, Error, Motion, World, WorldSettings};

/// The native object layer. The `object-layer-u32` feature widens it for the entire
/// dependency graph.
#[cfg(jolt_object_layer_u32)]
pub type ObjectLayer = u32;
/// The native object layer. The `object-layer-u32` feature widens it for the entire
/// dependency graph.
#[cfg(not(jolt_object_layer_u32))]
pub type ObjectLayer = u16;

/// The scalar used for world-space translations.
#[cfg(jolt_double_precision)]
pub type Real = f64;
/// The scalar used for world-space translations.
#[cfg(not(jolt_double_precision))]
pub type Real = f32;

#[cfg(feature = "glam")]
pub use glam;
#[cfg(all(feature = "glam", jolt_double_precision))]
pub use glam::DVec3 as Position;
#[cfg(all(feature = "glam", not(jolt_double_precision)))]
pub use glam::Vec3 as Position;
#[cfg(feature = "glam")]
pub use glam::{Quat as Rotation, Vec3 as Vector};
/// A world-space position. The `glam` feature replaces this with its vector type.
#[cfg(not(feature = "glam"))]
pub type Position = [Real; 3];
/// A quaternion in XYZW order. The `glam` feature replaces this with its own type.
#[cfg(not(feature = "glam"))]
pub type Rotation = [f32; 4];
/// A direction or local coordinate. The `glam` feature replaces this with its vector type.
#[cfg(not(feature = "glam"))]
pub type Vector = [f32; 3];

/// Register the allocator, physics types and hair types once per process.
/// Safe constructors do this automatically. Call this before using raw bindings directly.
pub fn initialize() {
    static INIT: std::sync::Once = std::sync::Once::new();
    // Objects can outlive their world. Keep the native registry alive for the process.
    // SAFETY: `Once` runs this a single time, before the safe API uses Jolt.
    INIT.call_once(|| unsafe {
        sys::install_trace_handler();
        sys::RegisterDefaultAllocator();
        assert!(
            sys::VerifyJoltVersionID(),
            "mismatched Jolt build configuration"
        );
        sys::Factory_set_sInstance(sys::Factory_new().into_raw());
        sys::RegisterTypes();
        sys::RegisterHair();
        #[cfg(feature = "debug-renderer")]
        sys::DebugCapture_initialize();
    });
}
