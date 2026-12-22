use crate::{
    Error,
    sys::{self, *},
    world,
};
use std::{
    ffi::{CStr, c_char, c_void},
    fmt, ptr,
    sync::{Arc, OnceLock},
};

/// Jolt's default rounding radius in meters.
pub const DEFAULT_CONVEX_RADIUS: f32 = 0.05;

/// How many different materials a mesh can hold.
pub const MAX_MESH_MATERIALS: usize = 1 << 5;

/// A missing vertex. All height field triangles touching it are omitted.
pub const HEIGHT_FIELD_HOLE: f32 = f32::MAX;

/// Why a shape could not be created.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum ShapeError {
    /// The arguments are outside the supported range.
    InvalidInput(&'static str),
    /// Jolt rejected the shape, with its reason.
    Native(String),
}

impl fmt::Display for ShapeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidInput(message) => f.write_str(message),
            Self::Native(message) => f.write_str(message),
        }
    }
}

impl std::error::Error for ShapeError {}

use ShapeError::InvalidInput;

/// An immutable collision shape shared with other handles, compounds and bodies.
#[derive(Clone)]
pub struct Shape(Arc<ShapeHandle>);

// Rust clones share one native reference. Incrementing Jolt's 32-bit count
// directly allows leaked clones to wrap the reference count.
struct ShapeHandle {
    native: Owned<sys::Shape>,
    // Computing a compound's mass visits every part. Shapes are immutable, so do it once.
    mass: OnceLock<f32>,
}

// SAFETY: RefTarget uses atomic reference counts. Every shape constructed here is immutable after
// publication, including the children of a compound.
unsafe impl Send for ShapeHandle {}
// SAFETY: As above.
unsafe impl Sync for ShapeHandle {}

impl fmt::Debug for Shape {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_tuple("Shape").field(&self.as_raw()).finish()
    }
}

/// A child placed relative to the compound origin, before recentering.
#[derive(Debug, Clone, Copy)]
pub struct CompoundPart<'a> {
    /// The child shape.
    pub shape: &'a Shape,
    /// Position of the child's origin.
    pub position: crate::Vector,
    /// Unit quaternion, in XYZW order with array math.
    pub rotation: crate::Rotation,
}

impl<'a> CompoundPart<'a> {
    /// Places a shape in a compound. The rotation is in XYZW order.
    pub fn new(
        shape: &'a Shape,
        position: impl Into<[f32; 3]>,
        rotation: impl Into<[f32; 4]>,
    ) -> Self {
        Self {
            shape,
            position: crate::math::to_vector(position.into()),
            rotation: crate::math::to_rotation(rotation.into()),
        }
    }
}

/// A name whose address tells our materials from any others.
static MATERIAL_NAME: &CStr = c"material";

unsafe extern "C" fn material_name(_: *mut c_void) -> *const c_char {
    MATERIAL_NAME.as_ptr()
}

/// The native material for a number, which it keeps in place of a pointer to user data.
fn new_material(material: u32) -> Owned<PhysicsMaterial> {
    crate::initialize();
    // SAFETY: The callback doesn't use the user data, and Jolt copies the table.
    unsafe {
        PhysicsMaterial_from_callbacks(
            ptr::without_provenance_mut(material as usize),
            &PhysicsMaterialCallbacks {
                GetDebugName: Some(material_name),
                ..Default::default()
            },
        )
    }
}

/// The material of a sub-shape.
///
/// # Safety
/// Pass a live shape and the ID of one of its sub-shapes.
pub(crate) unsafe fn material(shape: *const sys::Shape, sub_shape: u32) -> Option<u32> {
    // SAFETY: The caller supplies a valid shape and ID. Only `new_material` creates materials with
    // this name.
    unsafe {
        let material = Shape_GetMaterial(shape, sub_shape);
        ptr::eq(
            PhysicsMaterial_GetDebugName(material),
            MATERIAL_NAME.as_ptr(),
        )
        .then(|| PhysicsMaterial_callback_data(material).addr() as u32)
    }
}

/// A shape and the ones inside it, up to the first that isn't scaled, moved or offset.
///
/// # Safety
/// Pass a shape that outlives the iterator.
pub(crate) unsafe fn unwrap(shape: *const sys::Shape) -> impl Iterator<Item = *const sys::Shape> {
    // SAFETY: Each shape owns its inner shape, and its type allows the downcast.
    std::iter::successors(Some(shape), |&shape| unsafe {
        (Shape_GetType(shape) == EShapeType::Decorated).then(|| {
            DecoratedShape_GetInnerShape(DecoratedShape_from_Shape(shape.cast_mut()).cast_const())
        })
    })
}

/// The outermost compound of a shape.
///
/// # Safety
/// Pass a live shape.
pub(crate) unsafe fn compound(shape: *const sys::Shape) -> Option<*const CompoundShape> {
    // SAFETY: The caller supplies a live shape. Its type allows the downcast.
    unsafe {
        let inner = unwrap(shape).last()?;
        (Shape_GetType(inner) == EShapeType::Compound)
            .then(|| CompoundShape_from_Shape(inner.cast_mut()).cast_const())
    }
}

/// The part of the outermost compound that holds a sub-shape.
///
/// # Safety
/// Pass a live shape.
pub(crate) unsafe fn part(shape: *const sys::Shape, sub_shape: u32) -> Option<u32> {
    // SAFETY: The caller supplies a live shape.
    unsafe { part_of(compound(shape)?, sub_shape) }
}

/// The part of a compound that holds a sub-shape.
///
/// # Safety
/// Pass a live compound.
pub(crate) unsafe fn part_of(compound: *const CompoundShape, sub_shape: u32) -> Option<u32> {
    // SAFETY: The caller supplies a live compound. Jolt checks the ID before it looks up the part.
    unsafe {
        CompoundShape_IsSubShapeIDValid(compound, sub_shape).then(|| {
            let mut rest = 0;
            CompoundShape_GetSubShapeIndexFromID(compound, sub_shape, &raw mut rest)
        })
    }
}

/// The offset from the origin of a shape to its center of mass.
///
/// # Safety
/// Pass a live shape.
pub(crate) unsafe fn center_of_mass(shape: *const sys::Shape) -> [f32; 3] {
    // SAFETY: The caller supplies a live shape.
    crate::math::read(|v| unsafe { Shape_GetCenterOfMass_into(shape, v) })
}

/// Controls Jolt's per-block compression of height samples.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HeightFieldOptions {
    /// Samples per edge of a block, from 2 through 8.
    pub block_size: u32,
    /// Storage per sample, from 1 through 16 bits, including the hole code.
    pub bits_per_sample: u32,
}

impl Default for HeightFieldOptions {
    fn default() -> Self {
        Self {
            block_size: 2,
            bits_per_sample: 8,
        }
    }
}

fn finite<const N: usize>(values: [f32; N]) -> Result<[f32; N], ShapeError> {
    if values.into_iter().all(f32::is_finite) {
        Ok(values)
    } else {
        Err(InvalidInput(
            "shape coordinates and dimensions must be finite",
        ))
    }
}

impl Shape {
    unsafe fn retain(shape: *mut sys::Shape) -> Self {
        // SAFETY: The caller supplies a live shape. The handle takes over the reference added here.
        unsafe {
            Shape_AddRef(shape);
            Self(Arc::new(ShapeHandle {
                native: Owned::from_raw(shape),
                mass: OnceLock::new(),
            }))
        }
    }

    // Constructors copy their arguments, so temporaries only need to outlive `new`.
    unsafe fn build<S: Delete>(
        new: impl FnOnce() -> Owned<S>,
        create: unsafe extern "C" fn(*const S) -> Owned<Result_Ref_Shape>,
    ) -> Result<Self, ShapeError> {
        crate::initialize();
        // SAFETY: The settings outlive the call to `create`.
        unsafe { Self::created(create(new().as_ptr())) }
    }

    unsafe fn created(result: Owned<Result_Ref_Shape>) -> Result<Self, ShapeError> {
        // SAFETY: The result is live, and holds a shape unless it has an error.
        unsafe {
            if Result_Ref_Shape_HasError(result.as_ptr()) {
                let message = CStr::from_ptr(Result_Ref_Shape_GetError(result.as_ptr()));
                return Err(ShapeError::Native(message.to_string_lossy().into_owned()));
            }
            assert!(Result_Ref_Shape_IsValid(result.as_ptr()));
            // The result and the settings own references that expire on return.
            Ok(Self::retain(Result_Ref_Shape_Get(result.as_ptr())))
        }
    }

    /// Borrows the shape. It may be queried concurrently and must stay immutable.
    pub fn as_raw(&self) -> *const sys::Shape {
        self.0.native.as_ptr()
    }

    /// Whether a body needs an explicit mass and inertia to move with this shape, as with meshes,
    /// planes and height fields.
    pub fn must_be_static(&self) -> bool {
        // SAFETY: The handle keeps the shape alive.
        unsafe { Shape_MustBeStatic(self.as_raw()) }
    }

    /// Gives a convex shape or a plane a material, which contacts report. So does one that another
    /// shape scales or moves, as [`Self::rotated_translated`] does. The number is your own, such as
    /// an index into a table of friction values. Fails if other handles or shapes share this one.
    pub fn with_material(mut self, material: u32) -> Result<Self, ShapeError> {
        // SAFETY: Nothing else refers to the shapes, so they aren't published yet. They retain the
        // material and each other, and their types allow the downcasts.
        unsafe {
            let shared = |shape: *const _| Shape_GetRefCount(shape) != 1;
            if Arc::get_mut(&mut self.0).is_none() || unwrap(self.as_raw()).any(shared) {
                return Err(InvalidInput("a shared shape can't change its material"));
            }
            let shape = unwrap(self.as_raw()).last().expect("starts with itself");
            let shape = shape.cast_mut();
            let material = new_material(material);
            match Shape_GetType(shape) {
                EShapeType::Convex => {
                    ConvexShape_SetMaterial(ConvexShape_from_Shape(shape), material.as_ptr());
                }
                EShapeType::Plane => {
                    PlaneShape_SetMaterial(PlaneShape_from_Shape(shape), material.as_ptr());
                }
                _ => {
                    return Err(InvalidInput(
                        "only convex shapes and planes have a single material",
                    ));
                }
            }
        }
        Ok(self)
    }

    /// Kilograms, from the density of the shape. Zero if it has no volume.
    pub(crate) fn mass(&self) -> f32 {
        // SAFETY: The handle keeps the shape alive.
        *self.0.mass.get_or_init(|| unsafe {
            let mut mass = MassPropertiesData::defaults();
            Shape_GetMassProperties_into(self.as_raw(), &raw mut mass);
            mass.mMass
        })
    }

    /// Kinematic and dynamic bodies need a positive mass with a finite inverse.
    pub(crate) fn check_mass(&self) -> Result<(), Error> {
        if crate::math::invertible(self.mass()) {
            Ok(())
        } else {
            Err(Error::InvalidShape)
        }
    }

    /// The local offset from the shape origin to its center of mass.
    pub fn center_of_mass(&self) -> crate::Vector {
        // SAFETY: The handle keeps the shape alive.
        crate::math::to_vector(unsafe { center_of_mass(self.as_raw()) })
    }

    /// Applies the supplied scale exactly, including reflections where supported.
    /// Jolt checks the scale against the child shape and existing transforms.
    pub fn scaled(&self, scale: impl Into<[f32; 3]>) -> Result<Self, ShapeError> {
        let scale = finite(scale.into())?;
        // SAFETY: The shape and scale are live. The settings copy the scale and retain the shape.
        unsafe {
            // ScaledShapeSettings checks for zero axes but does not check the child.
            if !Shape_IsValidScale(self.as_raw(), &raw const scale) {
                return Err(InvalidInput("scale is incompatible with this shape"));
            }
            Self::build(
                || ScaledShapeSettings_new_Shape_Vec3(self.as_raw(), &raw const scale),
                ScaledShapeSettings_Create,
            )
        }
    }

    /// Lets Jolt approximate nonuniform scaling, including scales that shear a compound.
    /// Jolt may adjust individual scales and rebuild the shape from its component parts.
    pub fn scaled_approximate(&self, scale: impl Into<[f32; 3]>) -> Result<Self, ShapeError> {
        let scale = finite(scale.into())?;
        // SAFETY: The shape and scale are live during these calls.
        unsafe {
            if ScaleHelpers_IsZeroScale(&raw const scale) {
                return Err(InvalidInput("scale has a zero axis"));
            }
            // Jolt returns the original pointer for near-identity scales.
            let scaled = Self::created(Shape_ScaleShape(self.as_raw(), &raw const scale))?;
            if scaled.as_raw() == self.as_raw() {
                Ok(self.clone())
            } else {
                Ok(scaled)
            }
        }
    }

    /// Rotates the shape about its origin, then translates it in local space.
    /// Array quaternions are in XYZW order.
    pub fn rotated_translated(
        &self,
        translation: impl Into<[f32; 3]>,
        rotation: impl Into<[f32; 4]>,
    ) -> Result<Self, ShapeError> {
        let position = finite(translation.into())?;
        let rotation = world::checked_rotation(rotation)
            .map_err(|_| InvalidInput("invalid shape orientation"))?;
        // SAFETY: The settings copy the transform and retain the shape.
        unsafe {
            Self::build(
                || {
                    RotatedTranslatedShapeSettings_new_Vec3_Quat_Shape(
                        &raw const position,
                        &raw const rotation,
                        self.as_raw(),
                    )
                },
                RotatedTranslatedShapeSettings_Create,
            )
        }
    }

    /// Shifts the center of mass by a local offset, leaving the collision geometry in place.
    pub fn offset_center_of_mass(&self, offset: impl Into<[f32; 3]>) -> Result<Self, ShapeError> {
        let offset = finite(offset.into())?;
        // SAFETY: The settings copy the offset and retain the shape.
        unsafe {
            Self::build(
                || OffsetCenterOfMassShapeSettings_new_Vec3_Shape(&raw const offset, self.as_raw()),
                OffsetCenterOfMassShapeSettings_Create,
            )
        }
    }

    /// Y-axis capsule with sphere centers at positive and negative half height.
    /// Jolt reduces embedded caps to the larger sphere, preserving its center.
    pub fn tapered_capsule(
        half_height: f32,
        top_radius: f32,
        bottom_radius: f32,
    ) -> Result<Self, ShapeError> {
        finite([half_height, top_radius, bottom_radius])?;
        // SAFETY: Jolt copies the values and checks the dimensions. A null material selects the
        // default.
        unsafe {
            Self::build(
                || {
                    TaperedCapsuleShapeSettings_new_f32_f32_f32_PhysicsMaterial(
                        half_height,
                        top_radius,
                        bottom_radius,
                        ptr::null(),
                    )
                },
                TaperedCapsuleShapeSettings_Create,
            )
        }
    }

    /// A Y-axis frustum with Jolt's default edge rounding. Either radius can be zero for a cone.
    pub fn tapered_cylinder(
        half_height: f32,
        top_radius: f32,
        bottom_radius: f32,
    ) -> Result<Self, ShapeError> {
        Self::tapered_cylinder_with_convex_radius(
            half_height,
            top_radius,
            bottom_radius,
            DEFAULT_CONVEX_RADIUS,
        )
    }

    /// As `tapered_cylinder`, with an explicit edge rounding radius.
    pub fn tapered_cylinder_with_convex_radius(
        half_height: f32,
        top_radius: f32,
        bottom_radius: f32,
        convex_radius: f32,
    ) -> Result<Self, ShapeError> {
        finite([half_height, top_radius, bottom_radius, convex_radius])?;
        // SAFETY: Jolt copies the values and checks the dimensions. A null material selects the
        // default.
        unsafe {
            Self::build(
                || {
                    TaperedCylinderShapeSettings_new_f32_f32_f32_f32_PhysicsMaterial(
                        half_height,
                        top_radius,
                        bottom_radius,
                        convex_radius,
                        ptr::null(),
                    )
                },
                TaperedCylinderShapeSettings_Create,
            )
        }
    }

    /// Counterclockwise winding defines the front face. A triangle has no automatic mass,
    /// so use it as a query shape or a static body.
    pub fn triangle(
        a: impl Into<[f32; 3]>,
        b: impl Into<[f32; 3]>,
        c: impl Into<[f32; 3]>,
    ) -> Result<Self, ShapeError> {
        Self::triangle_with_convex_radius(a, b, c, 0.0)
    }

    /// The rounding radius affects shape collisions. Ray casts see a thin triangle.
    pub fn triangle_with_convex_radius(
        a: impl Into<[f32; 3]>,
        b: impl Into<[f32; 3]>,
        c: impl Into<[f32; 3]>,
        convex_radius: f32,
    ) -> Result<Self, ShapeError> {
        let a = finite(a.into())?;
        let b = finite(b.into())?;
        let c = finite(c.into())?;
        finite([convex_radius])?;
        // SAFETY: Jolt copies the values and checks the dimensions. A null material selects the
        // default.
        unsafe {
            Self::build(
                || {
                    TriangleShapeSettings_new_Vec3_Vec3_Vec3_f32_PhysicsMaterial(
                        &raw const a,
                        &raw const b,
                        &raw const c,
                        convex_radius,
                        ptr::null(),
                    )
                },
                TriangleShapeSettings_Create,
            )
        }
    }

    /// A static plane with equation `normal.dot(point) + constant = 0`. Supply a unit normal.
    /// Half extent controls the bounds used by the broad phase and debug renderer.
    pub fn plane(
        normal: impl Into<[f32; 3]>,
        constant: f32,
        half_extent: f32,
    ) -> Result<Self, ShapeError> {
        let normal = finite(normal.into())?;
        finite([constant, half_extent])?;
        if half_extent <= 0.0 {
            return Err(InvalidInput("plane half extent must be positive"));
        }
        // SAFETY: Jolt copies the values and checks the dimensions. A null material selects the
        // default.
        unsafe {
            Self::build(
                || {
                    let plane = Plane_new_Vec3_f32(&raw const normal, constant);
                    PlaneShapeSettings_new_Plane_PhysicsMaterial_f32(
                        plane.as_ptr(),
                        ptr::null(),
                        half_extent,
                    )
                },
                PlaneShapeSettings_Create,
            )
        }
    }

    /// A shape with unit mass, a local center of mass and no collision geometry.
    pub fn empty(center_of_mass: impl Into<[f32; 3]>) -> Result<Self, ShapeError> {
        let center = finite(center_of_mass.into())?;
        // SAFETY: Jolt copies the center of mass.
        unsafe {
            Self::build(
                || EmptyShapeSettings_new_Vec3(&raw const center),
                EmptyShapeSettings_Create,
            )
        }
    }

    /// A sphere centered on the origin.
    pub fn sphere(radius: f32) -> Result<Self, ShapeError> {
        finite([radius])?;
        // SAFETY: Jolt copies the values and checks the dimensions. A null material selects the
        // default.
        unsafe {
            Self::build(
                || SphereShapeSettings_new_f32_PhysicsMaterial(radius, ptr::null()),
                SphereShapeSettings_Create,
            )
        }
    }

    /// A box with sharp edges.
    pub fn cuboid(half_extents: impl Into<[f32; 3]>) -> Result<Self, ShapeError> {
        Self::cuboid_with_convex_radius(half_extents, 0.0)
    }

    /// Half extents include the rounding radius. Jolt limits it to the smallest half extent.
    pub fn cuboid_with_convex_radius(
        half_extents: impl Into<[f32; 3]>,
        convex_radius: f32,
    ) -> Result<Self, ShapeError> {
        let half = finite(half_extents.into())?;
        finite([convex_radius])?;
        // SAFETY: Jolt copies the values and checks the dimensions. A null material selects the
        // default.
        unsafe {
            Self::build(
                || {
                    BoxShapeSettings_new_Vec3_f32_PhysicsMaterial(
                        &raw const half,
                        convex_radius,
                        ptr::null(),
                    )
                },
                BoxShapeSettings_Create,
            )
        }
    }

    /// Half height is measured along Y between the center and the center of one cap.
    /// A zero half height gives a sphere.
    pub fn capsule(half_height: f32, radius: f32) -> Result<Self, ShapeError> {
        finite([half_height, radius])?;
        // SAFETY: Jolt copies the values and checks the dimensions. A null material selects the
        // default.
        unsafe {
            Self::build(
                || {
                    CapsuleShapeSettings_new_f32_f32_PhysicsMaterial(
                        half_height,
                        radius,
                        ptr::null(),
                    )
                },
                CapsuleShapeSettings_Create,
            )
        }
    }

    /// A Y-axis cylinder with Jolt's default edge rounding.
    pub fn cylinder(half_height: f32, radius: f32) -> Result<Self, ShapeError> {
        Self::cylinder_with_convex_radius(half_height, radius, DEFAULT_CONVEX_RADIUS)
    }

    /// The outer dimensions include the rounding radius.
    pub fn cylinder_with_convex_radius(
        half_height: f32,
        radius: f32,
        convex_radius: f32,
    ) -> Result<Self, ShapeError> {
        finite([half_height, radius, convex_radius])?;
        // SAFETY: Jolt copies the values and checks the dimensions. A null material selects the
        // default.
        unsafe {
            Self::build(
                || {
                    CylinderShapeSettings_new_f32_f32_f32_PhysicsMaterial(
                        half_height,
                        radius,
                        convex_radius,
                        ptr::null(),
                    )
                },
                CylinderShapeSettings_Create,
            )
        }
    }

    /// Builds a convex hull using Jolt's hull tolerance and maximum convex radius.
    pub fn convex_hull<P: Copy + Into<[f32; 3]>>(points: &[P]) -> Result<Self, ShapeError> {
        if points.len() > i32::MAX as usize {
            return Err(InvalidInput("too many points for the convex hull builder"));
        }
        crate::initialize();
        // SAFETY: The settings own the array of points and outlive its use.
        unsafe {
            let settings = ConvexHullShapeSettings_new();
            let vertices = ConvexHullShapeSettings_mPoints(settings.as_ptr());
            Array_Vec3_reserve(vertices, points.len());
            for &point in points {
                let [x, y, z] = finite(point.into())?;
                Array_Vec3_emplace_f32_f32_f32(vertices, x, y, z);
            }
            Self::created(ConvexHullShapeSettings_Create(settings.as_ptr()))
        }
    }

    /// An indexed, one-sided mesh with counterclockwise winding. Jolt removes
    /// duplicate and degenerate triangles, including those lost to quantization.
    pub fn mesh<P: Copy + Into<[f32; 3]>>(
        vertices: &[P],
        triangles: &[[u32; 3]],
    ) -> Result<Self, ShapeError> {
        Self::build_mesh(vertices, triangles, &[])
    }

    /// As with `mesh`, with a material for each triangle, which contacts report. The numbers are
    /// your own, as in [`Self::with_material`]. A mesh can hold [`MAX_MESH_MATERIALS`] different
    /// ones.
    pub fn mesh_with_materials<P: Copy + Into<[f32; 3]>>(
        vertices: &[P],
        triangles: &[[u32; 3]],
        materials: &[u32],
    ) -> Result<Self, ShapeError> {
        if materials.len() != triangles.len() {
            return Err(InvalidInput("expected a material for each triangle"));
        }
        Self::build_mesh(vertices, triangles, materials)
    }

    /// The materials can be empty.
    fn build_mesh<P: Copy + Into<[f32; 3]>>(
        vertices: &[P],
        triangles: &[[u32; 3]],
        materials: &[u32],
    ) -> Result<Self, ShapeError> {
        if vertices.len() > i32::MAX as usize || triangles.len() > u32::MAX as usize / 3 {
            return Err(InvalidInput("mesh exceeds Jolt's index range"));
        }
        // Sanitize and the compression pass dereference indices before Create checks them.
        if triangles
            .iter()
            .flatten()
            .any(|&index| index as usize >= vertices.len())
        {
            return Err(InvalidInput("triangle references a missing vertex"));
        }
        let mut distinct = Vec::new();
        for &material in materials {
            if !distinct.contains(&material) {
                if distinct.len() == MAX_MESH_MATERIALS {
                    return Err(InvalidInput("mesh has more than 32 materials"));
                }
                distinct.push(material);
            }
        }
        crate::initialize();
        // SAFETY: The settings own the arrays and outlive their use. They retain the materials.
        // Every index was checked above.
        unsafe {
            let settings = MeshShapeSettings_new();
            let points = MeshShapeSettings_mTriangleVertices(settings.as_ptr());
            Array_Float3_reserve(points, vertices.len());
            for &vertex in vertices {
                let [x, y, z] = finite(vertex.into())?;
                Array_Float3_emplace_f32_f32_f32(points, x, y, z);
            }
            for &material in &distinct {
                Array_RefConst_PhysicsMaterial_push(
                    MeshShapeSettings_mMaterials(settings.as_ptr()),
                    new_material(material).as_ptr(),
                );
            }
            let faces = MeshShapeSettings_mIndexedTriangles(settings.as_ptr());
            Array_IndexedTriangle_reserve(faces, triangles.len());
            for (i, &[a, b, c]) in triangles.iter().enumerate() {
                let material = materials
                    .get(i)
                    .and_then(|material| distinct.iter().position(|m| m == material))
                    .unwrap_or(0);
                Array_IndexedTriangle_emplace(faces, a, b, c, material as u32, 0);
            }
            MeshShapeSettings_Sanitize(settings.as_ptr());
            Self::created(MeshShapeSettings_Create(settings.as_ptr()))
        }
    }

    /// An immutable compound. Its parts keep their relative positions and rotations.
    /// The compound owns its children independently of the input handles.
    ///
    /// A single part doesn't need a compound, so the result is just that part, moved and rotated.
    /// See [`World::part`](crate::World::part) for which part a query hit.
    pub fn compound(parts: &[CompoundPart<'_>]) -> Result<Self, ShapeError> {
        // Jolt returns the original shape for one untransformed child.
        if let [part] = parts
            && part.position == crate::math::to_vector([0.; 3])
            && part.rotation == crate::math::to_rotation([0., 0., 0., 1.])
        {
            return Ok(part.shape.clone());
        }
        // StaticCompoundShape allocates its build stack with a 32-bit byte count.
        // Each entry contains seven 32-bit indices and a 16-byte aligned AABox.
        if parts.len() > u32::MAX as usize / 64 {
            return Err(InvalidInput("compound exceeds Jolt's build stack size"));
        }
        crate::initialize();
        // SAFETY: The settings own the array of parts, copy each transform and retain each shape.
        unsafe {
            let settings = StaticCompoundShapeSettings_new();
            let compound = StaticCompoundShapeSettings_as_CompoundShapeSettings(settings.as_ptr());
            Array_CompoundShapeSettings_SubShapeSettings_reserve(
                CompoundShapeSettings_mSubShapes(compound),
                parts.len(),
            );
            for part in parts {
                let position = finite(crate::math::to_array(part.position))?;
                let rotation = world::checked_rotation(part.rotation)
                    .map_err(|_| InvalidInput("invalid child orientation"))?;
                CompoundShapeSettings_AddShape_Vec3_Quat_Shape_u32(
                    compound,
                    &raw const position,
                    &raw const rotation,
                    part.shape.as_raw(),
                    0,
                );
            }
            Self::created(StaticCompoundShapeSettings_Create_const(settings.as_ptr()))
        }
    }

    /// Square, row-major samples along X then Z. A vertex at (x, z) is placed at
    /// offset + scale * [x, heights[z * sample_count + x], z]. Use HEIGHT_FIELD_HOLE
    /// to omit a sample.
    pub fn height_field(
        heights: &[f32],
        sample_count: u32,
        offset: impl Into<[f32; 3]>,
        scale: impl Into<[f32; 3]>,
    ) -> Result<Self, ShapeError> {
        Self::height_field_with_options(
            heights,
            sample_count,
            offset,
            scale,
            HeightFieldOptions::default(),
        )
    }

    /// As with height_field, with explicit compression settings.
    pub fn height_field_with_options(
        heights: &[f32],
        sample_count: u32,
        offset: impl Into<[f32; 3]>,
        scale: impl Into<[f32; 3]>,
        options: HeightFieldOptions,
    ) -> Result<Self, ShapeError> {
        let HeightFieldOptions {
            block_size,
            bits_per_sample,
        } = options;
        // Jolt rounds to whole blocks and shifts by the bit count before it validates these fields.
        if !(2..=8).contains(&block_size) || !(1..=16).contains(&bits_per_sample) {
            return Err(InvalidInput("invalid height field block size or bit depth"));
        }
        if sample_count <= block_size
            || sample_count.checked_mul(sample_count).map(|n| n as usize) != Some(heights.len())
        {
            return Err(InvalidInput(
                "expected a square height field spanning at least two blocks per side",
            ));
        }
        // HeightFieldShape stores the bit position of each sample in a signed
        // int and packs active edges with unsigned 32-bit arithmetic.
        let side = u64::from(sample_count.div_ceil(block_size) * block_size);
        if (side * side - 1) * u64::from(bits_per_sample) > i32::MAX as u64
            || (side - 1).pow(2) * 3 + 7 > u64::from(u32::MAX)
        {
            return Err(InvalidInput(
                "height field exceeds Jolt's packed buffer range",
            ));
        }
        let offset = finite(offset.into())?;
        let scale = finite(scale.into())?;
        if scale.into_iter().any(|v| v <= 0.0) {
            return Err(InvalidInput("height field scales must be positive"));
        }
        let mut min = f32::MAX;
        let mut max = f32::MIN;
        for &height in heights {
            if height != HEIGHT_FIELD_HOLE {
                finite([height])?;
                min = min.min(height);
                max = max.max(height);
            }
        }
        let last = (side - 1) as f32;
        finite([offset[0] + scale[0] * last, offset[2] + scale[2] * last])?;
        if min <= max {
            // Quantization multiplies a block's height difference by the sample
            // mask before division and conversion to an integer.
            let mask = ((1_u32 << bits_per_sample) - 1) as f32;
            finite([
                (max - min) * mask,
                offset[1] + scale[1] * min,
                offset[1] + scale[1] * max,
            ])?;
        }
        crate::initialize();
        // SAFETY: `heights` holds `sample_count` squared samples, which Jolt copies.
        unsafe {
            let materials = Array_RefConst_PhysicsMaterial_new();
            let settings =
                HeightFieldShapeSettings_new_f32_Vec3_Vec3_u32_u8_Array_RefConst_PhysicsMaterial(
                    heights.as_ptr(),
                    &raw const offset,
                    &raw const scale,
                    sample_count,
                    ptr::null(),
                    materials.as_ptr(),
                );
            HeightFieldShapeSettings_set_mBlockSize(settings.as_ptr(), block_size);
            HeightFieldShapeSettings_set_mBitsPerSample(settings.as_ptr(), bits_per_sample);
            Self::created(HeightFieldShapeSettings_Create(settings.as_ptr()))
        }
    }
}
