//! Reusable, immutable rest meshes and per-instance simulation settings.

use crate::{
    Activation, BodyId, Error, ObjectLayer, Position, Real, Rotation, Vector, World,
    math::{nonnegative, set_position, to_array, to_position, to_rotation, to_vector},
    sys::*,
    world::{MOVING, check_material, checked_position, checked_rotation, checked_vector},
};

/// One particle of a rest mesh.
#[derive(Debug, Clone, Copy)]
pub struct SoftBodyVertex {
    /// Local coordinates relative to the initial body position.
    pub position: Vector,
    /// Inverse kilograms. Zero pins the vertex.
    pub inverse_mass: f32,
}

impl SoftBodyVertex {
    /// Creates a vertex. An inverse mass of zero pins it.
    pub fn new(position: impl Into<[f32; 3]>, inverse_mass: f32) -> Self {
        Self {
            position: to_vector(position.into()),
            inverse_mass,
        }
    }
}

/// Bending model and compliance (inverse stiffness).
#[derive(Debug, Default, Clone, Copy)]
pub enum Bend {
    /// No resistance to bending.
    #[default]
    None,
    /// Connect the opposite vertices of adjacent triangles, with this compliance. Cheaper than
    /// `Dihedral`.
    Distance(f32),
    /// Preserve the angle between adjacent triangles, with this compliance.
    Dihedral(f32),
}

/// One volume-preserving constraint. Indices refer to the mesh's vertex slice in either winding.
#[derive(Debug, Clone, Copy)]
pub struct Tetrahedron {
    /// Indices of the four corners.
    pub vertices: [u32; 4],
    /// Inverse stiffness. Zero is rigid.
    pub compliance: f32,
}

/// Surface constraints are derived from adjacency. A compliance of zero gives a rigid constraint.
#[derive(Debug, Clone, Copy, Default)]
pub struct SoftBodyConstraints<'a> {
    /// Inverse stiffness of the edges of each triangle.
    pub stretch_compliance: f32,
    /// Inverse stiffness of the diagonals between adjacent triangles.
    pub shear_compliance: f32,
    /// Resistance to bending between adjacent triangles.
    pub bend: Bend,
    /// Tetrahedra that keep their volume.
    pub volumes: &'a [Tetrahedron],
}

/// Immutable, optimized mesh. Instances share the native constraints and own separate vertex state.
pub struct SoftBodyMesh(Owned<SoftBodySharedSettings>);

// SAFETY: The builder completes Optimize before publication. Native ownership is intrusive and
// atomic.
unsafe impl Send for SoftBodyMesh {}
// SAFETY: As above.
unsafe impl Sync for SoftBodyMesh {}

fn check_nonnegative(value: f32) -> Result<(), Error> {
    if nonnegative(value) {
        Ok(())
    } else {
        Err(Error::InvalidValue)
    }
}

impl SoftBodyMesh {
    /// Faces use zero-based indices. For pressure, close the surface and wind its faces outwards.
    pub fn new(
        vertices: &[SoftBodyVertex],
        triangles: &[[u32; 3]],
        constraints: SoftBodyConstraints<'_>,
    ) -> Result<Self, Error> {
        crate::initialize();
        let (bend, compliance) = match constraints.bend {
            Bend::None => (SoftBodySharedSettings_EBendType::None, f32::MAX),
            Bend::Distance(c) => (SoftBodySharedSettings_EBendType::Distance, c),
            Bend::Dihedral(c) => (SoftBodySharedSettings_EBendType::Dihedral, c),
        };
        for value in [
            constraints.stretch_compliance,
            constraints.shear_compliance,
            compliance,
        ] {
            check_nonnegative(value)?;
        }
        check_mesh(vertices, triangles, constraints)?;
        // SAFETY: The shared settings own every array filled here. `check_mesh` and
        // `oriented_vertices` checked the indices.
        unsafe {
            let shared = SoftBodySharedSettings_new();
            let points = SoftBodySharedSettings_mVertices(shared.as_ptr());
            Array_SoftBodySharedSettings_Vertex_reserve(points, vertices.len());
            for v in vertices {
                Array_SoftBodySharedSettings_Vertex_emplace_Float3_Float3_f32(
                    points,
                    &to_array(v.position),
                    &[0.0; 3],
                    v.inverse_mass,
                );
            }
            let faces = SoftBodySharedSettings_mFaces(shared.as_ptr());
            Array_SoftBodySharedSettings_Face_reserve(faces, triangles.len());
            for &[a, b, c] in triangles {
                Array_SoftBodySharedSettings_Face_emplace_u32_u32_u32_u32(faces, a, b, c, 0);
            }
            let attributes = SoftBodySharedSettings_VertexAttributes_new_f32_f32_f32_SoftBodySharedSettings_ELRAType_f32(
                    constraints.stretch_compliance, constraints.shear_compliance, compliance,
                    SoftBodySharedSettings_ELRAType::None, 1.0,
                );
            SoftBodySharedSettings_CreateConstraints(
                shared.as_ptr(),
                attributes.as_ptr(),
                1,
                bend,
                8.0_f32.to_radians(),
            );
            if !constraints.volumes.is_empty() {
                let volumes = SoftBodySharedSettings_mVolumeConstraints(shared.as_ptr());
                Array_SoftBodySharedSettings_Volume_reserve(volumes, constraints.volumes.len());
                for volume in constraints.volumes {
                    let [a, b, c, d] = oriented_vertices(vertices, volume)?;
                    Array_SoftBodySharedSettings_Volume_emplace_u32_u32_u32_u32_f32(
                        volumes,
                        a,
                        b,
                        c,
                        d,
                        volume.compliance,
                    );
                }
                SoftBodySharedSettings_CalculateVolumeConstraintVolumes(shared.as_ptr());
            }
            SoftBodySharedSettings_Optimize(shared.as_ptr());
            Ok(Self(shared))
        }
    }

    /// Borrows the native settings, which must stay immutable.
    pub fn as_raw(&self) -> *const SoftBodySharedSettings {
        self.0.as_ptr()
    }
}

/// Settings for one instance of a mesh.
#[derive(Clone, Copy, Debug)]
pub struct SoftBodySettings {
    /// Initial world position of the mesh origin.
    pub position: Position,
    /// Unit quaternion, in XYZW order with array math.
    pub rotation: Rotation,
    /// The object layer used for collisions.
    pub layer: ObjectLayer,
    /// Whether the body starts awake.
    pub activation: Activation,
    /// A value of your own to store with the body.
    pub user_data: u64,
    /// Solver iterations per step. More iterations make the body stiffer.
    pub iterations: u32,
    /// Damping c in dv/dt = -c * v, normally close to zero.
    pub linear_damping: f32,
    /// Maximum speed of a vertex in meters per second.
    pub max_linear_velocity: f32,
    /// Friction coefficient, zero or more.
    pub friction: f32,
    /// Bounciness, normally from zero through one.
    pub restitution: f32,
    /// Gas constant nRT. The actual pressure depends on the volume at each solver iteration.
    pub pressure: f32,
    /// Multiplier for gravity on this body.
    pub gravity_factor: f32,
    /// Distance in meters to keep vertices away from other surfaces, which avoids z-fighting.
    pub vertex_radius: f32,
    /// Recenter the body as its vertices move.
    pub update_position: bool,
    /// Bake the initial rotation into the vertices.
    pub make_rotation_identity: bool,
    /// Whether the body can fall asleep when it comes to rest.
    pub allow_sleeping: bool,
    /// Whether queries hit both sides of each face.
    pub faces_double_sided: bool,
}

impl SoftBodySettings {
    /// Uses Jolt's defaults in the default moving layer.
    pub fn new(position: impl Into<[Real; 3]>) -> Self {
        Self {
            position: to_position(position.into()),
            rotation: to_rotation([0., 0., 0., 1.]),
            layer: MOVING,
            activation: Activation::Activate,
            user_data: 0,
            iterations: 5,
            linear_damping: 0.1,
            max_linear_velocity: 500.,
            friction: 0.2,
            restitution: 0.,
            pressure: 0.,
            gravity_factor: 1.,
            vertex_radius: 0.,
            update_position: true,
            make_rotation_identity: true,
            allow_sleeping: true,
            faces_double_sided: false,
        }
    }
}

impl World {
    /// Builds a cloth mesh and instantiates it with default solver settings.
    pub fn add_cloth(
        &self,
        origin: impl Into<[Real; 3]>,
        vertices: &[SoftBodyVertex],
        triangles: &[[u32; 3]],
    ) -> Result<BodyId, Error> {
        let mesh = SoftBodyMesh::new(vertices, triangles, Default::default())?;
        self.add_soft_body(&mesh, SoftBodySettings::new(origin))
    }

    /// Adds an instance of a mesh. Instances have independent vertex state.
    pub fn add_soft_body(
        &self,
        mesh: &SoftBodyMesh,
        settings: SoftBodySettings,
    ) -> Result<BodyId, Error> {
        self.check_layer(settings.layer)?;
        if settings.iterations == 0
            || settings.iterations == u32::MAX
            || !settings.gravity_factor.is_finite()
            || ![
                settings.linear_damping,
                settings.max_linear_velocity,
                settings.pressure,
                settings.vertex_radius,
            ]
            .into_iter()
            .all(nonnegative)
        {
            return Err(Error::InvalidValue);
        }
        check_material(settings.friction)?;
        check_material(settings.restitution)?;
        let [px, py, pz] = checked_position(settings.position)?;
        let [x, y, z, w] = checked_rotation(settings.rotation)?;
        // SAFETY: Jolt copies the settings and retains the mesh.
        unsafe {
            let native = SoftBodyCreationSettings_new();
            let s = native.as_ptr();
            RefConst_SoftBodySharedSettings_set(
                SoftBodyCreationSettings_mSettings(s),
                mesh.as_raw(),
            );
            set_position(SoftBodyCreationSettings_mPosition(s), px, py, pz);
            Quat_Set(SoftBodyCreationSettings_mRotation(s), x, y, z, w);
            SoftBodyCreationSettings_set_mObjectLayer(s, settings.layer);
            SoftBodyCreationSettings_set_mUserData(s, settings.user_data);
            SoftBodyCreationSettings_set_mNumIterations(s, settings.iterations);
            SoftBodyCreationSettings_set_mLinearDamping(s, settings.linear_damping);
            SoftBodyCreationSettings_set_mMaxLinearVelocity(s, settings.max_linear_velocity);
            SoftBodyCreationSettings_set_mFriction(s, settings.friction);
            SoftBodyCreationSettings_set_mRestitution(s, settings.restitution);
            SoftBodyCreationSettings_set_mPressure(s, settings.pressure);
            SoftBodyCreationSettings_set_mGravityFactor(s, settings.gravity_factor);
            SoftBodyCreationSettings_set_mVertexRadius(s, settings.vertex_radius);
            SoftBodyCreationSettings_set_mUpdatePosition(s, settings.update_position);
            SoftBodyCreationSettings_set_mMakeRotationIdentity(s, settings.make_rotation_identity);
            SoftBodyCreationSettings_set_mAllowSleeping(s, settings.allow_sleeping);
            SoftBodyCreationSettings_set_mFacesDoubleSided(s, settings.faces_double_sided);
            self.insert_soft_body(s, settings.activation)
        }
    }

    /// Signed volume of the current surface, in cubic meters. Meaningful for closed meshes.
    pub fn soft_body_volume(&self, id: &BodyId) -> Option<f32> {
        let lock = self.read_body(id);
        // SAFETY: The lock keeps the body alive. A non-null result is its soft body motion.
        unsafe {
            let motion = Body_soft_motion_const(BodyLockRead_GetBody(lock.as_ptr()));
            (!motion.is_null()).then(|| SoftBodyMotionProperties_GetVolume(motion))
        }
    }

    /// Change the gas content and wake the soft body.
    pub fn set_soft_body_pressure(&mut self, id: &BodyId, pressure: f32) -> Result<(), Error> {
        check_nonnegative(pressure)?;
        // SAFETY: `exclusive_body` borrows a live body. A non-null result is its soft body motion.
        unsafe {
            let motion = Body_soft_motion(self.exclusive_body(id));
            if motion.is_null() {
                return Err(Error::InvalidMotion);
            }
            SoftBodyMotionProperties_SetPressure(motion, pressure);
            BodyInterface_ActivateBody(self.bodies_mut(), id.as_raw());
        }
        Ok(())
    }

    /// Borrows the live vertices until the closure returns. Positions and velocities
    /// are relative to the center of mass. Returns None for a rigid body.
    ///
    /// # Panics
    /// Panics if the identifier belongs to a different world.
    pub fn with_soft_body_vertices<R>(
        &mut self,
        id: &BodyId,
        read: impl FnOnce(&[SoftBodyVertexView]) -> R,
    ) -> Option<R> {
        // SAFETY: `exclusive_body` borrows a live body. A non-null result is its soft body motion,
        // whose vertices stay in place during the exclusive borrow.
        unsafe {
            let motion = Body_soft_motion_const(self.exclusive_body(id));
            if motion.is_null() {
                return None;
            }
            let vertices = SoftBodyMotionProperties_GetVertices_const(motion);
            let count = Array_SoftBodyVertex_len(vertices);
            // The builder requires a nonempty mesh. The slice cannot escape the exclusive borrow.
            let data = Array_SoftBodyVertex_data_const(vertices).cast::<SoftBodyVertexView>();
            Some(read(std::slice::from_raw_parts(data, count)))
        }
    }
}

fn delta(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    std::array::from_fn(|n| a[n] - b[n])
}

fn cross([x, y, z]: [f32; 3], [u, v, w]: [f32; 3]) -> [f32; 3] {
    [y * w - z * v, z * u - x * w, x * v - y * u]
}

fn dot(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn check_length(v: [f32; 3]) -> Result<(), Error> {
    let length_sq = dot(v, v);
    if !length_sq.is_finite() || length_sq == 0. {
        return Err(Error::InvalidMesh);
    }
    Ok(())
}

fn check_mesh(
    vertices: &[SoftBodyVertex],
    triangles: &[[u32; 3]],
    constraints: SoftBodyConstraints<'_>,
) -> Result<(), Error> {
    // Jolt narrows vertex counts to int and encodes an edge as 3 * face + corner.
    if vertices.len() > i32::MAX as usize
        || triangles.is_empty()
        || triangles.len() > u32::MAX as usize / 3
        || constraints.volumes.len() > u32::MAX as usize
    {
        return Err(Error::InvalidMesh);
    }
    for v in vertices {
        if checked_vector(v.position).is_err() || !nonnegative(v.inverse_mass) {
            return Err(Error::InvalidMesh);
        }
    }
    let point = |i| vertex_position(vertices, i);
    let mut neighbors = std::collections::HashMap::<(u32, u32), Vec<u32>>::new();
    for &[i, j, k] in triangles {
        let [a, b, c] = [point(i)?, point(j)?, point(k)?];
        let ab = delta(b, a);
        let ac = delta(c, a);
        check_length(ab)?;
        check_length(ac)?;
        check_length(delta(c, b))?;
        check_length(cross(ab, ac))?;
        // Distance bends also connect opposite vertices of adjacent triangles.
        if matches!(constraints.bend, Bend::Distance(_)) {
            for (u, v, w) in [(i, j, k), (j, k, i), (k, i, j)] {
                let others = neighbors.entry((u.min(v), u.max(v))).or_default();
                for &other in others.iter() {
                    if other != w {
                        check_length(delta(point(other)?, point(w)?))?;
                    }
                }
                others.push(w);
            }
        }
    }
    Ok(())
}

fn vertex_position(vertices: &[SoftBodyVertex], index: u32) -> Result<[f32; 3], Error> {
    vertices
        .get(index as usize)
        .map(|v| to_array(v.position))
        .ok_or(Error::InvalidMesh)
}

fn oriented_vertices(
    vertices: &[SoftBodyVertex],
    tetrahedron: &Tetrahedron,
) -> Result<[u32; 4], Error> {
    check_nonnegative(tetrahedron.compliance)?;
    let [i, j, k, l] = tetrahedron.vertices;
    let point = |i| vertex_position(vertices, i);
    let [a, b, c, d] = [point(i)?, point(j)?, point(k)?, point(l)?];
    let volume = dot(cross(delta(b, a), delta(c, a)), delta(d, a));
    if volume == 0.
        || !volume.is_finite()
        || i == j
        || i == k
        || i == l
        || j == k
        || j == l
        || k == l
    {
        return Err(Error::InvalidMesh);
    }
    // Jolt uses unsigned volume error with the gradient of the signed volume.
    Ok(if volume < 0. {
        [i, k, j, l]
    } else {
        tetrahedron.vertices
    })
}
