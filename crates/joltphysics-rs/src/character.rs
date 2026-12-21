//! Jolt virtual characters are advanced explicitly, independently of the rigid-body step.

#[cfg(jolt_double_precision)]
use crate::sys::CharacterVirtual_new_CharacterVirtualSettings_DVec3_Quat_PhysicsSystem as create;
#[cfg(not(jolt_double_precision))]
use crate::sys::CharacterVirtual_new_CharacterVirtualSettings_Vec3_Quat_PhysicsSystem as create;
use crate::{
    Error, ObjectLayer, Position, Real, Rotation, Shape, Vector, World,
    handles::Handle,
    math::{nonnegative, read, to_position, to_vector},
    sys::*,
    world::{MOVING, checked_vector, native_position, quaternion, vector},
};

/// What a character is standing on.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GroundState {
    /// On the ground and able to move freely.
    OnGround,
    /// On a slope that is too steep to climb. Apply a downward velocity to slide.
    OnSteepGround,
    /// Touching something that doesn't support the character, which should fall.
    NotSupported,
    /// Touching nothing.
    InAir,
}

/// A virtual character has no rigid body. The layer selects the world's
/// collision filters, and the shape offset is relative to the character origin.
#[derive(Debug, Clone, Copy)]
pub struct CharacterSettings {
    /// Initial world position of the character origin.
    pub position: Position,
    /// Unit quaternion, in XYZW order with array math.
    pub rotation: Rotation,
    /// The object layer used for the character's collisions.
    pub layer: ObjectLayer,
    /// Offset of the shape from the character origin, in local space.
    pub shape_offset: Vector,
    /// Highest local Y coordinate that can support the character.
    /// None accepts contacts at any height.
    pub support_height: Option<f32>,
    /// Maximum walkable slope in radians.
    pub max_slope_angle: f32,
    /// Kilograms. The character's weight pushes down on the body it stands on.
    pub mass: f32,
    /// Maximum force in newtons with which the character can push bodies.
    pub max_strength: f32,
    /// Avoid collisions with the internal edges of meshes and compounds, at some cost.
    pub enhanced_internal_edge_removal: bool,
}

impl CharacterSettings {
    /// Uses the default moving layer.
    pub fn new(position: impl Into<[Real; 3]>) -> Self {
        Self {
            position: to_position(position.into()),
            rotation: crate::math::to_rotation([0., 0., 0., 1.]),
            layer: MOVING,
            shape_offset: Vector::default(),
            support_height: None,
            max_slope_angle: 50_f32.to_radians(),
            mass: 70.,
            max_strength: 100.,
            enhanced_internal_edge_removal: false,
        }
    }
}

/// A handle to a specific character in one world. Removing it invalidates its clones.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct CharacterId(Handle);

pub(crate) struct CharacterEntry {
    character: Owned<CharacterVirtual>,
    broad: Owned<DefaultBroadPhaseLayerFilter>,
    objects: Owned<DefaultObjectLayerFilter>,
    bodies: Owned<BodyFilter>,
    shapes: Owned<ShapeFilter>,
    extended: Owned<CharacterVirtual_ExtendedUpdateSettings>,
    scratch: Owned<Vec3>,
    min_time_remaining: f32,
}

enum Action {
    Refresh,
    Update(f32),
    Extended(f32),
}

fn check_step(dt: f32) -> Result<(), Error> {
    if dt.is_finite() && dt > 0. {
        Ok(())
    } else {
        Err(Error::InvalidTimeStep)
    }
}

// Jolt's sCorrectFractionForCharacterPadding only handles convex leaves and
// recurses through these three kinds of containers.
unsafe fn supports_character(shape: *const crate::sys::Shape) -> bool {
    // SAFETY: The caller supplies a live shape, which keeps its children alive. Each cast follows
    // the type that Jolt reported.
    unsafe {
        match Shape_GetType(shape) {
            EShapeType::Convex => true,
            EShapeType::Compound => {
                let compound = shape.cast::<CompoundShape>();
                (0..CompoundShape_GetNumSubShapes(compound)).all(|i| {
                    let child = CompoundShape_GetSubShape(compound, i);
                    supports_character(RefConst_Shape_GetPtr(CompoundShape_SubShape_mShape_const(
                        child,
                    )))
                })
            }
            _ if matches!(
                Shape_GetSubType(shape),
                EShapeSubType::RotatedTranslated | EShapeSubType::Scaled
            ) =>
            {
                supports_character(DecoratedShape_GetInnerShape(shape.cast()))
            }
            _ => false,
        }
    }
}

/// Methods that take a [CharacterId] panic if it belongs to a different world or was removed,
/// apart from `contains_character` and `remove_character`.
impl World {
    /// Adds a character. The shape must consist of convex shapes, optionally transformed or
    /// compounded.
    pub fn add_character(
        &mut self,
        shape: &Shape,
        settings: CharacterSettings,
    ) -> Result<CharacterId, Error> {
        self.check_layer(settings.layer)?;
        // SAFETY: The handle keeps the shape alive.
        if !unsafe { supports_character(shape.as_raw()) } {
            return Err(Error::InvalidShape);
        }
        if !nonnegative(settings.mass)
            || !nonnegative(settings.max_strength)
            || !settings.max_slope_angle.is_finite()
            || settings.support_height.is_some_and(|h| !h.is_finite())
        {
            return Err(Error::InvalidValue);
        }
        let position = native_position(settings.position)?;
        let rotation = quaternion(settings.rotation)?;
        let offset = vector(settings.shape_offset)?;
        // SAFETY: Jolt copies the settings and retains the shape. The world drops its characters
        // before the system they refer to.
        unsafe {
            let native = CharacterVirtualSettings_new();
            let base = CharacterVirtualSettings_as_CharacterBaseSettings(native.as_ptr());
            RefConst_Shape_set(CharacterBaseSettings_mShape(base), shape.as_raw());
            CharacterBaseSettings_set_mMaxSlopeAngle(base, settings.max_slope_angle);
            CharacterBaseSettings_set_mEnhancedInternalEdgeRemoval(
                base,
                settings.enhanced_internal_edge_removal,
            );
            if let Some(y) = settings.support_height {
                Plane_SetConstant(CharacterBaseSettings_mSupportingVolume(base), -y);
            }
            CharacterVirtualSettings_set_mMass(native.as_ptr(), settings.mass);
            CharacterVirtualSettings_set_mMaxStrength(native.as_ptr(), settings.max_strength);
            Vec3_assign(
                CharacterVirtualSettings_mShapeOffset(native.as_ptr()),
                offset.as_ptr(),
            );
            let system = self.as_raw();
            let id = self.characters.insert_with(|_| CharacterEntry {
                character: create(
                    native.as_ptr(),
                    position.as_ptr(),
                    rotation.as_ptr(),
                    system,
                ),
                broad: PhysicsSystem_GetDefaultBroadPhaseLayerFilter(system, settings.layer),
                objects: PhysicsSystem_GetDefaultLayerFilter(system, settings.layer),
                bodies: BodyFilter_new(),
                shapes: ShapeFilter_new(),
                extended: CharacterVirtual_ExtendedUpdateSettings_new(),
                scratch: offset,
                min_time_remaining: CharacterVirtualSettings_mMinTimeRemaining(native.as_ptr()),
            });
            Ok(CharacterId(id))
        }
    }

    /// Whether the character is still in this world.
    pub fn contains_character(&self, id: &CharacterId) -> bool {
        self.characters.get(&id.0).is_some()
    }

    /// Removes a character. Returns false if it is no longer present.
    pub fn remove_character(&mut self, id: &CharacterId) -> bool {
        self.characters.remove(&id.0).is_some()
    }

    fn character(&self, id: &CharacterId) -> *const CharacterVirtual {
        self.characters
            .get(&id.0)
            .expect("foreign or removed character")
            .character
            .as_ptr()
    }

    fn character_base(&self, id: &CharacterId) -> *const CharacterBase {
        // SAFETY: `character` returns a live character.
        unsafe { CharacterVirtual_as_const_CharacterBase(self.character(id)) }
    }

    fn character_mut(&mut self, id: &CharacterId) -> &mut CharacterEntry {
        self.characters
            .get_mut(&id.0)
            .expect("foreign or removed character")
    }

    /// World position of the character origin.
    pub fn character_position(&self, id: &CharacterId) -> Position {
        // SAFETY: `character` returns a live character.
        to_position(read(|p| unsafe {
            CharacterVirtual_GetPosition_into(self.character(id), p);
        }))
    }

    /// Moving a character does not update its cached contacts. Call
    /// `refresh_character_contacts` to recompute them without advancing time.
    pub fn set_character_position(
        &mut self,
        id: &CharacterId,
        position: impl Into<[Real; 3]>,
    ) -> Result<(), Error> {
        let p = native_position(position)?;
        // SAFETY: `character_mut` returns a live character. Jolt copies the position.
        unsafe {
            CharacterVirtual_SetPosition(self.character_mut(id).character.as_ptr(), p.as_ptr());
        }
        Ok(())
    }

    /// The velocity used by updates, in meters per second. Collisions don't change it, but an
    /// extended update removes the part that climbs steep slopes.
    pub fn character_velocity(&self, id: &CharacterId) -> Vector {
        // SAFETY: `character` returns a live character.
        to_vector(read(|v| unsafe {
            CharacterVirtual_GetLinearVelocity_into(self.character(id), v);
        }))
    }

    /// Sets the velocity for the next update, in meters per second.
    pub fn set_character_velocity(
        &mut self,
        id: &CharacterId,
        velocity: impl Into<[f32; 3]>,
    ) -> Result<(), Error> {
        let [x, y, z] = checked_vector(velocity)?;
        let entry = self.character_mut(id);
        // SAFETY: The entry owns both objects. Jolt copies the velocity.
        unsafe {
            Vec3_Set(entry.scratch.as_ptr(), x, y, z);
            CharacterVirtual_SetLinearVelocity(entry.character.as_ptr(), entry.scratch.as_ptr());
        }
        Ok(())
    }

    /// What the character is standing on, as of its last update or refresh.
    pub fn character_ground_state(&self, id: &CharacterId) -> GroundState {
        // SAFETY: `character` returns a live character.
        match unsafe { CharacterBase_GetGroundState(self.character_base(id)) } {
            CharacterBase_EGroundState::OnGround => GroundState::OnGround,
            CharacterBase_EGroundState::OnSteepGround => GroundState::OnSteepGround,
            CharacterBase_EGroundState::NotSupported => GroundState::NotSupported,
            CharacterBase_EGroundState::InAir => GroundState::InAir,
            _ => unreachable!("unknown ground state"),
        }
    }

    /// World-space normal of the ground under the character.
    pub fn character_ground_normal(&self, id: &CharacterId) -> Vector {
        // SAFETY: `character` returns a live character.
        to_vector(read(|v| unsafe {
            CharacterBase_GetGroundNormal_into(self.character_base(id), v);
        }))
    }

    /// World-space velocity of the ground under the character.
    pub fn character_ground_velocity(&self, id: &CharacterId) -> Vector {
        // SAFETY: `character` returns a live character.
        to_vector(read(|v| unsafe {
            CharacterBase_GetGroundVelocity_into(self.character_base(id), v);
        }))
    }

    /// Recomputes the character's contacts at its current position without advancing time.
    pub fn refresh_character_contacts(&mut self, id: &CharacterId) {
        self.advance_character(id, Action::Refresh);
    }

    /// Integrate the velocity and resolve collisions. Include gravity in the
    /// velocity yourself. Jolt uses world gravity to load the supporting body.
    pub fn update_character(&mut self, id: &CharacterId, dt: f32) -> Result<(), Error> {
        check_step(dt)?;
        self.advance_character(id, Action::Update(dt));
        Ok(())
    }

    /// As `update_character`, with Jolt's default floor sticking and stair walking.
    pub fn extended_update_character(&mut self, id: &CharacterId, dt: f32) -> Result<(), Error> {
        check_step(dt)?;
        self.advance_character(id, Action::Extended(dt));
        Ok(())
    }

    fn advance_character(&mut self, id: &CharacterId, action: Action) {
        // SAFETY: The world owns the system, the allocator and everything in the entry, and is
        // borrowed exclusively.
        unsafe {
            let system = self.as_raw();
            let alloc = self.allocator.as_ptr();
            let entry = self.character_mut(id);
            let c = entry.character.as_ptr();
            let broad =
                DefaultBroadPhaseLayerFilter_as_const_BroadPhaseLayerFilter(entry.broad.as_ptr());
            let objects =
                DefaultObjectLayerFilter_as_const_ObjectLayerFilter(entry.objects.as_ptr());
            let body = entry.bodies.as_ptr();
            let shape = entry.shapes.as_ptr();
            let gravity = || {
                let [x, y, z] = read(|g| PhysicsSystem_GetGravity_into(system, g));
                Vec3_Set(entry.scratch.as_ptr(), x, y, z);
                entry.scratch.as_ptr()
            };
            // MoveShape skips contact gathering below the time threshold, but
            // Update still applies an impulse to the cached supporting body.
            let refresh = match action {
                Action::Refresh => true,
                Action::Update(dt) | Action::Extended(dt) => dt < entry.min_time_remaining,
            };
            if refresh {
                CharacterVirtual_RefreshContacts(c, broad, objects, body, shape, alloc);
            }
            match action {
                Action::Refresh => {}
                Action::Update(dt) => {
                    CharacterVirtual_Update(c, dt, gravity(), broad, objects, body, shape, alloc);
                }
                Action::Extended(dt) => CharacterVirtual_ExtendedUpdate(
                    c,
                    dt,
                    gravity(),
                    entry.extended.as_ptr(),
                    broad,
                    objects,
                    body,
                    shape,
                    alloc,
                ),
            }
        }
    }
}
