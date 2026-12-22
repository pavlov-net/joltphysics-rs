use crate::{
    BodyId, Error, Motion, Position, Real, Shape, Vector, World,
    joint::unit_axis,
    math::{invertible, nonnegative, read, to_array, to_position, to_vector},
    sys::*,
    world::{Recheck, Sweep, check_material, checked_position, checked_rotation, checked_vector},
};

/// Whether an operation should wake a sleeping body.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Activation {
    /// Wake the body.
    #[default]
    Activate,
    /// Leave a sleeping body asleep.
    DontActivate,
}

impl From<Activation> for EActivation {
    fn from(mode: Activation) -> Self {
        match mode {
            Activation::Activate => Self::Activate,
            Activation::DontActivate => Self::DontActivate,
        }
    }
}

/// How Jolt detects collisions during a body's movement.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum MotionQuality {
    /// Test for collisions only at the end of each step. Fast bodies can pass through thin ones.
    #[default]
    Discrete,
    /// Sweep the shape along the translation during a step. Rotation is not swept.
    LinearCast,
}

impl From<MotionQuality> for EMotionQuality {
    fn from(quality: MotionQuality) -> Self {
        match quality {
            MotionQuality::Discrete => Self::Discrete,
            MotionQuality::LinearCast => Self::LinearCast,
        }
    }
}

/// What a body floats in, for [`World::apply_buoyancy`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Fluid {
    /// Weight of the displaced fluid divided by the weight of the body, if it were submerged. One
    /// floats in place, and more rises.
    pub buoyancy: f32,
    /// How strongly it slows movement down. About 0.5 for water.
    pub linear_drag: f32,
    /// How strongly it slows rotation down. About 0.01 for water.
    pub angular_drag: f32,
    /// Velocity of the fluid, in meters per second.
    pub velocity: Vector,
}

impl Default for Fluid {
    /// Water that the body floats on, without a current.
    fn default() -> Self {
        Self {
            buoyancy: 1.2,
            linear_drag: 0.5,
            angular_drag: 0.01,
            velocity: Vector::default(),
        }
    }
}

/// Methods that take a [BodyId] panic if it belongs to a different world or was removed,
/// apart from `contains`, `remove` and `add_joint`.
impl World {
    pub(crate) fn bodies(&self) -> *mut BodyInterface {
        // SAFETY: The system lives as long as this world.
        unsafe { PhysicsSystem_GetBodyInterface(self.as_raw()) }
    }

    /// Whether this is a soft body, such as cloth, rather than a rigid one.
    pub fn is_soft_body(&self, body: &BodyId) -> bool {
        // SAFETY: `id` panics unless the body is live in this world.
        unsafe { BodyInterface_GetBodyType(self.bodies(), self.id(body)) == EBodyType::SoftBody }
    }

    /// How the simulation moves this body.
    pub fn motion(&self, body: &BodyId) -> Motion {
        // SAFETY: `id` panics unless the body is live in this world.
        match unsafe { BodyInterface_GetMotionType(self.bodies(), self.id(body)) } {
            EMotionType::Static => Motion::Static,
            EMotionType::Kinematic => Motion::Kinematic,
            EMotionType::Dynamic => Motion::Dynamic,
            _ => unreachable!("unknown Jolt motion type"),
        }
    }

    // The exclusive world borrow excludes queries, insertions and simulation.
    pub(crate) fn bodies_mut(&mut self) -> *mut BodyInterface {
        // SAFETY: The system lives as long as this world.
        unsafe { PhysicsSystem_GetBodyInterfaceNoLock(self.as_raw()) }
    }

    pub(crate) fn exclusive_body(&mut self, body: &BodyId) -> &mut Body {
        // SAFETY: `id` panics unless the body is live, so the lookup is non-null. The returned
        // reference keeps the world borrowed exclusively.
        unsafe {
            let locks = PhysicsSystem_GetBodyLockInterfaceNoLock(self.as_raw());
            let interface = BodyLockInterfaceNoLock_as_const_BodyLockInterface(locks);
            &mut *BodyLockInterface_TryGetBody(interface, self.id(body))
        }
    }

    pub(crate) fn rigid(&mut self, body: &BodyId) -> Result<&Body, Error> {
        let b = self.exclusive_body(body);
        // SAFETY: `b` borrows a live body.
        if unsafe { Body_IsSoftBody(b) } {
            return Err(Error::InvalidMotion);
        }
        Ok(b)
    }

    fn moving_rigid(&mut self, body: &BodyId) -> Result<&Body, Error> {
        let b = self.rigid(body)?;
        // SAFETY: `b` borrows a live body.
        if unsafe { Body_IsStatic(b) } {
            return Err(Error::InvalidMotion);
        }
        Ok(b)
    }

    fn dynamic_rigid(&mut self, body: &BodyId) -> Result<(), Error> {
        // SAFETY: `rigid` borrows a live body.
        if !unsafe { Body_IsDynamic(self.rigid(body)?) } {
            return Err(Error::InvalidMotion);
        }
        Ok(())
    }

    pub(crate) fn read_body(&self, body: &BodyId) -> Owned<BodyLockRead> {
        // SAFETY: `id` panics unless the body is live in this world. Callers drop the lock within
        // their borrow of the world.
        unsafe {
            let locks = PhysicsSystem_GetBodyLockInterface(self.as_raw());
            let lock = BodyLockRead_new(
                BodyLockInterfaceLocking_as_const_BodyLockInterface(locks),
                self.id(body),
            );
            assert!(BodyLockRead_Succeeded(lock.as_ptr()));
            lock
        }
    }

    // The native interface reports Discrete while static, even when the body
    // has stored a different quality for its next transition to dynamic.
    fn sweep(b: &Body) -> Sweep {
        // SAFETY: `b` is live, and its motion properties are read only if it has them.
        unsafe {
            Sweep {
                dynamic: Body_IsDynamic(b),
                sensor: Body_IsSensor(b),
                linear_cast: Body_CanBeKinematicOrDynamic(b)
                    && MotionProperties_GetMotionQuality(Body_GetMotionPropertiesUnchecked_const(
                        b,
                    )) == EMotionQuality::LinearCast,
                shape: Body_GetShape(b),
            }
        }
    }

    /// Changes a rigid body's motion without changing its collision layer.
    /// A body created without motion properties must remain static. Vehicles and bodies with gears
    /// must remain dynamic, and parts of ragdolls can't be static.
    pub fn set_motion(
        &mut self,
        body: &BodyId,
        motion: Motion,
        activation: Activation,
    ) -> Result<(), Error> {
        let b = self.rigid(body)?;
        // SAFETY: `b` borrows a live body.
        if motion != Motion::Static && !unsafe { Body_CanBeKinematicOrDynamic(b) } {
            return Err(Error::InvalidMotion);
        }
        if motion != Motion::Dynamic
            && (self.vehicle_of(body).is_some()
                || self.joints.has_gears(body)
                || (motion == Motion::Static && self.ragdoll_of(body).is_some()))
        {
            return Err(Error::InvalidMotion);
        }
        let b = self.exclusive_body(body);
        let sweep = Sweep {
            dynamic: motion == Motion::Dynamic,
            ..Self::sweep(b)
        };
        // SAFETY: `rigid` checked the body, which keeps its shape alive.
        unsafe {
            sweep.check()?;
            BodyInterface_SetMotionType(
                self.bodies_mut(),
                body.bits(),
                motion.into(),
                activation.into(),
            );
        }
        self.structure_changed();
        Ok(())
    }

    /// How Jolt detects collisions while this body moves. Static bodies report `Discrete`.
    pub fn motion_quality(&self, body: &BodyId) -> MotionQuality {
        // SAFETY: `id` panics unless the body is live in this world.
        match unsafe { BodyInterface_GetMotionQuality(self.bodies(), self.id(body)) } {
            EMotionQuality::Discrete => MotionQuality::Discrete,
            EMotionQuality::LinearCast => MotionQuality::LinearCast,
            _ => unreachable!("unknown Jolt motion quality"),
        }
    }

    /// Changes how Jolt detects collisions while a kinematic or dynamic rigid body moves.
    pub fn set_motion_quality(
        &mut self,
        body: &BodyId,
        quality: MotionQuality,
    ) -> Result<(), Error> {
        let b = self.moving_rigid(body)?;
        let sweep = Sweep {
            linear_cast: quality == MotionQuality::LinearCast,
            ..Self::sweep(b)
        };
        // SAFETY: `moving_rigid` checked the body, which keeps its shape alive.
        unsafe {
            sweep.check()?;
            BodyInterface_SetMotionQuality(self.bodies_mut(), body.bits(), quality.into());
        }
        Ok(())
    }

    /// Keeps the body origin in place and recomputes mass and inertia for bodies with motion properties.
    pub fn set_shape(
        &mut self,
        body: &BodyId,
        shape: &Shape,
        activation: Activation,
    ) -> Result<(), Error> {
        let b = self.rigid(body)?;
        // Temporarily static bodies retain their motion properties and can be reactivated.
        // SAFETY: `b` borrows a live body.
        let update_mass = unsafe { Body_CanBeKinematicOrDynamic(b) };
        if update_mass {
            let sweep = Sweep {
                shape: shape.as_raw(),
                ..Self::sweep(b)
            };
            // SAFETY: The handle keeps the new shape alive.
            unsafe { sweep.check()? };
            if shape.must_be_static() {
                return Err(Error::InvalidShape);
            }
            shape.check_mass()?;
        }
        // SAFETY: `b` borrows a live body.
        let old = unsafe { Body_GetShape(b) };
        if old == shape.as_raw() {
            return Ok(());
        }
        // SAFETY: The body is live. `shape_delta` reads the old shape before `SetShape` releases
        // it.
        unsafe {
            let delta = self.joints.shape_delta(body, old, shape.as_raw());
            BodyInterface_SetShape(
                self.bodies_mut(),
                body.bits(),
                shape.as_raw(),
                update_mass,
                activation.into(),
            );
            if let Some(delta) = delta {
                self.joints.notify_shape_changed(body, delta);
            }
        }
        self.contacts_changed();
        Ok(())
    }

    /// World position of the center of mass, which can differ from the body origin.
    pub fn center_of_mass_position(&self, body: &BodyId) -> Position {
        // SAFETY: `id` panics unless the body is live in this world.
        to_position(read(|p| unsafe {
            BodyInterface_GetCenterOfMassPosition_into(self.bodies(), self.id(body), p);
        }))
    }

    /// Moves the origin without changing the orientation or velocities. Wakes a sleeping body.
    pub fn set_position(
        &mut self,
        body: &BodyId,
        position: impl Into<[Real; 3]>,
    ) -> Result<(), Error> {
        let position = checked_position(position)?;
        // SAFETY: `id` panics unless the body is live in this world. The components outlive the
        // call.
        unsafe {
            BodyInterface_SetPosition(
                self.bodies_mut(),
                self.id(body),
                &raw const position,
                EActivation::Activate,
            );
        }
        Ok(())
    }

    /// Rotates about the body origin and wakes a sleeping body. Array order is XYZW.
    pub fn set_rotation(
        &mut self,
        body: &BodyId,
        rotation: impl Into<[f32; 4]>,
    ) -> Result<(), Error> {
        let rotation = checked_rotation(rotation)?;
        // SAFETY: `id` panics unless the body is live in this world. The components outlive the
        // call.
        unsafe {
            BodyInterface_SetRotation(
                self.bodies_mut(),
                self.id(body),
                &raw const rotation,
                EActivation::Activate,
            );
        }
        Ok(())
    }

    /// Sets the origin and orientation under one body write lock. Velocities are unchanged.
    pub fn set_pose(
        &self,
        body: &BodyId,
        position: impl Into<[Real; 3]>,
        rotation: impl Into<[f32; 4]>,
        activation: Activation,
    ) -> Result<(), Error> {
        let position = checked_position(position)?;
        let rotation = checked_rotation(rotation)?;
        // SAFETY: `id` panics unless the body is live in this world. The components outlive the
        // call.
        unsafe {
            BodyInterface_SetPositionAndRotation(
                self.bodies(),
                self.id(body),
                &raw const position,
                &raw const rotation,
                activation.into(),
            );
        }
        Ok(())
    }

    /// Skips the broad phase update and activation if Jolt considers both values unchanged.
    pub fn set_pose_when_changed(
        &self,
        body: &BodyId,
        position: impl Into<[Real; 3]>,
        rotation: impl Into<[f32; 4]>,
        activation: Activation,
    ) -> Result<(), Error> {
        let position = checked_position(position)?;
        let rotation = checked_rotation(rotation)?;
        // SAFETY: `id` panics unless the body is live in this world. The components outlive the
        // call.
        unsafe {
            BodyInterface_SetPositionAndRotationWhenChanged(
                self.bodies(),
                self.id(body),
                &raw const position,
                &raw const rotation,
                activation.into(),
            );
        }
        Ok(())
    }

    /// Sets velocities to move towards a target pose over the supplied interval.
    /// Dynamic bodies are also affected by forces.
    pub fn move_kinematic(
        &mut self,
        body: &BodyId,
        position: impl Into<[Real; 3]>,
        rotation: impl Into<[f32; 4]>,
        seconds: f32,
    ) -> Result<(), Error> {
        self.moving_rigid(body)?;
        if !invertible(seconds) {
            return Err(Error::InvalidTimeStep);
        }
        let position = checked_position(position)?;
        let rotation = checked_rotation(rotation)?;
        // SAFETY: `moving_rigid` checked the body. The components outlive the call.
        unsafe {
            BodyInterface_MoveKinematic(
                self.bodies_mut(),
                body.bits(),
                &raw const position,
                &raw const rotation,
                seconds,
            );
        }
        Ok(())
    }

    /// World-space radians per second.
    pub fn angular_velocity(&self, body: &BodyId) -> Vector {
        // SAFETY: `id` panics unless the body is live in this world.
        to_vector(read(|v| unsafe {
            BodyInterface_GetAngularVelocity_into(self.bodies(), self.id(body), v);
        }))
    }

    /// Velocity at a world-space point including rotation about the center of mass.
    pub fn point_velocity(
        &self,
        body: &BodyId,
        point: impl Into<[Real; 3]>,
    ) -> Result<Vector, Error> {
        let point = checked_position(point)?;
        let mut value = [0.0; 3];
        // SAFETY: `id` panics unless the body is live in this world. The components outlive the
        // call.
        unsafe {
            BodyInterface_GetPointVelocity_into(
                self.bodies(),
                self.id(body),
                &raw const point,
                &raw mut value,
            );
        }
        Ok(to_vector(value))
    }

    /// Sets the velocity of the center of mass, in meters per second, and wakes the body unless it
    /// is zero.
    pub fn set_linear_velocity(
        &mut self,
        body: &BodyId,
        velocity: impl Into<[f32; 3]>,
    ) -> Result<(), Error> {
        self.moving_rigid(body)?;
        let velocity = checked_vector(velocity)?;
        // SAFETY: `moving_rigid` checked the body. The components outlive the call.
        unsafe {
            BodyInterface_SetLinearVelocity(self.bodies_mut(), body.bits(), &raw const velocity);
        }
        Ok(())
    }

    /// Sets the angular velocity, in radians per second, and wakes the body unless it is zero.
    pub fn set_angular_velocity(
        &mut self,
        body: &BodyId,
        velocity: impl Into<[f32; 3]>,
    ) -> Result<(), Error> {
        self.moving_rigid(body)?;
        let velocity = checked_vector(velocity)?;
        // SAFETY: `moving_rigid` checked the body. The components outlive the call.
        unsafe {
            BodyInterface_SetAngularVelocity(self.bodies_mut(), body.bits(), &raw const velocity);
        }
        Ok(())
    }

    /// Sets the linear and angular velocities together, and wakes the body unless both are zero.
    pub fn set_velocities(
        &mut self,
        body: &BodyId,
        linear: impl Into<[f32; 3]>,
        angular: impl Into<[f32; 3]>,
    ) -> Result<(), Error> {
        self.moving_rigid(body)?;
        let linear = checked_vector(linear)?;
        let angular = checked_vector(angular)?;
        // SAFETY: `moving_rigid` checked the body. The components outlive the call.
        unsafe {
            BodyInterface_SetLinearAndAngularVelocity(
                self.bodies_mut(),
                body.bits(),
                &raw const linear,
                &raw const angular,
            );
        }
        Ok(())
    }

    /// Applies a force in newtons until the next update. Cloth distributes it among the vertices.
    pub fn add_force(&mut self, body: &BodyId, force: impl Into<[f32; 3]>) -> Result<(), Error> {
        // SAFETY: `exclusive_body` borrows a live body.
        if !unsafe { Body_IsDynamic(self.exclusive_body(body)) } {
            return Err(Error::InvalidMotion);
        }
        let force = checked_vector(force)?;
        // SAFETY: `exclusive_body` checked the body. The components outlive the call.
        unsafe {
            BodyInterface_AddForce_BodyID_Vec3_EActivation(
                self.bodies_mut(),
                body.bits(),
                &raw const force,
                EActivation::Activate,
            );
        }
        Ok(())
    }

    /// Applies a force at a world-space point, including the resulting torque.
    pub fn add_force_at_point(
        &mut self,
        body: &BodyId,
        force: impl Into<[f32; 3]>,
        point: impl Into<[Real; 3]>,
    ) -> Result<(), Error> {
        self.dynamic_rigid(body)?;
        let force = checked_vector(force)?;
        let point = checked_position(point)?;
        // SAFETY: `dynamic_rigid` checked the body. The components outlive the call.
        unsafe {
            BodyInterface_AddForce_BodyID_Vec3_RVec3_EActivation(
                self.bodies_mut(),
                body.bits(),
                &raw const force,
                &raw const point,
                EActivation::Activate,
            );
        }
        Ok(())
    }

    /// Applies a torque in newton meters until the next update.
    pub fn add_torque(&mut self, body: &BodyId, torque: impl Into<[f32; 3]>) -> Result<(), Error> {
        self.dynamic_rigid(body)?;
        let torque = checked_vector(torque)?;
        // SAFETY: `dynamic_rigid` checked the body. The components outlive the call.
        unsafe {
            BodyInterface_AddTorque(
                self.bodies_mut(),
                body.bits(),
                &raw const torque,
                EActivation::Activate,
            );
        }
        Ok(())
    }

    /// Applies a linear impulse at the center of mass, changing velocity immediately.
    pub fn add_impulse(
        &mut self,
        body: &BodyId,
        impulse: impl Into<[f32; 3]>,
    ) -> Result<(), Error> {
        self.dynamic_rigid(body)?;
        let impulse = checked_vector(impulse)?;
        // SAFETY: `dynamic_rigid` checked the body. The components outlive the call.
        unsafe {
            BodyInterface_AddImpulse_BodyID_Vec3(
                self.bodies_mut(),
                body.bits(),
                &raw const impulse,
            );
        }
        Ok(())
    }

    /// Applies an impulse at a world-space point, including the resulting angular impulse.
    pub fn add_impulse_at_point(
        &mut self,
        body: &BodyId,
        impulse: impl Into<[f32; 3]>,
        point: impl Into<[Real; 3]>,
    ) -> Result<(), Error> {
        self.dynamic_rigid(body)?;
        let impulse = checked_vector(impulse)?;
        let point = checked_position(point)?;
        // SAFETY: `dynamic_rigid` checked the body. The components outlive the call.
        unsafe {
            BodyInterface_AddImpulse_BodyID_Vec3_RVec3(
                self.bodies_mut(),
                body.bits(),
                &raw const impulse,
                &raw const point,
            );
        }
        Ok(())
    }

    /// Applies an angular impulse in newton meter seconds, changing angular velocity immediately.
    pub fn add_angular_impulse(
        &mut self,
        body: &BodyId,
        impulse: impl Into<[f32; 3]>,
    ) -> Result<(), Error> {
        self.dynamic_rigid(body)?;
        let impulse = checked_vector(impulse)?;
        // SAFETY: `dynamic_rigid` checked the body. The components outlive the call.
        unsafe {
            BodyInterface_AddAngularImpulse(self.bodies_mut(), body.bits(), &raw const impulse);
        }
        Ok(())
    }

    /// Pushes a dynamic rigid body up as if it were partly under water, and slows it down. Call this
    /// before every step for each body that touches the water. Returns false if this one doesn't.
    ///
    /// The surface is a plane through a point, with a normal of any nonzero length that points out of
    /// the water. Fails for a body that can't move along any axis, and for a mesh, which has no
    /// volume.
    pub fn apply_buoyancy(
        &mut self,
        body: &BodyId,
        surface: impl Into<[Real; 3]>,
        normal: impl Into<[f32; 3]>,
        fluid: Fluid,
        seconds: f32,
    ) -> Result<bool, Error> {
        // Jolt divides by the inverse mass.
        if !self.mass(body)?.is_finite() {
            return Err(Error::InvalidMotion);
        }
        // SAFETY: `mass` checked the body, which keeps its shape alive.
        if unsafe { Shape_MustBeStatic(Body_GetShape(self.exclusive_body(body))) } {
            return Err(Error::InvalidShape);
        }
        let surface = checked_position(surface)?;
        let normal = unit_axis(normal)?;
        let velocity = checked_vector(fluid.velocity)?;
        if !nonnegative(seconds) {
            return Err(Error::InvalidTimeStep);
        }
        if ![fluid.buoyancy, fluid.linear_drag, fluid.angular_drag]
            .into_iter()
            .all(nonnegative)
        {
            return Err(Error::InvalidValue);
        }
        let gravity = to_array(self.gravity());
        // SAFETY: `mass` checked the body. The components outlive the call.
        Ok(unsafe {
            BodyInterface_ApplyBuoyancyImpulse(
                self.bodies_mut(),
                body.bits(),
                &raw const surface,
                &raw const normal,
                fluid.buoyancy,
                fluid.linear_drag,
                fluid.angular_drag,
                &raw const velocity,
                &raw const gravity,
                seconds,
            )
        })
    }

    fn motion_properties(&mut self, body: &BodyId) -> Result<*mut MotionProperties, Error> {
        let b = self.exclusive_body(body);
        // SAFETY: `b` borrows a live body, which has motion properties if it can move.
        unsafe {
            if !Body_CanBeKinematicOrDynamic(b) {
                return Err(Error::InvalidMotion);
            }
            Ok(Body_GetMotionPropertiesUnchecked(b))
        }
    }

    /// Sets the fractions of the linear and angular velocity that a kinematic or dynamic body loses
    /// per second.
    pub fn set_damping(&mut self, body: &BodyId, linear: f32, angular: f32) -> Result<(), Error> {
        let motion = self.motion_properties(body)?;
        if !nonnegative(linear) || !nonnegative(angular) {
            return Err(Error::InvalidValue);
        }
        // SAFETY: The body is live and the world is borrowed exclusively.
        unsafe {
            MotionProperties_SetLinearDamping(motion, linear);
            MotionProperties_SetAngularDamping(motion, angular);
        }
        Ok(())
    }

    /// The mass of a dynamic rigid body in kilograms. Infinite if it can't move along any axis.
    pub fn mass(&mut self, body: &BodyId) -> Result<f32, Error> {
        let b = self.rigid(body)?;
        // SAFETY: `b` borrows a live body. A dynamic one has motion properties.
        unsafe {
            if !Body_IsDynamic(b) {
                return Err(Error::InvalidMotion);
            }
            let motion = Body_GetMotionPropertiesUnchecked_const(b);
            Ok(MotionProperties_GetInverseMass(motion).recip())
        }
    }

    /// Changes the mass of a dynamic rigid body in kilograms, and its inertia by the same factor.
    pub fn set_mass(&mut self, body: &BodyId, mass: f32) -> Result<(), Error> {
        if !invertible(mass) {
            return Err(Error::InvalidValue);
        }
        if !self.mass(body)?.is_finite() {
            return Err(Error::InvalidMotion);
        }
        // SAFETY: The body is live and has a mass. The world is borrowed exclusively.
        unsafe { MotionProperties_ScaleToMass(self.motion_properties(body)?, mass) }
        Ok(())
    }

    /// Whether the body is awake and being simulated.
    pub fn is_active(&self, body: &BodyId) -> bool {
        // SAFETY: `id` panics unless the body is live in this world.
        unsafe { BodyInterface_IsActive(self.bodies(), self.id(body)) }
    }

    /// Wakes the body. This has no effect on static bodies.
    pub fn activate(&mut self, body: &BodyId) {
        // SAFETY: `id` panics unless the body is live in this world.
        unsafe { BodyInterface_ActivateBody(self.bodies_mut(), self.id(body)) }
    }

    /// Wakes several bodies in one call.
    pub fn activate_bodies(&mut self, bodies: &[BodyId]) {
        for chunk in bodies.chunks(i32::MAX as usize) {
            let ids: Vec<u32> = chunk.iter().map(|body| self.id(body)).collect();
            // SAFETY: `id` panics unless each body is live. The bridge asserts that a BodyID
            // holds just these 32 bits.
            unsafe {
                BodyInterface_ActivateBodies(
                    self.bodies_mut(),
                    ids.as_ptr().cast(),
                    chunk.len() as i32,
                );
            }
        }
    }

    /// Puts an active body to sleep and clears its linear and angular velocities.
    pub fn deactivate(&mut self, body: &BodyId) {
        // SAFETY: `id` panics unless the body is live in this world.
        unsafe { BodyInterface_DeactivateBody(self.bodies_mut(), self.id(body)) }
    }

    /// Whether the body reports contacts without responding to them.
    pub fn is_sensor(&self, body: &BodyId) -> bool {
        // SAFETY: `id` panics unless the body is live in this world.
        unsafe { BodyInterface_IsSensor(self.bodies(), self.id(body)) }
    }

    /// Call this after marking a body whose cached contacts no longer apply.
    fn contacts_changed(&mut self) {
        if self.recheck == Recheck::None {
            self.recheck = Recheck::Marked;
        }
        self.structure_changed();
    }

    /// Makes a rigid body a sensor, which reports contacts without responding to them, or solid
    /// again.
    pub fn set_sensor(&mut self, body: &BodyId, sensor: bool) -> Result<(), Error> {
        let b = self.rigid(body)?;
        // SAFETY: `b` borrows a live body.
        if unsafe { Body_IsSensor(b) } == sensor {
            return Ok(());
        }
        let sweep = Sweep {
            sensor,
            ..Self::sweep(b)
        };
        // SAFETY: `rigid` checked the body, which keeps its shape alive.
        unsafe {
            sweep.check()?;
            let interface = self.bodies_mut();
            BodyInterface_SetIsSensor(interface, body.bits(), sensor);
            // Sensors require overlap. The pair cache also remembers speculative hits and misses.
            BodyInterface_InvalidateContactCache(interface, body.bits());
        }
        self.contacts_changed();
        Ok(())
    }

    /// The value set by `set_user_data` or the body's settings.
    pub fn user_data(&self, body: &BodyId) -> u64 {
        // SAFETY: `id` panics unless the body is live in this world.
        unsafe { BodyInterface_GetUserData(self.bodies(), self.id(body)) }
    }

    /// Stores a value of your own with the body. Contact callbacks receive it.
    pub fn set_user_data(&mut self, body: &BodyId, data: u64) {
        // SAFETY: `id` panics unless the body is live in this world.
        unsafe { BodyInterface_SetUserData(self.bodies_mut(), self.id(body), data) }
    }

    /// The layer that selects which bodies this one can collide with.
    pub fn object_layer(&self, body: &BodyId) -> crate::ObjectLayer {
        // SAFETY: `id` panics unless the body is live in this world.
        unsafe { BodyInterface_GetObjectLayer(self.bodies(), self.id(body)) }
    }

    /// Moves the body to another layer of the world's collision tables.
    pub fn set_object_layer(
        &mut self,
        body: &BodyId,
        layer: crate::ObjectLayer,
    ) -> Result<(), Error> {
        self.check_layer(layer)?;
        self.prepare_layer_change(body, layer);
        // SAFETY: `id` panics unless the body is live in this world.
        unsafe { BodyInterface_SetObjectLayer(self.bodies_mut(), self.id(body), layer) }
        Ok(())
    }

    /// The multiplier for gravity on this body.
    pub fn gravity_factor(&self, body: &BodyId) -> f32 {
        // SAFETY: `id` panics unless the body is live in this world.
        unsafe { BodyInterface_GetGravityFactor(self.bodies(), self.id(body)) }
    }

    /// Sets the multiplier for gravity on a kinematic or dynamic body.
    pub fn set_gravity_factor(&mut self, body: &BodyId, factor: f32) -> Result<(), Error> {
        if !factor.is_finite() {
            return Err(Error::InvalidValue);
        }
        // SAFETY: `exclusive_body` borrows a live body.
        if !unsafe { Body_CanBeKinematicOrDynamic(self.exclusive_body(body)) } {
            return Err(Error::InvalidMotion);
        }
        // SAFETY: `exclusive_body` checked the body.
        unsafe { BodyInterface_SetGravityFactor(self.bodies_mut(), body.bits(), factor) }
        Ok(())
    }

    /// The body's friction coefficient.
    pub fn friction(&self, body: &BodyId) -> f32 {
        // SAFETY: `id` panics unless the body is live in this world.
        unsafe { BodyInterface_GetFriction(self.bodies(), self.id(body)) }
    }

    /// Sets the friction coefficient, zero or more. By default, contacts use the geometric mean of
    /// both bodies.
    pub fn set_friction(&mut self, body: &BodyId, friction: f32) -> Result<(), Error> {
        // The default combination takes the square root of the product of both frictions.
        check_material(friction)?;
        // SAFETY: `id` panics unless the body is live in this world.
        unsafe { BodyInterface_SetFriction(self.bodies_mut(), self.id(body), friction) }
        Ok(())
    }

    /// The body's restitution, or bounciness.
    pub fn restitution(&self, body: &BodyId) -> f32 {
        // SAFETY: `id` panics unless the body is live in this world.
        unsafe { BodyInterface_GetRestitution(self.bodies(), self.id(body)) }
    }

    /// Sets the restitution, from zero for no bounce to one for a full bounce. By default, contacts
    /// use the larger value.
    pub fn set_restitution(&mut self, body: &BodyId, restitution: f32) -> Result<(), Error> {
        check_material(restitution)?;
        // SAFETY: `id` panics unless the body is live in this world.
        unsafe { BodyInterface_SetRestitution(self.bodies_mut(), self.id(body), restitution) }
        Ok(())
    }
}
