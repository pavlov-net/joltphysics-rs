use crate::{
    Error, Position, Real, Vector, World,
    callbacks::Panics,
    math::{nonnegative, read, to_position, to_vector},
    shape, sys,
    world::{Recheck, check_material, checked_vector},
};
use std::{
    ffi::c_void,
    ptr,
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
};

/// Controls whether Jolt accepts the candidate and checks more contacts for this pair.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ContactValidation {
    /// Accept this contact and all others for this pair.
    AcceptPair,
    /// Accept this contact and keep checking others for this pair.
    AcceptContact,
    /// Reject this contact and keep checking others for this pair.
    RejectContact,
    /// Reject this contact and all others for this pair.
    RejectPair,
}

/// A candidate before Jolt builds a manifold. The more mobile body is first.
/// Points are relative to `base_offset` and the penetration axis can be non-unit.
#[derive(Clone, Copy, Debug)]
#[non_exhaustive]
pub struct ContactCandidate {
    /// Bits of the first body's ID.
    pub body1: u32,
    /// Bits of the second body's ID.
    pub body2: u32,
    /// User data of the first body.
    pub user_data1: u64,
    /// User data of the second body.
    pub user_data2: u64,
    /// The part of the first body's shape that is in contact.
    pub sub_shape1: u32,
    /// The part of the second body's shape that is in contact.
    pub sub_shape2: u32,
    /// World position that the contact points are relative to.
    pub base_offset: Position,
    /// Contact point on the first body.
    pub point_on1: Vector,
    /// Contact point on the second body.
    pub point_on2: Vector,
    /// Direction to move the second body out of the first.
    pub penetration_axis: Vector,
    /// Meters of overlap. Negative for separated shapes.
    pub penetration_depth: f32,
}

/// A contact manifold borrowed for the duration of a listener callback.
/// Body IDs are ordered by Jolt. The normal points along the direction to move
/// body 2 to resolve penetration. Negative depth means separation.
pub struct Contact<'a> {
    /// Bits of the first body's ID.
    pub body1: u32,
    /// Bits of the second body's ID.
    pub body2: u32,
    /// User data of the first body.
    pub user_data1: u64,
    /// User data of the second body.
    pub user_data2: u64,
    /// The part of the first body's shape that is in contact.
    pub sub_shape1: u32,
    /// The part of the second body's shape that is in contact.
    pub sub_shape2: u32,
    /// World-space unit normal.
    pub normal: Vector,
    /// Meters of overlap.
    pub penetration_depth: f32,
    bodies: [*const sys::Body; 2],
    manifold: &'a sys::ContactManifold,
}

impl Contact<'_> {
    /// The materials that touch, on the first and second bodies. None for shapes without one. Turn
    /// off [`crate::BodySettings::merge_contacts`] to get a contact for each material.
    pub fn materials(&self) -> [Option<u32>; 2] {
        let [a, b] = self.bodies;
        // SAFETY: Jolt keeps the bodies alive during the callback, and found these sub-shapes.
        unsafe {
            [
                shape::material(sys::Body_GetShape(a), self.sub_shape1),
                shape::material(sys::Body_GetShape(b), self.sub_shape2),
            ]
        }
    }

    /// The compound parts that touch, on the first and second bodies. See [`World::part`]. Turn off
    /// [`crate::BodySettings::merge_contacts`] to get a contact for each part.
    pub fn parts(&self) -> [Option<u32>; 2] {
        let [a, b] = self.bodies;
        // SAFETY: Jolt keeps the bodies alive during the callback.
        unsafe {
            [
                shape::part(sys::Body_GetShape(a), self.sub_shape1),
                shape::part(sys::Body_GetShape(b), self.sub_shape2),
            ]
        }
    }

    /// Yields corresponding world-space points on the first and second bodies.
    pub fn points(&self) -> impl ExactSizeIterator<Item = (Position, Position)> + '_ {
        let manifold = self.manifold;
        // SAFETY: Jolt keeps the manifold alive during the callback, and `i` is below its point
        // count.
        unsafe {
            let len = sys::StaticArray_Vec3_64_len(
                sys::ContactManifold_mRelativeContactPointsOn1_const(manifold),
            );
            (0..len).map(move |i| {
                let i = i as u32;
                let a = read(|p| {
                    sys::ContactManifold_GetWorldSpaceContactPointOn1_into(manifold, i, p);
                });
                let b = read(|p| {
                    sys::ContactManifold_GetWorldSpaceContactPointOn2_into(manifold, i, p);
                });
                (to_position(a), to_position(b))
            })
        }
    }
}

/// IDs from a previous step. Either body may already have been destroyed.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct RemovedContact {
    /// Bits of the first body's ID.
    pub body1: u32,
    /// Bits of the second body's ID.
    pub body2: u32,
    /// The part of the first body's shape that was in contact.
    pub sub_shape1: u32,
    /// The part of the second body's shape that was in contact.
    pub sub_shape2: u32,
}

/// Changes apply to this contact in the current collision step.
pub struct ContactSettings<'a>(&'a mut sys::ContactSettings);

impl ContactSettings<'_> {
    /// The friction combined from both bodies.
    pub fn friction(&self) -> f32 {
        // SAFETY: Jolt lends these settings to the callback exclusively.
        unsafe { sys::ContactSettings_mCombinedFriction(self.0) }
    }

    /// Overrides the combined friction, zero or more.
    pub fn set_friction(&mut self, value: f32) -> Result<(), Error> {
        check_material(value)?;
        // SAFETY: Jolt lends these settings to the callback exclusively.
        unsafe { sys::ContactSettings_set_mCombinedFriction(self.0, value) }
        Ok(())
    }

    /// The restitution combined from both bodies.
    pub fn restitution(&self) -> f32 {
        // SAFETY: Jolt lends these settings to the callback exclusively.
        unsafe { sys::ContactSettings_mCombinedRestitution(self.0) }
    }

    /// Overrides the combined restitution, zero or more.
    pub fn set_restitution(&mut self, value: f32) -> Result<(), Error> {
        check_material(value)?;
        // SAFETY: Jolt lends these settings to the callback exclusively.
        unsafe { sys::ContactSettings_set_mCombinedRestitution(self.0, value) }
        Ok(())
    }

    /// Whether this contact is reported without a collision response.
    pub fn is_sensor(&self) -> bool {
        // SAFETY: Jolt lends these settings to the callback exclusively.
        unsafe { sys::ContactSettings_mIsSensor(self.0) }
    }

    /// Suppresses collision response. Jolt forbids turning an existing sensor into a solid contact.
    pub fn make_sensor(&mut self) {
        // SAFETY: Jolt lends these settings to the callback exclusively.
        unsafe { sys::ContactSettings_set_mIsSensor(self.0, true) }
    }

    /// Sets inverse mass and inverse inertia multipliers in body order. Zero means infinite mass or inertia.
    pub fn set_inverse_scales(&mut self, mass: [f32; 2], inertia: [f32; 2]) -> Result<(), Error> {
        if !mass.into_iter().chain(inertia).all(nonnegative) {
            return Err(Error::InvalidValue);
        }
        // SAFETY: Jolt lends these settings to the callback exclusively.
        unsafe {
            sys::ContactSettings_set_mInvMassScale1(self.0, mass[0]);
            sys::ContactSettings_set_mInvMassScale2(self.0, mass[1]);
            sys::ContactSettings_set_mInvInertiaScale1(self.0, inertia[0]);
            sys::ContactSettings_set_mInvInertiaScale2(self.0, inertia[1]);
        }
        Ok(())
    }

    /// World-space surface velocity of body 2 relative to body 1.
    /// Angular velocity is relative to body 1's center of mass.
    pub fn set_surface_velocity(
        &mut self,
        linear: impl Into<[f32; 3]>,
        angular: impl Into<[f32; 3]>,
    ) -> Result<(), Error> {
        let linear = checked_vector(linear)?;
        let angular = checked_vector(angular)?;
        // SAFETY: Jolt lends these settings to the callback exclusively.
        unsafe {
            sys::ContactSettings_set_mRelativeLinearSurfaceVelocity(self.0, &raw const linear);
            sys::ContactSettings_set_mRelativeAngularSurfaceVelocity(self.0, &raw const angular);
        }
        Ok(())
    }
}

/// Rigid-body contact callbacks can run concurrently on Jolt worker threads.
/// Bodies are locked, so do not re-enter the updating world. Other worlds
/// can be accessed independently.
/// IDs correspond to [`crate::BodyId::bits`] and can be reused after removals.
pub trait ContactListener: Sync {
    /// Jolt checks candidates again on each collision step, including previously rejected pairs.
    fn validate(&self, _candidate: &ContactCandidate) -> ContactValidation {
        ContactValidation::AcceptPair
    }

    /// Return false if you don't override [`Self::validate`]. Jolt can then reuse the
    /// contacts of pairs that have barely moved, which makes resting contacts much cheaper.
    /// Reused contacts still reach [`Self::persisted`], with an estimated penetration depth.
    /// Jolt reads this once per update.
    fn validates(&self) -> bool {
        true
    }

    /// Two shapes started touching during this step.
    fn added(&self, _contact: &Contact<'_>, _settings: &mut ContactSettings<'_>) {}
    /// Two shapes that touched in the previous step still do.
    fn persisted(&self, _contact: &Contact<'_>, _settings: &mut ContactSettings<'_>) {}
    /// Two shapes no longer touch, or one of their bodies was removed or fell asleep.
    fn removed(&self, _contact: RemovedContact) {}
}

struct Callbacks<'a> {
    listener: &'a dyn ContactListener,
    rejected: AtomicBool,
    panics: Arc<Panics>,
}

unsafe fn invoke<T>(data: *mut c_void, f: impl FnOnce(&Callbacks<'_>) -> T) -> Option<T> {
    // SAFETY: The caller passes on the pointer registered by `step_with_contacts`, whose callbacks
    // outlive the step. Threads share it by reference.
    let state = unsafe { &*data.cast::<Callbacks<'_>>() };
    // SAFETY: The step holds an exclusive borrow of this world for the entire callback.
    unsafe { state.panics.catch_contact(|| f(state)) }
}

unsafe extern "C" fn validate(
    data: *mut c_void,
    a: *const sys::Body,
    b: *const sys::Body,
    offset: *const [Real; 3],
    hit: *const sys::CollideShapeResult,
) -> sys::ValidateResult {
    // SAFETY: Jolt passes live, locked bodies, and a live offset and result.
    let decision = unsafe {
        invoke(data, |state| {
            let body1 = sys::Body_GetID(a);
            let hit = sys::CollideShapeResultData::read(hit);
            let decision = state.listener.validate(&ContactCandidate {
                body1,
                body2: sys::Body_GetID(b),
                user_data1: sys::Body_GetUserData(a),
                user_data2: sys::Body_GetUserData(b),
                sub_shape1: hit.mSubShapeID1,
                sub_shape2: hit.mSubShapeID2,
                base_offset: to_position(*offset),
                point_on1: to_vector(hit.mContactPointOn1),
                point_on2: to_vector(hit.mContactPointOn2),
                penetration_axis: to_vector(hit.mPenetrationAxis),
                penetration_depth: hit.mPenetrationDepth,
            });
            if matches!(
                decision,
                ContactValidation::RejectContact | ContactValidation::RejectPair
            ) {
                state.rejected.store(true, Ordering::Relaxed);
            }
            decision
        })
    };
    match decision.unwrap_or(ContactValidation::AcceptPair) {
        ContactValidation::AcceptPair => sys::ValidateResult::AcceptAllContactsForThisBodyPair,
        ContactValidation::AcceptContact => sys::ValidateResult::AcceptContact,
        ContactValidation::RejectContact => sys::ValidateResult::RejectContact,
        ContactValidation::RejectPair => sys::ValidateResult::RejectAllContactsForThisBodyPair,
    }
}

unsafe extern "C" fn manifold<const PERSISTED: bool>(
    data: *mut c_void,
    a: *const sys::Body,
    b: *const sys::Body,
    contact: *const sys::ContactManifold,
    settings: *mut sys::ContactSettings,
) {
    // SAFETY: Jolt passes live, locked bodies and a live manifold. It lends the settings
    // exclusively.
    unsafe {
        invoke(data, |state| {
            let data = sys::ContactManifoldData::read(contact);
            let contact = Contact {
                body1: sys::Body_GetID(a),
                body2: sys::Body_GetID(b),
                user_data1: sys::Body_GetUserData(a),
                user_data2: sys::Body_GetUserData(b),
                sub_shape1: data.mSubShapeID1,
                sub_shape2: data.mSubShapeID2,
                normal: to_vector(data.mWorldSpaceNormal),
                penetration_depth: data.mPenetrationDepth,
                bodies: [a, b],
                manifold: &*contact,
            };
            let mut settings = ContactSettings(&mut *settings);
            if PERSISTED {
                state.listener.persisted(&contact, &mut settings);
            } else {
                state.listener.added(&contact, &mut settings);
            }
        });
    }
}

unsafe extern "C" fn removed(data: *mut c_void, pair: *const sys::SubShapeIDPair) {
    // SAFETY: Jolt passes a live pair. Its bodies may be gone, so this reads only their IDs.
    unsafe {
        invoke(data, |state| {
            state.listener.removed(RemovedContact {
                body1: sys::SubShapeIDPair_GetBody1ID(pair),
                body2: sys::SubShapeIDPair_GetBody2ID(pair),
                sub_shape1: sys::SubShapeIDPair_GetSubShapeID1(pair),
                sub_shape2: sys::SubShapeIDPair_GetSubShapeID2(pair),
            });
        });
    }
}

struct Installed {
    system: *mut sys::PhysicsSystem,
    previous: *mut sys::ContactListener,
    _current: sys::Owned<sys::ContactListener>,
}

impl Drop for Installed {
    fn drop(&mut self) {
        // SAFETY: `step_with_contacts` drops this guard while it still borrows the world, after the
        // step ends.
        unsafe {
            sys::PhysicsSystem_SetContactListener(self.system, self.previous);
        }
    }
}

impl World {
    /// Installs a listener just for this update. A callback panic resumes on the calling
    /// thread after Jolt finishes the step and the previous listener has been restored.
    /// See [`Self::step_with_substeps`] for the limits on `seconds` and `steps`.
    pub fn step_with_contacts(
        &mut self,
        seconds: f32,
        steps: u16,
        listener: &dyn ContactListener,
    ) -> Result<(), Error> {
        let callbacks = Callbacks {
            listener,
            rejected: AtomicBool::new(false),
            panics: Arc::clone(&self.panics),
        };
        let validates = listener.validates();
        // SAFETY: Update joins all jobs before returning. The proxy and its borrowed state remain
        // alive until it is unregistered, including on the error path.
        let installed = unsafe {
            let current = sys::ContactListener_from_callbacks(
                ptr::from_ref(&callbacks).cast_mut().cast(),
                &sys::ContactListenerCallbacks {
                    OnContactValidate: if validates { Some(validate) } else { None },
                    OnContactAdded: Some(manifold::<false>),
                    OnContactPersisted: Some(manifold::<true>),
                    OnContactRemoved: Some(removed),
                },
            );
            let system = self.as_raw();
            let previous = sys::PhysicsSystem_GetContactListener(system);
            sys::PhysicsSystem_SetContactListener(system, current.as_ptr());
            Installed {
                system,
                previous,
                _current: current,
            }
        };
        // A cached pair bypasses validation. The separate manifold cache still tracks added,
        // persisted and removed contacts.
        if validates {
            self.recheck = Recheck::All;
        }
        let result = self.update(seconds, steps);
        drop(installed);
        // Jolt writes even rejected pairs to the next cache, so a step without a listener would
        // skip them.
        if callbacks.rejected.into_inner() {
            self.recheck = Recheck::All;
        }
        self.resume_panic();
        result
    }
}
