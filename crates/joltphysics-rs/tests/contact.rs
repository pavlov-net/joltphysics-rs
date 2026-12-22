//! Contact listeners.

use jolt::{
    Contact, ContactCandidate, ContactListener, ContactSettings, ContactValidation, Error, Motion,
    RemovedContact, Workers, World, WorldSettings, sys,
};
use std::{
    panic::{AssertUnwindSafe, catch_unwind},
    sync::{
        Mutex,
        atomic::{AtomicBool, Ordering},
    },
};

#[test]
fn sensor_contact_tracks_a_manifold_across_steps() -> Result<(), Error> {
    struct Trace {
        ball: u32,
        floor: u32,
        validated: AtomicBool,
        events: Mutex<Vec<(&'static str, RemovedContact)>>,
    }

    fn key(c: &Contact<'_>) -> RemovedContact {
        RemovedContact {
            body1: c.body1,
            body2: c.body2,
            sub_shape1: c.sub_shape1,
            sub_shape2: c.sub_shape2,
        }
    }

    impl ContactListener for Trace {
        fn validate(&self, candidate: &ContactCandidate) -> ContactValidation {
            assert_eq!((candidate.body1, candidate.body2), (self.ball, self.floor));
            self.validated.store(true, Ordering::Relaxed);
            ContactValidation::AcceptPair
        }

        fn added(&self, contact: &Contact<'_>, settings: &mut ContactSettings<'_>) {
            assert!(contact.penetration_depth > 0.);
            assert_eq!(contact.body1, self.floor.min(self.ball));
            assert_eq!(contact.body2, self.floor.max(self.ball));
            let (a, b) = contact.points().next().unwrap();
            assert!((a[1] - b[1]) * jolt::Real::from(contact.normal[1]) > 0.);
            settings.make_sensor();
            self.events.lock().unwrap().push(("added", key(contact)));
        }

        fn persisted(&self, contact: &Contact<'_>, settings: &mut ContactSettings<'_>) {
            settings.make_sensor();
            self.events
                .lock()
                .unwrap()
                .push(("persisted", key(contact)));
        }

        fn removed(&self, contact: RemovedContact) {
            self.events.lock().unwrap().push(("removed", contact));
        }
    }

    let mut world = World::with_settings(WorldSettings {
        workers: Workers::Threads(1),
        ..Default::default()
    })?;
    let floor = world.add_box([0., -0.5, 0.], [2., 0.5, 2.], Motion::Static)?;
    let ball = world.add_sphere([0., 0.4, 0.], 0.5, Motion::Dynamic)?;
    let trace = Trace {
        ball: ball.bits(),
        floor: floor.bits(),
        validated: AtomicBool::new(false),
        events: Mutex::default(),
    };
    world.step_with_contacts(1. / 60., 1, &trace)?;
    world.step_with_contacts(1. / 60., 1, &trace)?;
    assert!(world.linear_velocity(&ball)[1] < 0.);
    world.set_position(&ball, [0., 3., 0.])?;
    world.step_with_contacts(1. / 60., 1, &trace)?;
    assert!(trace.validated.into_inner());
    let events = trace.events.into_inner().unwrap();
    let id = events[0].1;
    assert_eq!(events, [("added", id), ("persisted", id), ("removed", id)]);
    Ok(())
}

#[test]
fn callback_panic_resumes_after_restoring_the_previous_listener() -> Result<(), Error> {
    struct Fails;
    impl ContactListener for Fails {
        fn added(&self, _: &Contact<'_>, _: &mut ContactSettings<'_>) {
            panic!("inside listener");
        }
    }

    let mut world = World::new();
    world.add_sphere([0.; 3], 1., Motion::Static)?;
    world.add_sphere([0., 1.5, 0.], 1., Motion::Dynamic)?;
    // SAFETY: The base listener needs no arguments.
    let previous = unsafe { sys::ContactListener_new() };
    // SAFETY: The listener outlives its registration.
    unsafe { sys::PhysicsSystem_SetContactListener(world.as_raw(), previous.as_ptr()) }
    let result = catch_unwind(AssertUnwindSafe(|| {
        world.step_with_contacts(1. / 60., 1, &Fails)
    }));
    // SAFETY: The system lives as long as the world.
    let restored = unsafe { sys::PhysicsSystem_GetContactListener(world.as_raw()) };
    // SAFETY: As above.
    assert!(unsafe {
        sys::PhysicsSettings_mUseBodyPairContactCache(sys::PhysicsSystem_GetPhysicsSettings(
            world.as_raw(),
        ))
    });
    // SAFETY: No step is running.
    unsafe { sys::PhysicsSystem_SetContactListener(world.as_raw(), std::ptr::null_mut()) }
    assert_eq!(restored, previous.as_ptr());
    assert_eq!(
        result.unwrap_err().downcast_ref::<&str>(),
        Some(&"inside listener")
    );
    world.step(1. / 60.)
}

#[test]
fn validation_is_scoped_to_the_listener_even_for_stationary_pairs() -> Result<(), Error> {
    struct Reject(ContactValidation, AtomicBool);
    impl ContactListener for Reject {
        fn validate(&self, _: &ContactCandidate) -> ContactValidation {
            self.0
        }

        fn removed(&self, _: RemovedContact) {
            self.1.store(true, Ordering::Relaxed);
        }
    }

    let mut world = World::new();
    world.set_gravity([0.; 3])?;
    let sensor = world.add_sphere([0.; 3], 1., Motion::Static)?;
    world.set_sensor(&sensor, true)?;
    let ball = world.add_sphere([0., 1.5, 0.], 1., Motion::Dynamic)?;
    let dt = 1. / 60.;
    world.step(dt)?;
    assert!(world.were_in_contact(&sensor, &ball));
    for decision in [
        ContactValidation::RejectPair,
        ContactValidation::RejectContact,
    ] {
        let reject = Reject(decision, AtomicBool::new(false));
        world.step_with_contacts(dt, 1, &reject)?;
        assert!(reject.1.into_inner());
        assert!(!world.were_in_contact(&sensor, &ball));
        world.step(dt)?;
        assert!(world.were_in_contact(&sensor, &ball));
    }
    Ok(())
}

#[test]
fn callbacks_can_move_and_step_a_different_world() -> Result<(), Error> {
    struct Other {
        world: Mutex<World>,
        body: jolt::BodyId,
        removed: AtomicBool,
    }

    impl ContactListener for Other {
        fn added(&self, _: &Contact<'_>, _: &mut ContactSettings<'_>) {
            let mut other = self.world.lock().unwrap();
            other
                .set_pose(
                    &self.body,
                    [2., 1., 0.],
                    [0., 0., 0., 1.],
                    jolt::Activation::Activate,
                )
                .unwrap();
            other.step(1. / 60.).unwrap();
        }

        fn removed(&self, _: RemovedContact) {
            let position = self.world.lock().unwrap().position(&self.body);
            assert_eq!(position[0], 2.);
            assert!(position[1] < 1.);
            self.removed.store(true, Ordering::Relaxed);
        }
    }

    let other = World::new();
    let body = other.add_sphere([0.; 3], 0.5, Motion::Dynamic)?;
    let listener = Other {
        world: Mutex::new(other),
        body,
        removed: AtomicBool::new(false),
    };
    let mut world = World::new();
    world.add_sphere([0.; 3], 1., Motion::Static)?;
    let ball = world.add_sphere([0., 1.95, 0.], 1., Motion::Dynamic)?;
    world.step_with_contacts(1. / 60., 1, &listener)?;
    world.set_position(&ball, [0., 5., 0.])?;
    world.step_with_contacts(1. / 60., 1, &listener)?;
    assert!(listener.removed.into_inner());
    Ok(())
}

#[test]
fn listeners_without_validation_still_track_cached_contacts() -> Result<(), Error> {
    #[derive(Default)]
    struct Events(Mutex<Vec<&'static str>>);
    impl ContactListener for Events {
        fn validate(&self, _: &ContactCandidate) -> ContactValidation {
            unreachable!("validation is disabled")
        }

        fn validates(&self) -> bool {
            false
        }

        fn added(&self, _: &Contact<'_>, _: &mut ContactSettings<'_>) {
            self.0.lock().unwrap().push("added");
        }

        fn persisted(&self, contact: &Contact<'_>, settings: &mut ContactSettings<'_>) {
            assert!(contact.points().len() > 0);
            settings.set_friction(0.5).unwrap();
            self.0.lock().unwrap().push("persisted");
        }

        fn removed(&self, _: RemovedContact) {
            self.0.lock().unwrap().push("removed");
        }
    }

    let mut world = World::new();
    world.add_box([0., -0.5, 0.], [2., 0.5, 2.], Motion::Static)?;
    let block = world.add_box([0., 0.5, 0.], [0.5; 3], Motion::Dynamic)?;
    let events = Events::default();
    for _ in 0..3 {
        world.step_with_contacts(1. / 60., 1, &events)?;
    }
    world.set_position(&block, [0., 5., 0.])?;
    world.step_with_contacts(1. / 60., 1, &events)?;
    assert_eq!(
        events.0.into_inner().unwrap(),
        ["added", "persisted", "persisted", "removed"]
    );
    Ok(())
}
