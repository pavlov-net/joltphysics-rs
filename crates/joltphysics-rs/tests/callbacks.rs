//! Raw callback bindings.

use jolt::{Contact, ContactListener, ContactSettings, Error, Motion, World, sys::*};
use std::{ffi::c_void, ptr, sync::Mutex};

#[test]
fn material_callbacks_keep_distinct_targets_and_restore_native_combination() -> Result<(), Error> {
    unsafe extern "C" fn combine(
        data: *mut c_void,
        a: *const Body,
        _: *const SubShapeID,
        b: *const Body,
        _: *const SubShapeID,
    ) -> f32 {
        // SAFETY: The data is one of `weights`, and Jolt passes live bodies.
        unsafe { *data.cast::<f32>() * (Body_GetFriction(a) + Body_GetFriction(b)) }
    }

    #[derive(Default)]
    struct Samples(Mutex<Vec<f32>>);
    impl ContactListener for Samples {
        fn added(&self, _: &Contact<'_>, settings: &mut ContactSettings<'_>) {
            self.0.lock().unwrap().push(settings.friction());
            settings.make_sensor();
        }

        fn persisted(&self, contact: &Contact<'_>, settings: &mut ContactSettings<'_>) {
            self.added(contact, settings);
        }
    }

    jolt::initialize();
    let weights = [1.0_f32, 0.5];
    // SAFETY: `weights` outlives every binding.
    let bind = |i: usize| unsafe {
        ContactConstraintManager_CombineFunction_from_callback(
            ptr::from_ref(&weights[i]).cast_mut().cast(),
            combine,
        )
    };
    let mut handles: Vec<_> = (0..ContactConstraintManager_CombineFunction_CAPACITY)
        .map(|_| bind(0).unwrap())
        .collect();
    assert!(bind(1).is_none());
    drop(handles.pop().unwrap());
    handles.push(bind(1).unwrap());

    let mut world = World::new();
    world.set_gravity([0.; 3])?;
    let floor = world.add_box([0., -0.5, 0.], [3., 0.5, 3.], Motion::Static)?;
    let ball = world.add_sphere([0., 0.4, 0.], 0.5, Motion::Dynamic)?;
    world.set_friction(&floor, 0.125)?;
    world.set_friction(&ball, 0.5)?;
    let samples = Samples::default();
    // SAFETY: The system lives as long as the world.
    let previous = unsafe { PhysicsSystem_GetCombineFriction(world.as_raw()) };
    for binding in [&handles[0], handles.last().unwrap(), &previous] {
        // SAFETY: The binding outlives its use by the world.
        unsafe { PhysicsSystem_SetCombineFriction(world.as_raw(), binding.as_ptr()) }
        world.step_with_contacts(1. / 60., 1, &samples)?;
    }
    // Jolt combines these frictions by geometric mean after restoration.
    assert_eq!(samples.0.into_inner().unwrap(), [0.625, 0.3125, 0.25]);
    Ok(())
}
