//! Raw callback bindings.

use jolt::{Contact, ContactListener, ContactSettings, Error, Motion, ObjectLayer, World, sys::*};
use std::{ffi::c_void, ptr, sync::Mutex};

#[test]
fn material_callbacks_keep_distinct_targets_and_restore_native_combination() -> Result<(), Error> {
    unsafe extern "C" fn combine(
        data: *mut c_void,
        a: *const Body,
        _: u32,
        b: *const Body,
        _: u32,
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

#[test]
fn callbacks_use_plain_vectors_and_layers() -> Result<(), Error> {
    unsafe extern "C" fn swap(
        _: *mut c_void,
        _: *const CharacterVirtual,
        _: *const Body,
        linear: *mut [f32; 3],
        angular: *mut [f32; 3],
    ) {
        // SAFETY: Jolt lends both vectors.
        unsafe { ptr::swap(linear, angular) }
    }
    unsafe extern "C" fn trees(_: *mut c_void) -> u32 {
        4
    }
    unsafe extern "C" fn tree(_: *mut c_void, layer: ObjectLayer) -> u8 {
        layer as u8 + 1
    }

    let mut world = World::new();
    let body = world.add_sphere([0.; 3], 0.5, Motion::Dynamic)?;
    let (mut linear, mut angular) = ([1., 2., 3.], [4., 5., 6.]);
    // SAFETY: The body and both vectors outlive the calls. The callbacks don't use the character or
    // their user data.
    unsafe {
        let listener = CharacterContactListener_from_callbacks(
            ptr::null_mut(),
            &CharacterContactListenerCallbacks {
                OnAdjustBodyVelocity: Some(swap),
                ..Default::default()
            },
        );
        CharacterContactListener_OnAdjustBodyVelocity(
            listener.as_ptr(),
            ptr::null(),
            BodyLockInterface_TryGetBody(
                BodyLockInterfaceNoLock_as_const_BodyLockInterface(
                    PhysicsSystem_GetBodyLockInterfaceNoLock(world.as_raw()),
                ),
                body.bits(),
            ),
            &raw mut linear,
            &raw mut angular,
        );
        let layers = BroadPhaseLayerInterface_from_callbacks(
            ptr::null_mut(),
            &BroadPhaseLayerInterfaceCallbacks {
                GetNumBroadPhaseLayers: trees,
                GetBroadPhaseLayer: tree,
            },
        );
        assert_eq!(
            BroadPhaseLayerInterface_GetBroadPhaseLayer(layers.as_ptr(), 2),
            3
        );
    }
    assert_eq!((linear, angular), ([4., 5., 6.], [1., 2., 3.]));
    world.step(1. / 60.)
}
