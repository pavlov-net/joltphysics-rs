//! Raw collectors and listeners through the C++ bridge.

use jolt::{Motion, World, sys::*};
use std::sync::atomic::{AtomicUsize, Ordering};

#[test]
fn collector_and_contact_listener_see_the_same_bodies() {
    unsafe extern "C" fn on_contact(
        data: *mut std::ffi::c_void,
        a: *const Body,
        b: *const Body,
        _: *const ContactManifold,
        _: *mut ContactSettings,
    ) {
        // SAFETY: Jolt passes live bodies and settings.
        unsafe {
            if Body_IsStatic(a) != Body_IsStatic(b) {
                (*data.cast::<AtomicUsize>()).fetch_add(1, Ordering::Relaxed);
            }
        }
    }

    let calls = AtomicUsize::new(0);
    let mut world = World::new();
    let floor = world
        .add_box([0.0, -0.5, 0.0], [5.0, 0.5, 5.0], Motion::Static)
        .unwrap();
    let ball = world
        .add_sphere([0.0, 2.0, 0.0], 0.5, Motion::Dynamic)
        .unwrap();
    // SAFETY: The world and the callback data outlive the listener.
    unsafe {
        #[cfg(jolt_double_precision)]
        let start = DVec3_new_f64_f64_f64(0., 3., 0.);
        #[cfg(not(jolt_double_precision))]
        let start = Vec3_new_f32_f32_f32(0., 3., 0.);
        let delta = Vec3_new_f32_f32_f32(0., -4., 0.);
        let ray = RRayCast_new_ray(start.as_ptr(), delta.as_ptr());
        let hits = AllHitCastRayCollector_new();
        let settings = RayCastSettings_new();
        let broad = BroadPhaseLayerFilter_new();
        let layer = ObjectLayerFilter_new();
        let body = BodyFilter_new();
        let shape = ShapeFilter_new();
        NarrowPhaseQuery_CastRay_RRayCast_RayCastSettings_CollisionCollector_RayCastResult_CollisionCollectorTraitsCastRay_BroadPhaseLayerFilter_ObjectLayerFilter_BodyFilter_ShapeFilter_const(
            PhysicsSystem_GetNarrowPhaseQuery(world.as_raw()),ray.as_ptr(),settings.as_ptr(),
            AllHitCastRayCollector_as_CastRayCollector(hits.as_ptr()),
            broad.as_ptr(),layer.as_ptr(),body.as_ptr(),shape.as_ptr()
        );
        assert_eq!(AllHitCastRayCollector_len(hits.as_ptr()), 2);
        AllHitCastRayCollector_Sort(hits.as_ptr());
        for (i, (expected, fraction)) in [(&ball, 0.125), (&floor, 0.75)].into_iter().enumerate() {
            let hit = RayCastResult_as_const_BroadPhaseCastResult(AllHitCastRayCollector_index(
                hits.as_ptr(),
                i,
            ));
            assert!(BodyID_eq(
                BroadPhaseCastResult_mBodyID_const(hit),
                expected.as_raw()
            ));
            assert_eq!(BroadPhaseCastResult_mFraction(hit), fraction);
        }

        let listener = ContactListener_from_callbacks(
            std::ptr::from_ref(&calls).cast_mut().cast(),
            &ContactListenerCallbacks {
                OnContactAdded: Some(on_contact),
                ..Default::default()
            },
        );
        PhysicsSystem_SetContactListener(world.as_raw(), listener.as_ptr());
        for _ in 0..80 {
            world.step(1.0 / 60.0).unwrap();
        }
        PhysicsSystem_SetContactListener(world.as_raw(), std::ptr::null_mut());
    }
    assert!(calls.load(Ordering::Relaxed) > 0);
}

#[cfg(jolt_double_precision)]
#[test]
fn world_and_shape_cast_preserve_submeter_offsets() {
    let x = 16_777_216.25;
    let world = World::new();
    #[cfg(feature = "glam")]
    let center = glam::DVec3::new(x, 0.0, 0.0);
    #[cfg(not(feature = "glam"))]
    let center = [x, 0.0, 0.0];
    let body = world.add_sphere(center, 1.0, Motion::Static).unwrap();
    assert_eq!(world.position(&body), center);
    // SAFETY: `World::new` initialized Jolt, and each object outlives its use here.
    unsafe {
        let sphere = SphereShape_new_f32_PhysicsMaterial(1.0, std::ptr::null());
        let shape = ConvexShape_as_Shape(SphereShape_as_ConvexShape(sphere.as_ptr()));
        let identity = DMat44_sIdentity();
        let offset = DVec3_new_f64_f64_f64(x, 0., 0.);
        let translation = DMat44_sTranslation(offset.as_ptr());
        let one = Vec3_sReplicate(1.);
        let direction = Vec3_sAxisX();
        let cast = RShapeCast_new_cast(shape, one.as_ptr(), identity.as_ptr(), direction.as_ptr());
        let shifted = RShapeCast_PostTransformed(cast.as_ptr(), translation.as_ptr());
        let point = RShapeCast_GetPointOnRay(shifted.as_ptr(), 0.5);
        assert_eq!(DVec3_GetX(point.as_ptr()), x + 0.5);
    }
}
