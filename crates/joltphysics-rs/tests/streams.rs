//! Serialization through raw streams.

use jolt::{BodySettings, Motion, Shape, World, initialize, sys::*};

#[test]
fn object_streams_detect_format_and_retain_the_deserialized_settings() {
    initialize();
    // SAFETY: Jolt is initialized, and each object outlives its use here.
    unsafe {
        for format in [
            ObjectStream_EStreamType::Text,
            ObjectStream_EStreamType::Binary,
        ] {
            let bytes = {
                let settings = SphereShapeSettings_new();
                SphereShapeSettings_set_mRadius(settings.as_ptr(), 3.25);
                let output = OutputStream_new();
                assert!(ObjectStreamOut_sWriteObject_SphereShapeSettings(
                    OutputStream_as_ostream(output.as_ptr()),
                    format,
                    settings.as_ptr(),
                ));
                output.snapshot()
            };
            let stream = || Owned::<InputStream>::from_bytes(bytes.as_bytes());
            let wrong_type = stream();
            assert!(
                ObjectStreamIn_sReadObject_BoxShapeSettings(InputStream_as_istream(
                    wrong_type.as_ptr(),
                ))
                .is_none()
            );
            let polymorphic = stream();
            let base = ObjectStreamIn_sReadObject_ShapeSettings(InputStream_as_istream(
                polymorphic.as_ptr(),
            ))
            .unwrap();
            assert_eq!(ShapeSettings_GetRefCount(base.as_ptr()), 1);
            let input = stream();
            drop(bytes);
            let settings = ObjectStreamIn_sReadObject_SphereShapeSettings(InputStream_as_istream(
                input.as_ptr(),
            ))
            .unwrap();
            drop(input);
            assert_eq!(SphereShapeSettings_mRadius(settings.as_ptr()), 3.25);
        }
    }
}

#[test]
fn nonvirtual_object_stream_roots_require_the_concrete_type() {
    initialize();
    // SAFETY: Jolt is initialized, and each object outlives its use here.
    unsafe {
        for format in [
            ObjectStream_EStreamType::Text,
            ObjectStream_EStreamType::Binary,
        ] {
            let part = RagdollSettings_Part_new();
            let output = OutputStream_new();
            assert!(ObjectStreamOut_sWriteObject_RagdollSettings_Part(
                OutputStream_as_ostream(output.as_ptr()),
                format,
                part.as_ptr(),
            ));
            let bytes = output.snapshot();
            let input = Owned::<InputStream>::from_bytes(bytes.as_bytes());
            assert!(
                ObjectStreamIn_sReadObject_BodyCreationSettings(InputStream_as_istream(
                    input.as_ptr()
                ))
                .is_none()
            );
            let input = Owned::<InputStream>::from_bytes(bytes.as_bytes());
            let _part = ObjectStreamIn_sReadObject_RagdollSettings_Part(InputStream_as_istream(
                input.as_ptr(),
            ))
            .unwrap();
        }
    }
}

#[test]
fn physics_scene_binary_round_trip_preserves_shared_shapes_and_filters() {
    let mut world = World::new();
    {
        let shape = Shape::sphere(1.25).unwrap();
        let filter = jolt::GroupFilter::new(3, &[(0, 1), (0, 2)]).unwrap();
        for (member, friction) in [(0, 0.125), (1, 0.5), (2, 0.75)] {
            let mut settings = BodySettings::new([0.; 3], Motion::Dynamic);
            settings.friction = friction;
            let body = world.add_body(&shape, settings).unwrap();
            let group = jolt::CollisionGroup {
                filter: filter.clone(),
                group: 0,
                member,
            };
            world.set_collision_group(&body, Some(&group)).unwrap();
        }
        filter.set_collides(0, 2, true).unwrap();
    }
    // SAFETY: Jolt is initialized, and each object outlives its use here.
    unsafe {
        let bytes = {
            let scene = PhysicsScene_new();
            PhysicsScene_FromPhysicsSystem(scene.as_ptr(), world.as_raw());
            let output = OutputStream_new();
            let writer = StreamOutWrapper_new(OutputStream_as_ostream(output.as_ptr()));
            PhysicsScene_SaveBinaryState(
                scene.as_ptr(),
                StreamOutWrapper_as_StreamOut(writer.as_ptr()),
                true,
                true,
            );
            assert!(!StreamOutWrapper_IsFailed(writer.as_ptr()));
            drop(writer);
            output.snapshot()
        };
        let input = Owned::<InputStream>::from_bytes(bytes.as_bytes());
        let reader = StreamInWrapper_new(InputStream_as_istream(input.as_ptr()));
        let result =
            PhysicsScene_sRestoreFromBinaryState(StreamInWrapper_as_StreamIn(reader.as_ptr()));
        assert!(Result_Ref_PhysicsScene_IsValid(result.as_ptr()));
        let scene = Result_Ref_PhysicsScene_Get(result.as_ptr());
        assert_eq!(PhysicsScene_GetNumBodies(scene), 3);
        let bodies = PhysicsScene_GetBodies_const(scene);
        let bodies = [0, 1, 2].map(|i| Array_BodyCreationSettings_index_const(bodies, i));
        let frictions = bodies.map(|body| BodyCreationSettings_mFriction(body));
        assert_eq!(frictions, [0.125, 0.5, 0.75]);
        let shapes = bodies.map(|body| BodyCreationSettings_GetShape(body));
        assert!(!shapes[0].is_null());
        assert_eq!(shapes, [shapes[0]; 3]);
        let [a, b, c] = bodies.map(|body| BodyCreationSettings_mCollisionGroup_const(body));
        assert!(!CollisionGroup_CanCollide(a, b));
        assert!(CollisionGroup_CanCollide(a, c));
    }
}
