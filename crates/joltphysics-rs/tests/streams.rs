//! Serialization through raw streams.

use jolt::{initialize, sys::*};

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
fn physics_scene_binary_round_trip_preserves_shared_shapes() {
    initialize();
    // SAFETY: Jolt is initialized, and each object outlives its use here.
    unsafe {
        let bytes = {
            let shape = jolt::Shape::sphere(1.25).unwrap();
            let scene = PhysicsScene_new();
            let settings = BodyCreationSettings_new();
            BodyCreationSettings_SetShape(settings.as_ptr(), shape.as_raw());
            for friction in [0.125, 0.75] {
                BodyCreationSettings_set_mFriction(settings.as_ptr(), friction);
                PhysicsScene_AddBody(scene.as_ptr(), settings.as_ptr());
            }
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
        let scene = Ref_PhysicsScene_GetPtr(Result_Ref_PhysicsScene_Get(result.as_ptr()));
        assert_eq!(PhysicsScene_GetNumBodies(scene), 2);
        let bodies = PhysicsScene_GetBodies_const(scene);
        let first = Array_BodyCreationSettings_index_const(bodies, 0);
        let second = Array_BodyCreationSettings_index_const(bodies, 1);
        assert_eq!(BodyCreationSettings_mFriction(first), 0.125);
        assert_eq!(BodyCreationSettings_mFriction(second), 0.75);
        let shape = BodyCreationSettings_GetShape(first);
        assert!(!shape.is_null());
        assert_eq!(shape, BodyCreationSettings_GetShape(second));
    }
}
