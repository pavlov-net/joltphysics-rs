//! Body properties, motion and forces.

mod common;

use common::run;
use jolt::{
    Activation, BodySettings, CompoundPart, Contact, ContactListener, ContactSettings, Error,
    Fluid, Inertia, Motion, MotionQuality, Real, RemovedContact, Shape, World, WorldSettings,
};

const IDENTITY: [f32; 4] = [0.0, 0.0, 0.0, 1.0];

#[test]
fn point_impulses_use_world_precision_and_wake_sleeping_bodies() -> Result<(), Error> {
    let mut world = World::new();
    let body = world.add_sphere([0.0; 3], 1.0, Motion::Dynamic)?;
    world.deactivate(&body);

    // At 2^24, rounding the point to f32 would erase the lever arm.
    let x: Real = if cfg!(jolt_double_precision) {
        16_777_216.0
    } else {
        8.0
    };
    let center = [x, 0.0, 0.0];
    let point = [x + 1.0, 0.0, 0.0];
    world.set_pose(&body, center, IDENTITY, Activation::DontActivate)?;
    world.set_pose_when_changed(&body, center, IDENTITY, Activation::Activate)?;
    assert!(!world.is_active(&body));

    world.add_impulse_at_point(&body, [0.0, 100.0, 0.0], point)?;
    assert!(world.is_active(&body));
    assert!(world.angular_velocity(&body)[2] > 0.0);
    let velocity = world.linear_velocity(&body)[1];
    assert!(velocity > 0.0);
    assert!(world.point_velocity(&body, point)?[1] > velocity);
    world.add_impulse(&body, [0.0, -100.0, 0.0])?;
    // Fused multiply-add can leave a rounding error.
    assert!(world.linear_velocity(&body)[1].abs() <= velocity * f32::EPSILON);
    assert!(world.point_velocity(&body, point)?[1] > 0.0);
    Ok(())
}

#[test]
fn temporary_static_motion_preserves_the_ability_to_update_mass() -> Result<(), Error> {
    let mut world = World::new();
    let body = world.add_sphere([0.0; 3], 1.0, Motion::Dynamic)?;
    let impulse = [100.0, 0.0, 0.0];
    world.add_impulse(&body, impulse)?;
    let initial_speed = world.linear_velocity(&body)[0];

    world.set_motion(&body, Motion::Static, Activation::DontActivate)?;
    assert!(!world.is_active(&body));
    assert!(matches!(
        world.move_kinematic(&body, [1.0; 3], IDENTITY, 1.0),
        Err(Error::InvalidMotion)
    ));
    world.set_shape(
        &body,
        &Shape::sphere(2.0).unwrap(),
        Activation::DontActivate,
    )?;
    world.set_motion(&body, Motion::Dynamic, Activation::Activate)?;
    world.add_impulse(&body, impulse)?;
    // Doubling the radius multiplies the mass by eight at fixed density.
    assert_eq!(world.linear_velocity(&body)[0] * 8.0, initial_speed);
    Ok(())
}

#[test]
fn wrapped_body_id_does_not_inherit_contacts_across_zero_duration_steps() -> Result<(), Error> {
    #[derive(Default)]
    struct Events(std::sync::Mutex<Vec<(&'static str, u32, u32)>>);
    impl ContactListener for Events {
        fn added(&self, contact: &Contact<'_>, _: &mut ContactSettings<'_>) {
            self.0
                .lock()
                .unwrap()
                .push(("added", contact.body1, contact.body2));
        }
        fn persisted(&self, contact: &Contact<'_>, _: &mut ContactSettings<'_>) {
            self.0
                .lock()
                .unwrap()
                .push(("persisted", contact.body1, contact.body2));
        }
        fn removed(&self, contact: RemovedContact) {
            self.0
                .lock()
                .unwrap()
                .push(("removed", contact.body1, contact.body2));
        }
    }
    let events = Events::default();
    let mut world = World::with_settings(WorldSettings {
        max_bodies: 2,
        ..Default::default()
    })?;
    let sphere = Shape::sphere(1.0).unwrap();
    let moving = world.add_body(
        &sphere,
        BodySettings::new([0.0, 1.95, 0.0], Motion::Dynamic),
    )?;
    let mut fixed = world.add_body(&sphere, BodySettings::new([0.0; 3], Motion::Static))?;
    world.step_with_contacts(1.0 / 60.0, 1, &events)?;
    assert!(world.were_in_contact(&moving, &fixed));

    let original = fixed.bits();
    for _ in 0..=u8::MAX {
        assert!(world.remove(&fixed));
        fixed = world.add_body(&sphere, BodySettings::new([0.0; 3], Motion::Static))?;
    }
    assert_ne!(fixed.bits(), original);
    assert!(world.body_id_from_bits(original).is_none());
    assert!(!world.were_in_contact(&moving, &fixed));
    world.step(0.0)?;
    assert!(!world.were_in_contact(&fixed, &moving));
    world.step_with_contacts(1.0 / 60.0, 1, &events)?;
    assert!(world.were_in_contact(&moving, &fixed));
    assert_eq!(
        events.0.into_inner().unwrap(),
        [
            ("added", moving.bits(), original),
            ("added", moving.bits(), fixed.bits()),
            ("removed", moving.bits(), original),
        ]
    );
    Ok(())
}

#[test]
fn linear_cast_requires_a_positive_inner_radius_when_sweeping() -> Result<(), Error> {
    let mut world = World::new();
    let sphere = Shape::sphere(1.0).unwrap();
    let sheet = Shape::convex_hull(&[
        [-1.0, 0.0, -1.0],
        [1.0, 0.0, -1.0],
        [1.0, 0.0, 1.0],
        [-1.0, 0.0, 1.0],
    ])
    .unwrap();
    // Child masses add, but the smallest child radius determines the sweep threshold.
    let compound = Shape::compound(&[
        CompoundPart::new(&sphere, [0.0; 3], IDENTITY),
        CompoundPart::new(&sheet, [0.0, 2.0, 0.0], IDENTITY),
    ])
    .unwrap();
    let mut settings = BodySettings::new([0.0; 3], Motion::Dynamic);
    settings.motion_quality = MotionQuality::LinearCast;
    assert!(matches!(
        world.add_body(&compound, settings),
        Err(Error::InvalidShape)
    ));
    let body = world.add_body(&compound, BodySettings::new([0.0; 3], Motion::Dynamic))?;
    assert!(matches!(
        world.set_motion_quality(&body, MotionQuality::LinearCast),
        Err(Error::InvalidShape)
    ));

    world.set_sensor(&body, true)?;
    world.set_motion_quality(&body, MotionQuality::LinearCast)?;
    assert!(matches!(
        world.set_sensor(&body, false),
        Err(Error::InvalidShape)
    ));
    world.set_shape(&body, &sphere, Activation::Activate)?;
    world.set_sensor(&body, false)?;
    assert!(matches!(
        world.set_shape(&body, &compound, Activation::Activate),
        Err(Error::InvalidShape)
    ));

    world.set_motion(&body, Motion::Static, Activation::DontActivate)?;
    world.set_shape(&body, &compound, Activation::DontActivate)?;
    assert!(matches!(
        world.set_motion(&body, Motion::Dynamic, Activation::Activate),
        Err(Error::InvalidShape)
    ));
    Ok(())
}

#[test]
fn toggling_a_sensor_rechecks_stationary_pairs() -> Result<(), Error> {
    let mut world = World::new();
    world.set_gravity([0.0; 3])?;
    // The gap is within Jolt's speculative contact distance.
    let fixed = world.add_sphere([0.0; 3], 1.0, Motion::Static)?;
    let moving = world.add_sphere([0.0, 2.01, 0.0], 1.0, Motion::Dynamic)?;
    for sensor in [false, true, false] {
        world.set_sensor(&fixed, sensor)?;
        world.step(1.0 / 60.0)?;
        assert_eq!(world.were_in_contact(&fixed, &moving), !sensor);
    }
    Ok(())
}

#[test]
fn pose_matches_the_separate_getters() -> Result<(), Error> {
    let world = World::new();
    let shape = Shape::cuboid([1.0; 3])
        .unwrap()
        .offset_center_of_mass([0.5, 0.0, 0.0])
        .unwrap();
    let body = world.add_body(&shape, BodySettings::new([1.0, 2.0, 3.0], Motion::Dynamic))?;
    let half = std::f32::consts::FRAC_1_SQRT_2;
    world.set_pose(
        &body,
        [4.0, 5.0, 6.0],
        [0.0, half, 0.0, half],
        Activation::Activate,
    )?;
    assert_eq!(
        world.pose(&body),
        (world.position(&body), world.rotation(&body))
    );
    Ok(())
}

#[test]
fn bodies_without_motion_properties_accept_sensor_changes() -> Result<(), Error> {
    let mut world = World::new();
    let body = world.add_sphere([0.0; 3], 1.0, Motion::Static)?;
    world.set_sensor(&body, true)?;
    assert!(world.is_sensor(&body));
    world.set_sensor(&body, false)?;
    assert!(!world.is_sensor(&body));
    assert!(matches!(
        world.set_motion(&body, Motion::Dynamic, Activation::Activate),
        Err(Error::InvalidMotion)
    ));
    Ok(())
}

#[test]
fn an_explicit_inertia_turns_with_its_principal_axes() -> Result<(), Error> {
    let mut world = World::new();
    let shape = Shape::cuboid([0.5; 3])?;
    let spin = |world: &mut World, settings, axis: usize| {
        let body = world.add_body(&shape, settings)?;
        let mut impulse = [0.; 3];
        impulse[axis] = 1.;
        world.add_angular_impulse(&body, impulse)?;
        world.add_impulse(&body, [1., 0., 0.])?;
        let speeds = (
            world.angular_velocity(&body)[axis],
            world.linear_velocity(&body)[0],
        );
        world.remove(&body);
        Ok::<_, Error>(speeds)
    };
    let close = |a: f32, b: f32| (a - b).abs() < 1e-4;

    let mut settings = BodySettings::new([0.; 3], Motion::Dynamic);
    settings.inertia = Some(Inertia::new([1., 2., 4.], IDENTITY));
    for (axis, speed) in [1., 0.5, 0.25].into_iter().enumerate() {
        let (angular, linear) = spin(&mut world, settings, axis)?;
        assert!(close(angular, speed), "{angular}");
        // The mass still comes from the shape, at 1000 kg per cubic meter.
        assert!(close(linear, 1e-3), "{linear}");
    }

    // A quarter turn around Z swaps the first two axes.
    let half = std::f32::consts::FRAC_1_SQRT_2;
    settings.inertia = Some(Inertia::new([1., 2., 4.], [0., 0., half, half]));
    settings.mass = Some(2.);
    for (axis, speed) in [0.5, 1., 0.25].into_iter().enumerate() {
        let (angular, linear) = spin(&mut world, settings, axis)?;
        assert!(close(angular, speed), "{angular}");
        assert!(close(linear, 0.5), "{linear}");
    }

    settings.inertia = Some(Inertia::new([1e-9; 3], IDENTITY));
    settings.max_angular_velocity = 1e10;
    let (angular, _) = spin(&mut world, settings, 0)?;
    assert!(close(angular * 1e-9, 1.), "{angular}");

    for moments in [[1., 0., 1.], [-1., 1., 1.], [f32::NAN, 1., 1.]] {
        settings.inertia = Some(Inertia::new(moments, IDENTITY));
        assert_eq!(
            world.add_body(&shape, settings),
            Err(Error::InvalidValue),
            "{moments:?}"
        );
    }
    Ok(())
}

#[test]
fn a_marble_turns_with_its_own_inertia() -> Result<(), Error> {
    let mut world = World::new();
    let marble = world.add_sphere([0.; 3], 0.01, Motion::Dynamic)?;
    let mass = world.mass(&marble)?;
    let inertia = 0.4 * mass * 0.01 * 0.01;
    world.add_angular_impulse(&marble, [2. * inertia, 0., 0.])?;
    let speed = world.angular_velocity(&marble)[0];
    assert!((speed - 2.).abs() < 1e-3, "{speed}");
    Ok(())
}

#[test]
fn a_mesh_moves_with_an_explicit_mass_and_inertia() -> Result<(), Error> {
    let mut world = World::new();
    let corners = [[-1., 0., -1.], [-1., 0., 1.], [1., 0., 1.], [1., 0., -1.]];
    let mesh = Shape::mesh(&corners, &[[0, 1, 2], [0, 2, 3]])?;
    let given = |motion| BodySettings {
        mass: Some(1.),
        inertia: Some(Inertia::new([1.; 3], IDENTITY)),
        ..BodySettings::new([0.; 3], motion)
    };
    let full = given(Motion::Dynamic);
    for partial in [
        BodySettings { mass: None, ..full },
        BodySettings {
            inertia: None,
            ..full
        },
    ] {
        assert_eq!(world.add_body(&mesh, partial), Err(Error::InvalidMotion));
    }

    // Sheets that pass through each other, one of which carries a ball along.
    world.add_body(&mesh, BodySettings::new([0.; 3], Motion::Static))?;
    let lift = world.add_body(&mesh, given(Motion::Kinematic))?;
    let ball = world.add_sphere([0., 0.25, 0.], 0.25, Motion::Dynamic)?;
    world.move_kinematic(&lift, [0., 1., 0.], IDENTITY, 1.)?;
    run(&mut world, 60)?;
    let above = world.position(&ball)[1] - world.position(&lift)[1];
    assert!((above - 0.25).abs() < 0.05, "{above}");

    let sheet = world.add_body(&mesh, given(Motion::Dynamic))?;
    world.step(0.5)?;
    assert!(world.linear_velocity(&sheet)[1] < -4.);
    let fluid = Fluid::default();
    let buoyancy = world.apply_buoyancy(&sheet, [0.; 3], [0., 1., 0.], fluid, 0.1);
    assert_eq!(buoyancy, Err(Error::InvalidShape));
    Ok(())
}
