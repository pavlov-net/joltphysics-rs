//! Motors, limits and the joints that connect more than two points.

#![cfg_attr(
    not(feature = "glam"),
    expect(clippy::useless_conversion, reason = "only glam has its own types")
)]

mod common;

use common::run;
use jolt::{
    Activation, BodySettings, Error, Joint, JointAxis, JointLimits, JointPath, JointTarget, Motion,
    Motor, MotorMode, PathPoint, PathSettings, Rotation, Shape, Spring, SwingShape, World,
};

fn rotation(value: [f32; 4]) -> Rotation {
    #[cfg(feature = "glam")]
    return Rotation::from_array(value);
    #[cfg(not(feature = "glam"))]
    value
}

fn weightless() -> Result<World, Error> {
    let mut world = World::new();
    world.set_gravity([0.; 3])?;
    Ok(world)
}

#[test]
fn a_hinge_motor_reaches_its_target_angle_and_speed() -> Result<(), Error> {
    let mut world = weightless()?;
    let body = world.add_box([0.; 3], [0.5; 3], Motion::Dynamic)?;
    let hinge = world.add_joint(&body, None, Joint::hinge([0.; 3], [0., 1., 0.], -3., 3.))?;
    world.set_joint_motor(
        &hinge,
        JointAxis::Main,
        MotorMode::Position,
        Motor::default(),
    )?;
    world.set_joint_target(&hinge, JointTarget::Position(1.))?;
    run(&mut world, 180)?;
    let angle = world.joint_position(&hinge).unwrap();
    assert!((angle - 1.).abs() < 0.02, "{angle}");

    world.set_joint_limits(&hinge, JointAxis::Main, JointLimits::new(-3., 1.5))?;
    world.set_joint_motor(
        &hinge,
        JointAxis::Main,
        MotorMode::Velocity,
        Motor::new(1000.),
    )?;
    world.set_joint_target(&hinge, JointTarget::Velocity(2.))?;
    run(&mut world, 120)?;
    let angle = world.joint_position(&hinge).unwrap();
    assert!((angle - 1.5).abs() < 0.05, "{angle}");
    Ok(())
}

#[test]
fn a_joint_under_load_reports_its_impulse() -> Result<(), Error> {
    let mut world = World::new();
    let body = world.add_box([0.; 3], [0.5; 3], Motion::Dynamic)?;
    let joint = world.add_joint(&body, None, Joint::Fixed)?;
    run(&mut world, 60)?;
    let impulse = world.joint_impulse(&joint).unwrap();
    // A cubic meter with the density of water.
    let weight = 1000. * 9.81 / 60.;
    assert!(
        (impulse.linear - weight).abs() < weight * 0.05,
        "{impulse:?}"
    );
    world.remove_joint(&joint);
    assert_eq!(world.joint_impulse(&joint), None);
    Ok(())
}

#[test]
fn a_six_dof_joint_moves_only_along_its_free_axis() -> Result<(), Error> {
    let mut world = weightless()?;
    let body = world.add_box([0.; 3], [0.5; 3], Motion::Dynamic)?;
    let mut limits = [JointLimits::FIXED; 6];
    limits[0] = JointLimits::FREE;
    let joint = world.add_joint(
        &body,
        None,
        Joint::six_dof([0.; 3], [1., 0., 0.], [0., 1., 0.], limits),
    )?;
    world.set_linear_velocity(&body, [1., 1., 1.])?;
    run(&mut world, 60)?;
    let position: [_; 3] = world.position(&body).into();
    assert!(position[0] > 0.2, "{position:?}");
    assert!(
        position[1].abs() < 0.01 && position[2].abs() < 0.01,
        "{position:?}"
    );

    let fixed = world.set_joint_motor(
        &joint,
        JointAxis::TranslationY,
        MotorMode::Velocity,
        Motor::default(),
    );
    assert_eq!(fixed, Err(Error::InvalidJoint));
    world.set_joint_limits(&joint, JointAxis::TranslationY, JointLimits::new(-1., 1.))?;
    world.set_joint_limits(&joint, JointAxis::RotationY, JointLimits::new(-0.5, 1.))?;
    world.set_joint_limit_spring(
        &joint,
        JointAxis::TranslationY,
        Spring::Stiffness {
            stiffness: 100.,
            damping: 1.,
        },
    )?;
    assert_eq!(
        world.set_joint_limits(&joint, JointAxis::RotationY, JointLimits::new(-4., 1.)),
        Err(Error::InvalidValue)
    );
    Ok(())
}

#[test]
fn an_acceleration_spring_moves_any_mass_alike() -> Result<(), Error> {
    let displacement = |mass: f32, spring| {
        let mut world = weightless()?;
        let mut settings = BodySettings::new([0.; 3], Motion::Dynamic);
        settings.mass = Some(mass);
        let body = world.add_body(&Shape::cuboid([0.5; 3])?, settings)?;
        let slider = world.add_joint(&body, None, Joint::slider([1., 0., 0.], -1e-6, 1e-6))?;
        world.set_joint_limit_spring(&slider, JointAxis::Main, spring)?;
        world.set_linear_velocity(&body, [1., 0., 0.])?;
        run(&mut world, 10)?;
        Ok::<_, Error>(world.position(&body)[0])
    };
    let per_mass = |mass| {
        let spring = Spring::Acceleration {
            stiffness: 50.,
            damping: 1.,
        };
        displacement(mass, spring)
    };
    let light = per_mass(1.)?;
    assert!(light > 0.05 && light < 0.15, "{light}");
    assert!((light - per_mass(20.)?).abs() < 1e-4);
    // The same constants for a whole kilogram.
    let whole = Spring::Stiffness {
        stiffness: 50.,
        damping: 1.,
    };
    assert!((light - displacement(1., whole)?).abs() < 1e-4);
    assert!((light - displacement(20., whole)?).abs() > 0.01);
    Ok(())
}

#[test]
fn a_swing_twist_motor_reaches_its_target_rotation() -> Result<(), Error> {
    let mut world = weightless()?;
    let base = world.add_box([0.; 3], [0.5; 3], Motion::Static)?;
    let limb = world.add_box([0., -1.5, 0.], [0.2, 0.5, 0.2], Motion::Dynamic)?;
    let joint = world.add_joint(
        &base,
        Some(&limb),
        Joint::swing_twist(
            [0., -0.75, 0.],
            [0., -1., 0.],
            // Only the part across the twist axis counts.
            [1., 0.5, 0.],
            [1., 1.],
            JointLimits::new(-0.5, 0.5),
        ),
    )?;
    // A rotation of 0.6 around the plane axis.
    let target = [0., 0.3_f32.sin(), 0., 0.3_f32.cos()];
    for axis in [JointAxis::Swing, JointAxis::Twist] {
        world.set_joint_motor(&joint, axis, MotorMode::Position, Motor::default())?;
    }
    world.set_joint_target(&joint, JointTarget::Rotation(rotation(target)))?;
    run(&mut world, 240)?;
    let actual: [f32; 4] = world.joint_rotation(&joint).unwrap().into();
    for (a, b) in actual.into_iter().zip(target) {
        assert!((a - b).abs() < 0.02, "{actual:?}");
    }
    // Ranges on either side of the old one keep the limits in order.
    for (min, max) in [(1., 2.), (-2., -1.), (-0.5, 0.5)] {
        world.set_joint_limits(&joint, JointAxis::Twist, JointLimits::new(min, max))?;
    }
    Ok(())
}

#[test]
fn a_pulley_trades_the_height_of_its_bodies() -> Result<(), Error> {
    let mut world = World::new();
    let light = world.add_body(
        &Shape::sphere(0.5)?,
        BodySettings {
            mass: Some(1.),
            ..BodySettings::new([-2., 0., 0.], Motion::Dynamic)
        },
    )?;
    let heavy = world.add_body(
        &Shape::sphere(0.5)?,
        BodySettings {
            mass: Some(3.),
            ..BodySettings::new([2., 0., 0.], Motion::Dynamic)
        },
    )?;
    let rope = world.add_joint(
        &light,
        Some(&heavy),
        Joint::pulley([-2., 0., 0.], [2., 0., 0.], [-2., 5., 0.], [2., 5., 0.], 1.),
    )?;
    run(&mut world, 30)?;
    let heights = [&light, &heavy].map(|body| <[_; 3]>::from(world.position(body))[1]);
    assert!(heights[0] > 0.2 && heights[1] < -0.2, "{heights:?}");
    assert!((world.joint_position(&rope).unwrap() - 10.).abs() < 0.05);
    Ok(())
}

#[test]
fn a_swing_cone_needs_symmetric_limits() -> Result<(), Error> {
    let mut world = weightless()?;
    let body = world.add_sphere([0.; 3], 0.5, Motion::Dynamic)?;
    let free = [JointLimits::FREE; 6];
    let mut joint = Joint::six_dof([0.; 3], [1., 0., 0.], [0., 1., 0.], free);
    if let Joint::SixDof { swing, .. } = &mut joint {
        *swing = SwingShape::Cone;
    }
    let joint = world.add_joint(&body, None, joint)?;
    world.set_joint_limits(&joint, JointAxis::RotationY, JointLimits::new(-1., 1.))?;
    assert_eq!(
        world.set_joint_limits(&joint, JointAxis::RotationY, JointLimits::new(-0.5, 1.)),
        Err(Error::InvalidValue)
    );
    // The twist has no such rule.
    world.set_joint_limits(&joint, JointAxis::RotationX, JointLimits::new(-0.5, 1.))
}

#[test]
fn gears_turn_in_proportion_until_a_hinge_is_removed() -> Result<(), Error> {
    let mut world = weightless()?;
    let axis = [0., 0., 1.];
    let small = world.add_sphere([0.; 3], 0.5, Motion::Dynamic)?;
    let large = world.add_sphere([2., 0., 0.], 1., Motion::Dynamic)?;
    let frame = world.add_box([0., -5., 0.], [1.; 3], Motion::Static)?;
    let limits = std::f32::consts::PI;
    let first = world.add_joint(
        &frame,
        Some(&small),
        Joint::hinge([0.; 3], axis, -limits, limits),
    )?;
    let second = world.add_joint(
        &frame,
        Some(&large),
        Joint::hinge([2., 0., 0.], axis, -limits, limits),
    )?;
    let gears = world.add_joint(&small, Some(&large), Joint::gear(axis, axis, 2.))?;
    assert_eq!(
        world.link_gears(&first, &gears, &second),
        Err(Error::InvalidJoint)
    );
    world.link_gears(&gears, &first, &second)?;
    world.set_angular_velocity(&small, [0., 0., 1.])?;
    run(&mut world, 60)?;
    let angles = [&first, &second].map(|joint| world.joint_position(joint).unwrap());
    assert!(angles[0] > 0.02, "{angles:?}");
    assert!((angles[0] + 2. * angles[1]).abs() < 0.01, "{angles:?}");

    // The gears must not read a joint or body that is gone.
    assert!(world.remove(&large));
    assert!(!world.contains_joint(&gears) && !world.contains_joint(&second));
    let large = world.add_sphere([2., 0., 0.], 1., Motion::Dynamic)?;
    let gears = world.add_joint(&small, Some(&large), Joint::gear(axis, axis, 2.))?;
    let hinge = || Joint::hinge([2., 0., 0.], axis, -1., 1.);
    // Jolt would measure this one backward.
    let reversed = world.add_joint(&large, None, hinge())?;
    assert_eq!(
        world.link_gears(&gears, &first, &reversed),
        Err(Error::InvalidJoint)
    );
    let other = world.add_joint(&frame, Some(&large), hinge())?;
    world.link_gears(&gears, &first, &other)?;
    assert!(world.remove_joint(&first));
    world.set_angular_velocity(&small, [0., 0., 1.])?;
    run(&mut world, 10)?;

    // Jolt reads the inertia of both bodies.
    for motion in [Motion::Static, Motion::Kinematic] {
        assert_eq!(
            world.set_motion(&large, motion, Activation::Activate),
            Err(Error::InvalidMotion)
        );
    }
    for other in [None, Some(&frame)] {
        assert_eq!(
            world.add_joint(&small, other, Joint::gear(axis, axis, 2.)),
            Err(Error::InvalidMotion)
        );
    }
    Ok(())
}

#[test]
fn a_motor_drives_a_body_around_a_looping_path() -> Result<(), Error> {
    let mut world = weightless()?;
    let corner = |x: f32, z: f32, dx: f32, dz: f32| PathPoint {
        position: [x, 0., z].into(),
        tangent: [dx * 3., 0., dz * 3.].into(),
        normal: [0., 1., 0.].into(),
    };
    let points = [
        corner(2., 0., 0., 1.),
        corner(0., 2., -1., 0.),
        corner(-2., 0., 0., -1.),
        corner(0., -2., 1., 0.),
    ];
    let path = JointPath::new(&points, true)?;
    assert_eq!(path.max_fraction(), 4.);
    let body = world.add_sphere([2., 1., 0.], 0.2, Motion::Dynamic)?;
    let joint = world.add_path_joint(None, &body, &path, PathSettings::at([0., 1., 0.]))?;
    world.set_joint_motor(
        &joint,
        JointAxis::Main,
        MotorMode::Velocity,
        Motor::default(),
    )?;
    world.set_joint_target(&joint, JointTarget::Velocity(3.))?;
    run(&mut world, 60)?;
    let fraction = world.joint_position(&joint).unwrap();
    assert!((0.7..1.2).contains(&fraction), "{fraction}");
    let [x, y, z]: [_; 3] = world.position(&body).into();
    let radius = (x * x + z * z).sqrt();
    assert!(
        (radius - 2.).abs() < 0.2 && (y - 1.).abs() < 0.05,
        "{x} {y} {z}"
    );

    assert!(JointPath::new(&points[..1], false).is_err());
    Ok(())
}

#[test]
fn joints_reject_invalid_settings() -> Result<(), Error> {
    let mut world = World::new();
    let body = world.add_sphere([0.; 3], 0.5, Motion::Dynamic)?;
    let other = world.add_sphere([3., 0., 0.], 0.5, Motion::Dynamic)?;
    let axis = [0., 1., 0.];
    for joint in [
        Joint::swing_twist([0.; 3], axis, axis, [1.; 2], JointLimits::FIXED),
        Joint::swing_twist([0.; 3], axis, [1., 0., 0.], [4., 1.], JointLimits::FIXED),
        Joint::swing_twist(
            [0.; 3],
            axis,
            [1., 0., 0.],
            [1.; 2],
            JointLimits::new(1., 0.),
        ),
        Joint::six_dof([0.; 3], axis, axis, [JointLimits::FREE; 6]),
        Joint::pulley([0.; 3], [0.; 3], [0.; 3], [0.; 3], 0.),
        Joint::gear(axis, axis, 0.),
        Joint::rack_and_pinion(axis, [0.; 3], 1.),
    ] {
        assert_eq!(
            world.add_joint(&body, Some(&other), joint),
            Err(Error::InvalidValue)
        );
    }
    let hinge = world.add_joint(&body, None, Joint::hinge([0.; 3], axis, -1., 1.))?;
    assert_eq!(
        world.set_joint_motor(&hinge, JointAxis::Twist, MotorMode::Off, Motor::default()),
        Err(Error::InvalidJoint)
    );
    assert_eq!(
        world.set_joint_target(&hinge, JointTarget::Position(f32::NAN)),
        Err(Error::InvalidValue)
    );
    Ok(())
}
