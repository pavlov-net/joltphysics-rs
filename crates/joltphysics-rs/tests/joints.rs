//! Joints between bodies.

#![cfg_attr(
    not(feature = "glam"),
    expect(clippy::useless_conversion, reason = "only glam has its own types")
)]

mod common;

use common::run;
use jolt::{
    Activation, BodyId, BodySettings, CompoundPart, Error, Joint, JointAxis, JointFrame,
    JointLimits, JointTarget, Motion, Motor, MotorMode, Real, Shape, World,
};
use std::f32::consts::{FRAC_1_SQRT_2, FRAC_PI_2, FRAC_PI_4};

const IDENTITY: [f32; 4] = [0., 0., 0., 1.];
const QUARTER_TURN_Z: [f32; 4] = [0., 0., FRAC_1_SQRT_2, FRAC_1_SQRT_2];

fn assert_near<T: Copy + Into<f64>, const N: usize>(actual: [T; N], expected: [T; N]) {
    let values = || actual.map(T::into).into_iter().zip(expected.map(T::into));
    assert!(
        values().all(|(a, b)| (a - b).abs() < 1e-3),
        "{:?}",
        values().collect::<Vec<_>>()
    );
}

#[test]
fn anchors_survive_shape_replacement_and_follow_body_lifetimes() -> Result<(), Error> {
    let mut world = World::new();
    world.set_gravity([0.; 3])?;
    let body = world.add_sphere([0.; 3], 0.25, Motion::Dynamic)?;
    let other = world.add_sphere([6., 0., 0.], 0.25, Motion::Dynamic)?;
    let fixed = world.add_joint(&body, None, Joint::Fixed)?;
    let pin = world.add_joint(&other, None, Joint::point([6., 0., 0.]))?;

    // Moving the center of mass must leave the attachment fixed in shape space.
    let shape = Shape::sphere(0.25).unwrap();
    let rotation = [0., 0., 0., 1.];
    let shifted = Shape::compound(&[
        CompoundPart::new(&shape, [1., 0., 0.], rotation),
        CompoundPart::new(&shape, [3., 0., 0.], rotation),
    ])
    .unwrap();
    world.set_shape(&body, &shifted, Activation::Activate)?;
    world.step(1. / 60.)?;
    assert_eq!(world.position(&body)[0], 0.);

    let link = world.add_joint(
        &body,
        Some(&other),
        Joint::distance([0.; 3], [6., 0., 0.], 6., 6.),
    )?;
    assert!(world.remove_joint(&fixed));
    assert!(!world.remove_joint(&fixed));
    assert!(world.remove_joint(&pin));
    assert_eq!(world.joint_bodies(&link), Some((&body, Some(&other))));
    assert_eq!(world.body_joints(&body), std::slice::from_ref(&link));
    let pin = world.add_joint(&other, None, Joint::point([6., 0., 0.]))?;
    assert!(world.remove(&body));
    assert!(!world.contains_joint(&link));
    assert_eq!(world.body_joints(&other), std::slice::from_ref(&pin));
    assert_eq!(world.joint_count(), 1);
    assert!(world.set_joint_enabled(&pin, false));
    world.set_gravity([0., -10., 0.])?;
    world.step(1. / 60.)?;
    assert!(world.position(&other)[1] < 0.);
    Ok(())
}

#[test]
fn hinge_limits_rotation_relative_to_the_initial_pose() -> Result<(), Error> {
    let mut world = World::new();
    let center = [0.; 3];
    let body = world.add_sphere(center, 0.5, Motion::Dynamic)?;
    assert!(matches!(
        world.add_joint(&body, None, Joint::hinge(center, [0.; 3], -0.25, 0.25)),
        Err(Error::InvalidValue)
    ));
    world.add_joint(&body, None, Joint::hinge(center, [0., 0., 2.], -0.25, 0.25))?;
    world.set_angular_velocity(&body, [0., 0., 2.])?;
    let mut peak = 0_f32;
    for _ in 0..60 {
        world.step(1. / 60.)?;
        #[cfg(feature = "glam")]
        let z = world.rotation(&body).z;
        #[cfg(not(feature = "glam"))]
        let z = world.rotation(&body)[2];
        peak = peak.max(z.abs());
    }
    // With no stop this sphere would rotate past the limit. The discrete solver
    // can first cross the angular stop by one time step.
    assert!(peak > 0.);
    assert!(peak <= ((0.25_f32 + 2. / 60.) / 2.).sin());
    Ok(())
}

#[test]
fn distance_anchors_keep_their_world_precision() -> Result<(), Error> {
    let mut world = World::new();
    world.set_gravity([0.; 3])?;
    let x: Real = if cfg!(jolt_double_precision) {
        16_777_216.25
    } else {
        20.25
    };
    let first = [x, 0., 0.];
    let second = [x + 0.5, 0., 0.];
    let a = world.add_sphere(first, 0.125, Motion::Dynamic)?;
    let b = world.add_sphere(second, 0.125, Motion::Static)?;
    world.add_joint(&a, Some(&b), Joint::distance(first, second, 0.5, 0.5))?;
    world.step(1. / 60.)?;
    let position = world.position(&a);
    assert_eq!([position[0], position[1], position[2]], first);
    Ok(())
}

#[test]
fn a_joint_pulls_the_frames_of_its_bodies_together() -> Result<(), Error> {
    // The frames are relative to the origin of each body, even when its mass is elsewhere.
    let shape = Shape::cuboid([0.5; 3])?.offset_center_of_mass([0.25, 0.5, 0.])?;
    for joint in [
        Joint::Fixed,
        Joint::six_dof([0.; 3], [1., 0., 0.], [0., 1., 0.], [JointLimits::FIXED; 6]),
    ] {
        let mut world = World::new();
        world.set_gravity([0.; 3])?;
        let base = world.add_body(&shape, BodySettings::new([0., 2., 0.], Motion::Static))?;
        let mut settings = BodySettings::new([1.5, 2.5, 0.25], Motion::Dynamic);
        // Jolt moves the bodies without giving them a speed, so they would fall asleep on the way.
        settings.allow_sleeping = false;
        let arm = world.add_body(&shape, settings)?;
        world.add_joint_with_frames(
            &base,
            Some(&arm),
            [
                JointFrame::new([1., 0., 0.], QUARTER_TURN_Z),
                JointFrame::new([-1., 0., 0.], IDENTITY),
            ],
            joint,
        )?;
        run(&mut world, 240)?;
        let (position, rotation) = world.pose(&arm);
        assert_near(position.into(), [1., 3., 0.]);
        assert_near(rotation.into(), QUARTER_TURN_Z);
    }
    Ok(())
}

#[test]
fn joint_limits_measure_from_the_first_frame_to_the_second() -> Result<(), Error> {
    let mut world = World::new();
    world.set_gravity([0.; 3])?;
    let shape = Shape::cuboid([0.5; 3])?;
    let mut settings = BodySettings::new([0.; 3], Motion::Dynamic);
    settings.allow_sleeping = false;

    // Without a second body, its frame is in the world. The slider moves along Y.
    let slider = world.add_body(&shape, settings)?;
    let frames = [
        JointFrame::new([0.; 3], QUARTER_TURN_Z),
        JointFrame::new([0., 3., 0.], QUARTER_TURN_Z),
    ];
    let joint = Joint::slider([1., 0., 0.], -1., 1.);
    let joint = world.add_joint_with_frames(&slider, None, frames, joint)?;
    assert_near([world.joint_position(&joint).unwrap()], [3.]);

    settings.position = [5., 0., 0.].into();
    let wheel = world.add_body(&shape, settings)?;
    let frames = [
        JointFrame::new([0.; 3], IDENTITY),
        JointFrame::new([5., 0., 0.], QUARTER_TURN_Z),
    ];
    let hinge = Joint::hinge([0.; 3], [0., 0., 1.], -FRAC_PI_4, FRAC_PI_4);
    let hinge = world.add_joint_with_frames(&wheel, None, frames, hinge)?;
    assert_near([world.joint_position(&hinge).unwrap()], [FRAC_PI_2]);

    run(&mut world, 240)?;
    assert_near([world.joint_position(&joint).unwrap()], [1.]);
    assert_near(world.position(&slider).into(), [0., 2., 0.]);
    assert_near([world.joint_position(&hinge).unwrap()], [FRAC_PI_4]);
    let (sin, cos) = (FRAC_PI_4 / 2.).sin_cos();
    assert_near(world.rotation(&wheel).into(), [0., 0., sin, cos]);

    let skewed = JointFrame::new([0.; 3], [0., 0., 0., 2.]);
    assert!(matches!(
        world.add_joint_with_frames(&slider, None, [skewed; 2], Joint::Fixed),
        Err(Error::InvalidRotation)
    ));
    Ok(())
}

#[test]
fn a_joint_between_frames_takes_any_range() -> Result<(), Error> {
    let frames = [JointFrame::new([0.; 3], IDENTITY); 2];
    let floating = || -> Result<(World, [BodyId; 2]), Error> {
        let mut world = World::new();
        world.set_gravity([0.; 3])?;
        let base = world.add_sphere([0.; 3], 0.5, Motion::Static)?;
        let mut settings = BodySettings::new([0.; 3], Motion::Dynamic);
        settings.allow_sleeping = false;
        let body = world.add_body(&Shape::empty([0.; 3])?, settings)?;
        Ok((world, [base, body]))
    };
    let main = JointAxis::Main;
    // Each starts below its range, moves to a target, and stops at the top of a new range.
    for (joint, turns) in [
        (Joint::hinge([0.; 3], [0., 1., 0.], 1., 2.), true),
        (Joint::slider([0., 1., 0.], 1., 2.), false),
        (Joint::slider([0., 1., 0.], 1., f32::MAX), false),
    ] {
        let (mut world, [base, body]) = floating()?;
        let outside = world.add_joint(&base, Some(&body), joint);
        assert_eq!(outside, Err(Error::InvalidValue));
        let joint = world.add_joint_with_frames(&base, Some(&body), frames, joint)?;
        assert_near([world.joint_position(&joint).unwrap()], [0.]);
        let settles = |world: &mut World, at: f32| -> Result<(), Error> {
            run(world, 240)?;
            assert_near([world.joint_position(&joint).unwrap()], [at]);
            let (sin, cos) = (at / 2.).sin_cos();
            let (height, turn) = if turns {
                (0., [0., sin, 0., cos])
            } else {
                (at, IDENTITY)
            };
            assert_near(world.position(&body).into(), [0., height as Real, 0.]);
            assert_near(world.rotation(&body).into(), turn);
            Ok(())
        };
        settles(&mut world, 1.)?;
        // Towards zero.
        world.set_joint_motor(&joint, main, MotorMode::Position, Motor::default())?;
        settles(&mut world, 1.)?;
        world.set_joint_target(&joint, JointTarget::Position(1.75))?;
        settles(&mut world, 1.75)?;
        world.set_joint_limits(&joint, main, JointLimits::new(0.5, 1.6))?;
        settles(&mut world, 1.6)?;
    }

    Ok(())
}

#[test]
fn a_joint_holds_an_axis_at_any_value() -> Result<(), Error> {
    let held = |value| JointLimits::new(value, value);
    let frames = [JointFrame::new([0.; 3], IDENTITY); 2];
    let mut world = World::new();
    world.set_gravity([0.; 3])?;
    let base = world.add_sphere([0.; 3], 0.5, Motion::Static)?;
    let mut settings = BodySettings::new([0.; 3], Motion::Dynamic);
    settings.allow_sleeping = false;
    let body = world.add_body(&Shape::empty([0.; 3])?, settings)?;
    let mut limits = [JointLimits::FIXED; 6];
    limits[1] = held(2.);
    limits[3] = JointLimits::FREE;
    limits[5] = held(0.5);
    let joint = Joint::six_dof([0.; 3], [1., 0., 0.], [0., 1., 0.], limits);
    let joint = world.add_joint_with_frames(&base, Some(&body), frames, joint)?;
    run(&mut world, 120)?;
    let (sin, cos) = 0.5f32.sin_cos();
    world.set_angular_velocity(&body, [3. * cos, 3. * sin, 0.])?;
    for _ in 0..60 {
        run(&mut world, 1)?;
        // The body only turns around its own axis, which stays where it is held.
        let [x, y, z]: [f32; 3] = world.angular_velocity(&body).into();
        assert_near([y * cos - x * sin, z], [0.; 2]);
        assert!(x > 1.);
        assert_near(world.position(&body).into(), [0., 2., 0.]);
    }

    world.set_joint_limits(&joint, JointAxis::RotationX, held(FRAC_PI_2))?;
    world.set_joint_limits(&joint, JointAxis::RotationZ, held(FRAC_PI_2))?;
    world.set_joint_limits(&joint, JointAxis::TranslationY, held(1.))?;
    run(&mut world, 240)?;
    // A quarter turn around X, then one around Z.
    assert_near(world.joint_rotation(&joint).unwrap().into(), [0.5; 4]);
    assert_near(world.position(&body).into(), [0., 1., 0.]);

    // Swings around both axes don't twist.
    world.set_joint_limits(&joint, JointAxis::RotationX, held(0.))?;
    world.set_joint_limits(&joint, JointAxis::RotationY, held(FRAC_PI_2))?;
    run(&mut world, 240)?;
    let [x, others @ ..]: [f32; 4] = world.joint_rotation(&joint).unwrap().into();
    assert_near([x], [0.]);
    assert_near(others, [1. / 3f32.sqrt(); 3]);
    Ok(())
}

#[test]
fn a_body_swings_around_the_point_that_its_joint_holds() -> Result<(), Error> {
    let mut world = World::new();
    let hang = |world: &mut World, x: Real, [frame, limit]: [f32; 2]| -> Result<_, Error> {
        let hook = world.add_sphere([x, 0., 0.], 0.1, Motion::Static)?;
        let body = world.add_sphere([x + 1., 0., 0.], 0.1, Motion::Dynamic)?;
        let frame = JointFrame::new([frame as Real, 0., 0.], IDENTITY);
        let mut limits = [JointLimits::FIXED; 6];
        limits[0] = JointLimits::new(limit, limit);
        limits[5] = JointLimits::FREE;
        let joint = Joint::six_dof([0.; 3], [1., 0., 0.], [0., 1., 0.], limits);
        let frames = [frame, JointFrame::new([0.; 3], IDENTITY)];
        let joint = world.add_joint_with_frames(&body, Some(&hook), frames, joint)?;
        Ok((body, joint))
    };
    let (body, joint) = hang(&mut world, 0., [0., -1.])?;
    let (same, _) = hang(&mut world, 10., [-1., 0.])?;
    let compare = |world: &World| {
        let [a, b] = [&body, &same].map(|body| world.position(body));
        assert_near([a[0], a[1]], [b[0] - 10., b[1]]);
        a[1]
    };
    run(&mut world, 30)?;
    assert!(compare(&world) < -0.5);

    // Released, it still measures from its own frame.
    world.set_joint_limits(&joint, JointAxis::TranslationX, JointLimits::new(-1., -0.5))?;
    run(&mut world, 1)?;
    compare(&world);
    Ok(())
}
