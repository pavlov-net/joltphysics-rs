//! Joints between bodies.

use jolt::{Activation, CompoundPart, Error, Joint, Motion, Real, Shape, World};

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
    let pin = world.add_joint(&other, None, Joint::point([6., 0., 0.]))?;
    assert!(world.remove(&body));
    assert!(!world.contains_joint(&link));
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
