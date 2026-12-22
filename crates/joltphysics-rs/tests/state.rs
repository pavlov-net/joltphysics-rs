//! Saved states, collision groups, buoyancy and mass.

#![cfg_attr(
    not(feature = "glam"),
    expect(clippy::useless_conversion, reason = "only glam has its own types")
)]

mod common;

use common::run;
use jolt::{
    BodyId, BodySettings, CharacterSettings, CollisionGroup, ContactCandidate, ContactListener,
    ContactValidation, DegreesOfFreedom, Error, Fluid, GroupFilter, Joint, Motion, Real, Shape,
    World, WorldState,
};

fn height(world: &World, body: &BodyId) -> Real {
    <[_; 3]>::from(world.position(body))[1]
}

#[test]
fn a_restored_world_repeats_the_same_steps() -> Result<(), Error> {
    let mut world = World::new();
    world.add_box([0., -1., 0.], [20., 1., 20.], Motion::Static)?;
    let bodies = (0..5)
        .map(|i| {
            world.add_box(
                [0.1 * i as Real, 1.5 * i as Real, 0.],
                [0.5; 3],
                Motion::Dynamic,
            )
        })
        .collect::<Result<Vec<_>, _>>()?;
    world.add_joint(&bodies[3], Some(&bodies[4]), Joint::Fixed)?;
    let character = world.add_character(
        &Shape::capsule(0.5, 0.3)?,
        CharacterSettings::new([5., 1., 0.]),
    )?;
    world.set_character_velocity(&character, [1., 0., 0.])?;
    let advance = |world: &mut World| -> Result<_, Error> {
        for _ in 0..30 {
            world.step(1. / 60.)?;
            world.update_character(&character, 1. / 60.)?;
        }
        let poses: Vec<_> = bodies.iter().map(|body| world.pose(body)).collect();
        Ok((poses, world.character_position(&character)))
    };
    advance(&mut world)?;
    let mut state = WorldState::new();
    assert_eq!(world.restore_state(&mut state), Err(Error::InvalidState));
    world.save_state(&mut state);
    let expected = advance(&mut world)?;
    for _ in 0..2 {
        world.restore_state(&mut state)?;
        assert_eq!(advance(&mut world)?, expected);
    }

    let mut other = World::new();
    assert_eq!(other.restore_state(&mut state), Err(Error::InvalidState));
    world.remove(&bodies[0]);
    assert_eq!(world.restore_state(&mut state), Err(Error::InvalidState));
    world.save_state(&mut state);
    world.restore_state(&mut state)
}

#[test]
fn a_restored_character_gets_its_shape_back() -> Result<(), Error> {
    let mut world = World::new();
    world.add_box([0., 1.4, 0.], [1., 0.5, 1.], Motion::Static)?;
    let (tall, short) = (Shape::capsule(0.9, 0.3)?, Shape::sphere(0.3)?);
    let character = world.add_character(&short, CharacterSettings::new([0.; 3]))?;
    let mut state = WorldState::new();
    world.save_state(&mut state);
    world.set_character_position(&character, [5., 0., 0.])?;
    assert!(world.set_character_shape(&character, &tall, 0.01)?);
    world.restore_state(&mut state)?;
    // It would keep the tall shape if it still had it.
    assert!(!world.set_character_shape(&character, &tall, 0.01)?);
    Ok(())
}

struct RejectAll;

impl ContactListener for RejectAll {
    fn validate(&self, _: &ContactCandidate) -> ContactValidation {
        ContactValidation::RejectPair
    }
}

#[test]
fn a_restored_world_tests_rejected_and_changed_pairs_again() -> Result<(), Error> {
    let mut world = World::new();
    world.set_gravity([0.; 3])?;
    let first = world.add_sphere([0.; 3], 0.5, Motion::Dynamic)?;
    let second = world.add_sphere([0.9, 0., 0.], 0.5, Motion::Dynamic)?;
    let mut state = WorldState::new();
    world.step_with_contacts(1. / 60., 1, &RejectAll)?;
    assert!(!world.were_in_contact(&first, &second));
    world.save_state(&mut state);
    let mut poses = Vec::new();
    for _ in 0..2 {
        run(&mut world, 1)?;
        assert!(world.were_in_contact(&first, &second));
        poses.push(world.pose(&first));
        world.restore_state(&mut state)?;
    }
    assert_eq!(poses[0], poses[1]);

    world.set_sensor(&first, true)?;
    assert_eq!(world.restore_state(&mut state), Err(Error::InvalidState));
    Ok(())
}

#[test]
fn members_of_a_group_collide_as_the_filter_allows() -> Result<(), Error> {
    let filter = GroupFilter::new(3, &[(0, 1)])?;
    let touching = |a: (u32, u32), b: (u32, u32)| -> Result<bool, Error> {
        let mut world = World::new();
        let bodies = [a, b].map(|(group, member)| {
            let body = world.add_sphere([0.; 3], 0.5, Motion::Dynamic).unwrap();
            let group = CollisionGroup {
                filter: filter.clone(),
                group,
                member,
            };
            world.set_collision_group(&body, Some(&group)).unwrap();
            body
        });
        run(&mut world, 1)?;
        let before = world.were_in_contact(&bodies[0], &bodies[1]);
        world.set_collision_group(&bodies[0], None)?;
        run(&mut world, 1)?;
        assert!(world.were_in_contact(&bodies[0], &bodies[1]));
        Ok(before)
    };
    assert!(!touching((7, 0), (7, 1))?);
    assert!(!touching((7, 2), (7, 2))?);
    assert!(touching((7, 0), (7, 2))?);
    assert!(touching((7, 0), (8, 1))?);

    // A listed pair can change its mind, in either order.
    filter.set_collides(1, 0, true)?;
    assert!(touching((7, 0), (7, 1))?);
    filter.set_collides(0, 1, false)?;
    assert!(!touching((7, 0), (7, 1))?);
    assert_eq!(filter.set_collides(0, 2, false), Err(Error::InvalidValue));

    assert!(GroupFilter::new(0, &[]).is_err());
    assert!(GroupFilter::new(2, &[(0, 2)]).is_err());
    let mut world = World::new();
    let body = world.add_sphere([0.; 3], 0.5, Motion::Dynamic)?;
    for (group, member) in [(0, 3), (1 << 31, 0)] {
        let group = CollisionGroup {
            filter: filter.clone(),
            group,
            member,
        };
        assert_eq!(
            world.set_collision_group(&body, Some(&group)),
            Err(Error::InvalidValue)
        );
    }
    Ok(())
}

#[test]
fn a_light_body_floats_and_a_heavy_one_sinks() -> Result<(), Error> {
    let mut world = World::new();
    let bodies = [
        world.add_sphere([0., 0., 0.], 0.5, Motion::Dynamic)?,
        world.add_sphere([3., 0., 0.], 0.5, Motion::Dynamic)?,
    ];
    let above = world.add_sphere([6., 50., 0.], 0.5, Motion::Kinematic)?;
    for _ in 0..240 {
        for (body, buoyancy) in bodies.iter().zip([2., 0.5]) {
            let fluid = Fluid {
                buoyancy,
                ..Fluid::default()
            };
            world.apply_buoyancy(body, [0.; 3], [0., 2., 0.], fluid, 1. / 60.)?;
        }
        run(&mut world, 1)?;
    }
    assert!(height(&world, &bodies[0]).abs() < 0.3);
    assert!(height(&world, &bodies[1]) < -2.);
    assert_eq!(
        world.apply_buoyancy(&above, [0.; 3], [0., 1., 0.], Fluid::default(), 0.1),
        Err(Error::InvalidMotion)
    );
    world.set_position(&bodies[0], [0., 9., 0.])?;
    assert!(!world.apply_buoyancy(&bodies[0], [0.; 3], [0., 1., 0.], Fluid::default(), 0.1)?);
    Ok(())
}

#[test]
fn mass_damping_and_degrees_of_freedom_shape_the_motion() -> Result<(), Error> {
    let mut world = World::new();
    world.set_gravity([0.; 3])?;
    let shape = Shape::sphere(0.5)?;
    let body = world.add_body(
        &shape,
        BodySettings {
            mass: Some(2.),
            degrees_of_freedom: DegreesOfFreedom::TRANSLATION_X | DegreesOfFreedom::ROTATION_Y,
            linear_velocity: [0., 0., 0.].into(),
            ..BodySettings::new([0.; 3], Motion::Dynamic)
        },
    )?;
    assert!((world.mass(&body)? - 2.).abs() < 1e-5);
    world.set_mass(&body, 4.)?;
    world.set_damping(&body, 0., 0.)?;
    world.add_impulse(&body, [4., 4., 4.])?;
    run(&mut world, 60)?;
    let [x, y, z]: [_; 3] = world.position(&body).into();
    assert!((x - 1.).abs() < 1e-3, "{x}");
    assert_eq!([y, z], [0.; 2]);
    assert_eq!(world.set_mass(&body, 0.), Err(Error::InvalidValue));
    assert_eq!(world.active_bodies().collect::<Vec<_>>(), [&body]);

    let spinner = world.add_body(
        &shape,
        BodySettings {
            degrees_of_freedom: DegreesOfFreedom::ROTATION_Y,
            ..BodySettings::new([5., 0., 0.], Motion::Dynamic)
        },
    )?;
    assert_eq!(world.mass(&spinner), Ok(f32::INFINITY));
    assert_eq!(world.set_mass(&spinner, 1.), Err(Error::InvalidMotion));
    assert_eq!(
        world.apply_buoyancy(&spinner, [0., 1., 0.], [0., 1., 0.], Fluid::default(), 0.1),
        Err(Error::InvalidMotion)
    );

    // Initial velocities are clamped like later ones.
    let fast = world.add_body(
        &shape,
        BodySettings {
            linear_velocity: [300., 400., 1.].into(),
            angular_velocity: [0., 100., 0.].into(),
            max_linear_velocity: 50.,
            ..BodySettings::new([9., 0., 0.], Motion::Dynamic)
        },
    )?;
    let [x, y, _]: [f32; 3] = world.linear_velocity(&fast).into();
    assert!((x.hypot(y) - 50.).abs() < 0.01);
    let spin: [f32; 3] = world.angular_velocity(&fast).into();
    assert!(spin[1] > 40. && spin[1] < 50.);
    Ok(())
}
