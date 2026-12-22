//! Virtual characters.

#![cfg_attr(
    not(feature = "glam"),
    expect(clippy::useless_conversion, reason = "only glam has its own types")
)]

use jolt::{BodySettings, CharacterSettings, Error, GroundState, Motion, Real, Shape, World};

#[test]
fn virtual_capsule_lands_and_walks_on_a_floor() -> Result<(), Error> {
    let mut world = World::new();
    world.add_box([0., -0.5, 0.], [8., 0.5, 8.], Motion::Static)?;
    let capsule = Shape::capsule(0.5, 0.25).unwrap();
    let id = world.add_character(&capsule, CharacterSettings::new([0., 2., 0.]))?;
    drop(capsule);

    world.refresh_character_contacts(&id);
    assert_eq!(world.character_ground_state(&id), GroundState::InAir);
    for _ in 0..60 {
        world.set_character_velocity(&id, [0., -2., 0.])?;
        world.update_character(&id, 1. / 60.)?;
    }
    assert_eq!(world.character_ground_state(&id), GroundState::OnGround);
    assert!(world.character_ground_normal(&id)[1] > 0.);
    let landed = world.character_position(&id);
    assert!((0.5..1.).contains(&landed[1]));

    world.set_character_velocity(&id, [1., -1., 0.])?;
    world.extended_update_character(&id, 1. / 60.)?;
    assert!(world.character_position(&id)[0] > landed[0]);
    assert!(world.character_velocity(&id)[0] > 0.);
    assert_eq!(world.character_ground_state(&id), GroundState::OnGround);
    let replacement = world.add_character(
        &Shape::sphere(0.25).unwrap(),
        CharacterSettings::new([0., 2., 0.]),
    )?;
    assert!(world.remove_character(&id));
    world.set_character_velocity(&replacement, [2., 0., 0.])?;
    assert_eq!(world.character_velocity(&replacement)[0], 2.);
    assert!(!world.contains_character(&id));
    assert!(world.contains_character(&replacement));
    Ok(())
}

#[test]
fn short_character_steps_never_load_a_recycled_support() -> Result<(), Error> {
    let mut world = World::with_settings(jolt::WorldSettings {
        max_bodies: 1,
        ..Default::default()
    })?;
    let shape = Shape::cuboid([2., 0.5, 2.]).unwrap();
    let mut body = world.add_body(&shape, BodySettings::new([0., -0.5, 0.], Motion::Static))?;
    let original = body.bits();
    let id = world.add_character(
        &Shape::sphere(0.5).unwrap(),
        CharacterSettings::new([0., 0.5, 0.]),
    )?;
    world.refresh_character_contacts(&id);
    assert_eq!(world.character_ground_state(&id), GroundState::OnGround);
    for _ in 0..=u8::MAX {
        assert!(world.remove(&body));
        body = world.add_body(&shape, BodySettings::new([10., 0., 0.], Motion::Dynamic))?;
    }
    assert_eq!(body.bits(), original);
    world.update_character(&id, 1e-5)?;
    assert_eq!(world.character_ground_state(&id), GroundState::InAir);
    assert_eq!(world.linear_velocity(&body)[1], 0.);
    Ok(())
}

#[test]
#[should_panic = "foreign or removed character"]
fn removed_characters_cannot_be_updated() {
    let mut world = World::new();
    let shape = Shape::sphere(0.5).unwrap();
    let id = world
        .add_character(&shape, CharacterSettings::new([0.; 3]))
        .unwrap();
    world.remove_character(&id);
    let _ = world.update_character(&id, 1. / 60.);
}

#[test]
fn a_character_crouches_and_only_stands_up_where_it_fits() -> Result<(), Error> {
    let mut world = World::new();
    let floor = world.add_box([0., -0.5, 0.], [8., 0.5, 8.], Motion::Static)?;
    let shelf = world.add_box([0., 2., 0.], [1., 0.5, 1.], Motion::Static)?;
    let tall = Shape::capsule(0.6, 0.3)?.rotated_translated([0., 0.9, 0.], [0., 0., 0., 1.])?;
    let short = Shape::capsule(0.2, 0.3)?.rotated_translated([0., 0.5, 0.], [0., 0., 0., 1.])?;
    let id = world.add_character(&short, CharacterSettings::new([0.; 3]))?;
    world.refresh_character_contacts(&id);
    assert_eq!(world.character_ground_body(&id), Some(floor.clone()));
    assert!(<[_; 3]>::from(world.character_ground_position(&id))[1].abs() < 0.05);
    assert!(!world.set_character_shape(&id, &tall, 0.05)?);
    world.remove(&shelf);
    assert!(world.set_character_shape(&id, &tall, 0.05)?);

    world.set_character_rotation(&id, [0., 1., 0., 0.])?;
    assert_eq!(
        <[f32; 4]>::from(world.character_rotation(&id)),
        [0., 1., 0., 0.]
    );
    world.remove(&floor);
    assert_eq!(world.character_ground_body(&id), None);
    Ok(())
}

#[test]
fn characters_only_block_each_other_when_both_ask_for_it() -> Result<(), Error> {
    for collide_with_characters in [false, true] {
        let mut world = World::new();
        let shape = Shape::capsule(0.5, 0.3)?;
        let mut add = |x: Real| {
            world.add_character(
                &shape,
                CharacterSettings {
                    collide_with_characters,
                    ..CharacterSettings::new([x, 0., 0.])
                },
            )
        };
        let (walker, other) = (add(0.)?, add(2.)?);
        world.set_character_velocity(&walker, [2., 0., 0.])?;
        let walk = |world: &mut World| -> Result<_, Error> {
            for _ in 0..60 {
                world.update_character(&walker, 1. / 60.)?;
            }
            Ok(<[_; 3]>::from(world.character_position(&walker))[0])
        };
        let reached = walk(&mut world)?;
        assert_eq!(reached < 1.5, collide_with_characters, "{reached}");
        world.remove_character(&other);
        assert!(walk(&mut world)? > 2.);
    }
    Ok(())
}
