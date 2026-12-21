//! Virtual characters.

use jolt::{BodySettings, CharacterSettings, Error, GroundState, Motion, Shape, World};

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
