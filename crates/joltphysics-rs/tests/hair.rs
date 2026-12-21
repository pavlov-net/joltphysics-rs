//! CPU hair simulation.

use jolt::{BodySettings, CpuHair, Error, Motion, Shape, World, WorldSettings};

#[test]
fn a_single_layer_world_collides_hair_with_a_convex_hull_on_that_layer() {
    let world = World::with_settings(WorldSettings {
        broad_phase_layers: vec![0],
        collision_pairs: vec![(0, 0)],
        ..Default::default()
    })
    .unwrap();
    let floor = Shape::convex_hull(&[
        [-1., 0., -1.],
        [-1., 0., 1.],
        [1., 0., -1.],
        [1., 0., 1.],
        [-1., -1., -1.],
        [-1., -1., 1.],
        [1., -1., -1.],
        [1., -1., 1.],
    ])
    .unwrap();
    world
        .add_body(&floor, BodySettings::new([0.; 3], Motion::Static))
        .unwrap();

    let strand = [[0., 0.01, 0.], [0.04, 0., 0.], [0.08, -0.01, 0.]];
    let mut default_layer = CpuHair::new(&[&strand], 1e-4).unwrap();
    assert!(matches!(
        default_layer.step(&world, 1. / 60.),
        Err(Error::InvalidLayer)
    ));
    let mut hair = CpuHair::with_layer(&[&strand], 1e-4, 0).unwrap();
    hair.step(&world, 1. / 60.).unwrap();
    hair.with_positions(|p| {
        assert_eq!(p[0], strand[0]);
        assert!(p[2][1] > 0.);
    })
    .unwrap();
}

#[test]
fn short_steps_accumulate_across_a_pause() {
    let world = World::new();
    let strand = [[0., 0., 0.], [0.1, 0., 0.], [0.2, 0., 0.]];
    let mut split = CpuHair::new(&[&strand], 1e-4).unwrap();
    split.step(&world, 0.001).unwrap();
    split.with_positions(|p| assert_eq!(p, strand)).unwrap();
    split.step(&world, 0.).unwrap();
    split.step(&world, 0.001).unwrap();

    let mut single = CpuHair::new(&[&strand], 1e-4).unwrap();
    single.step(&world, 0.002).unwrap();
    let tip = |hair: &mut CpuHair| hair.with_positions(|p| p[2]).unwrap();
    let expected = tip(&mut single);
    assert!(expected[1] < 0.);
    assert_eq!(tip(&mut split), expected);
}
