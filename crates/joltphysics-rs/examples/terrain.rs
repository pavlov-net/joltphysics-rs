//! Builds a height field, then casts rays and sweeps shapes against it.

#![expect(clippy::print_stdout, reason = "example output")]

use jolt::{BodySettings, Motion, Shape, World};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut world = World::new();

    let heights: [f32; 64] = std::array::from_fn(|i| (i % 8) as f32 * 0.25);
    let terrain = Shape::height_field(&heights, 8, [-3.0, 0.0, -3.0], [1.0; 3])?;
    let ground = world.add_body(&terrain, BodySettings::new([0.0; 3], Motion::Static))?;

    let capsule = Shape::capsule(0.5, 0.25)?;
    let start = [0.0, 4.0, 0.0];
    let body = world.add_body(&capsule, BodySettings::new(start, Motion::Kinematic))?;

    world.optimize_broad_phase();

    let cast = world.query().exclude(&body);
    let down = [0.0, -5.0, 0.0];

    let surface = cast.cast_ray(start, down).expect("surface below origin");
    let sweep = cast
        .cast_shape_where(&capsule, start, down, |hit| hit.body == ground)
        .expect("capsule reaches terrain");

    assert_eq!(surface.body, ground);
    assert!(sweep.fraction < surface.fraction);

    println!(
        "Surface at y = {:.3}, capsule travel = {:.3} m",
        surface.position[1],
        5.0 * sweep.fraction
    );
    Ok(())
}
