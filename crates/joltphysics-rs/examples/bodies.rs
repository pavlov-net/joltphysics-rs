//! Drops a ball and a cloth onto a floor.

#![expect(clippy::print_stdout, reason = "example output")]

use jolt::{Motion, SoftBodyVertex, World};

fn main() -> Result<(), jolt::Error> {
    let mut world = World::new();
    let floor = world.add_box([0.0, -0.5, 0.0], [5.0, 0.5, 5.0], Motion::Static)?;
    let ball = world.add_sphere([1.0, 2.0, 0.0], 0.5, Motion::Dynamic)?;
    let vertices = [
        [-0.5, 0.0, -0.5],
        [-0.5, 0.0, 0.5],
        [0.5, 0.0, 0.5],
        [0.5, 0.0, -0.5],
    ]
    .map(|position| SoftBodyVertex::new(position, 1.0));
    let cloth = world.add_cloth([-1.0, 1.5, 0.0], &vertices, &[[0, 1, 2], [0, 2, 3]])?;
    let mut touched_floor = false;
    for _ in 0..120 {
        world.step(1.0 / 60.0)?;
        touched_floor |= world.were_in_contact(&ball, &floor);
    }
    let ball_y = world.position(&ball)[1];
    let cloth_y = world.position(&cloth)[1];
    println!("Sphere center at {ball_y:.3} m, cloth center at {cloth_y:.3} m");
    assert!(touched_floor);
    assert!((0.45..0.55).contains(&ball_y));
    assert!((-0.05..0.05).contains(&cloth_y));
    world
        .with_soft_body_vertices(&cloth, |points| {
            assert_eq!(points.len(), vertices.len());
            assert!(
                points
                    .iter()
                    .all(|p| (jolt::Real::from(p.position[1]) + cloth_y).abs() < 0.05
                        && p.inverse_mass == 1.0)
            );
        })
        .unwrap();
    world.remove(&cloth);
    world.remove(&ball);
    world.remove(&floor);
    Ok(())
}
