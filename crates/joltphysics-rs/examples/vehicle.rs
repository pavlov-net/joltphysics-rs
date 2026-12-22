//! Drives a car across a floor, then brakes.

#![cfg_attr(
    not(feature = "glam"),
    expect(clippy::useless_conversion, reason = "only glam has its own types")
)]
#![expect(clippy::print_stdout, reason = "example output")]

use jolt::{
    BodySettings, Differential, Drive, Error, Motion, Shape, VehicleSettings, Wheel, World,
};

fn main() -> Result<(), Error> {
    let mut world = World::new();
    world.add_body(
        &Shape::cuboid([100.0, 1.0, 100.0])?,
        BodySettings {
            // The wheels would spin on a floor with the default friction.
            friction: 1.0,
            ..BodySettings::new([0.0, -1.0, 0.0], Motion::Static)
        },
    )?;

    // The vehicle drives along Z. A low center of mass stops it from rolling over.
    let chassis = Shape::cuboid([0.9, 0.2, 2.0])?.offset_center_of_mass([0.0, -0.2, 0.0])?;
    let body = world.add_body(
        &chassis,
        BodySettings {
            mass: Some(1500.0),
            ..BodySettings::new([0.0, 1.0, 0.0], Motion::Dynamic)
        },
    )?;

    // Left is +X. The front wheels steer and the rear wheels are driven.
    let wheels = [(0.9, 1.5), (-0.9, 1.5), (0.9, -1.5), (-0.9, -1.5)]
        .map(|(x, z)| Wheel {
            position: [x, -0.1, z].into(),
            max_steer_angle: if z > 0.0 { 0.6 } else { 0.0 },
            ..Wheel::default()
        })
        .to_vec();
    let rear = Differential {
        left: Some(2),
        right: Some(3),
        ..Differential::default()
    };
    let settings = VehicleSettings::new(wheels, Drive::wheels(vec![rear]));
    let car = world.add_vehicle(&body, &settings)?;

    for (action, throttle, steering, brake) in [
        ("accelerate", 1.0, 0.0, 0.0),
        ("turn right", 0.2, 0.3, 0.0),
        ("brake", 0.0, 0.0, 1.0),
    ] {
        world.drive_vehicle(&car, throttle, steering, brake, 0.0)?;
        for _ in 0..120 {
            world.step(1.0 / 60.0)?;
        }
        let position = world.position(&body);
        println!(
            "{action}: x = {:.1} m, z = {:.1} m, gear {}, {:.0} rpm",
            position[0],
            position[2],
            world.vehicle_gear(&car).unwrap_or(0),
            world.vehicle_rpm(&car).unwrap_or(0.0),
        );
    }
    Ok(())
}
