//! Vehicles with wheels and tracks.

#![cfg_attr(
    not(feature = "glam"),
    expect(clippy::useless_conversion, reason = "only glam has its own types")
)]

mod common;

use common::run;
use jolt::{
    Activation, AntiRollBar, BodyId, BodySettings, Differential, Drive, Error, Lean, Motion, Real,
    Shape, VehicleSettings, Wheel, WheelCollision, World,
};

fn ground() -> Result<(World, BodyId), Error> {
    let world = World::new();
    let ground = world.add_body(
        &Shape::cuboid([200., 1., 200.])?,
        BodySettings {
            friction: 1.,
            ..BodySettings::new([0., -1., 0.], Motion::Static)
        },
    )?;
    Ok((world, ground))
}

fn chassis(world: &World, half_extents: [f32; 3], mass: f32) -> Result<BodyId, Error> {
    // A low center of mass keeps the vehicle stable.
    let shape = Shape::cuboid(half_extents)?.offset_center_of_mass([0., -half_extents[1], 0.])?;
    world.add_body(
        &shape,
        BodySettings {
            mass: Some(mass),
            ..BodySettings::new([0., 1.2, 0.], Motion::Dynamic)
        },
    )
}

fn wheel(x: f32, z: f32) -> Wheel {
    Wheel {
        position: [x, -0.2, z].into(),
        max_steer_angle: if z > 0. { 0.5 } else { 0. },
        max_hand_brake_torque: if z > 0. { 0. } else { 4000. },
        ..Wheel::default()
    }
}

fn car() -> VehicleSettings {
    let wheels = vec![
        wheel(0.9, 1.5),
        wheel(-0.9, 1.5),
        wheel(0.9, -1.5),
        wheel(-0.9, -1.5),
    ];
    let front = Differential {
        left: Some(0),
        right: Some(1),
        torque: 0.5,
        ..Differential::default()
    };
    let rear = Differential {
        left: Some(2),
        right: Some(3),
        ..front
    };
    VehicleSettings {
        anti_roll_bars: vec![AntiRollBar {
            left: 0,
            right: 1,
            ..AntiRollBar::default()
        }],
        ..VehicleSettings::new(wheels, Drive::wheels(vec![front, rear]))
    }
}

fn position(world: &World, body: &BodyId) -> [Real; 3] {
    <[_; 3]>::from(world.position(body))
}

#[test]
fn a_car_drives_steers_and_brakes_with_each_type_of_wheel_test() -> Result<(), Error> {
    for collision in [
        WheelCollision::Ray,
        WheelCollision::Sphere(0.05),
        WheelCollision::Cylinder,
    ] {
        let (mut world, ground) = ground()?;
        let body = chassis(&world, [0.9, 0.2, 2.], 1500.)?;
        let car = world.add_vehicle(&body, &VehicleSettings { collision, ..car() })?;
        assert_eq!(world.vehicle_of(&body), Some(car.clone()));
        run(&mut world, 60)?;
        for i in 0..4 {
            let wheel = world.vehicle_wheel(&car, i).unwrap();
            let contact = wheel.contact.unwrap();
            assert_eq!(contact.body, Some(ground.clone()));
            let normal: [f32; 3] = contact.normal.into();
            assert!(normal[1] > 0.99, "{normal:?}");
        }
        assert_eq!(world.vehicle_wheel(&car, 4), None);

        world.drive_vehicle(&car, 1., 0., 0., 0.)?;
        run(&mut world, 120)?;
        let [x, _, z] = position(&world, &body);
        assert!(z > 5. && x.abs() < 0.5, "{x} {z}");
        assert!(world.vehicle_gear(&car).unwrap() > 0);
        assert!(world.vehicle_rpm(&car).unwrap() > 1000.);

        world.drive_vehicle(&car, 0.5, 1., 0., 0.)?;
        run(&mut world, 60)?;
        // Right is -X, with Y up and Z forward.
        assert!(position(&world, &body)[0] < x - 0.5);
        assert!(world.vehicle_wheel(&car, 0).unwrap().steer_angle.abs() > 0.1);
        assert_eq!(world.vehicle_wheel(&car, 2).unwrap().steer_angle, 0.);

        world.drive_vehicle(&car, 0., 0., 1., 1.)?;
        run(&mut world, 240)?;
        let velocity: [f32; 3] = world.linear_velocity(&body).into();
        assert!(velocity.iter().all(|v| v.abs() < 0.1), "{velocity:?}");
    }
    Ok(())
}

#[test]
fn a_wheel_at_rest_is_drawn_upright_below_its_suspension() -> Result<(), Error> {
    let (mut world, _) = ground()?;
    let body = chassis(&world, [0.9, 0.2, 2.], 1500.)?;
    let car = world.add_vehicle(&body, &car())?;
    let (at, rotation) = world.vehicle_wheel_pose(&car, 1).unwrap();
    let (at, rotation): ([f32; 3], [f32; 4]) = (at.into(), rotation.into());
    let length = world.vehicle_wheel(&car, 1).unwrap().suspension_length;
    assert_eq!([at[0], at[2]], [-0.9, 1.5]);
    assert!((at[1] - (-0.2 - length)).abs() < 1e-6, "{at:?}");
    assert!(rotation[3].abs() > 0.9999, "{rotation:?}");
    Ok(())
}

#[test]
fn a_manual_gearbox_stays_in_the_chosen_gear() -> Result<(), Error> {
    let (mut world, _) = ground()?;
    let body = chassis(&world, [0.9, 0.2, 2.], 1500.)?;
    let mut settings = car();
    if let Drive::Wheels { transmission, .. } = &mut settings.drive {
        transmission.automatic = false;
    }
    let car = world.add_vehicle(&body, &settings)?;
    world.set_vehicle_gear(&car, -1, 1.)?;
    world.drive_vehicle(&car, 1., 0., 0., 0.)?;
    run(&mut world, 120)?;
    assert_eq!(world.vehicle_gear(&car), Some(-1));
    assert!(position(&world, &body)[2] < -1.);
    for gear in [-2, 6, i32::MIN] {
        assert_eq!(
            world.set_vehicle_gear(&car, gear, 1.),
            Err(Error::InvalidValue)
        );
    }
    Ok(())
}

#[test]
fn a_motorcycle_stays_upright() -> Result<(), Error> {
    let (mut world, _) = ground()?;
    let body = chassis(&world, [0.2, 0.3, 0.6], 240.)?;
    let settings = VehicleSettings::new(
        vec![wheel(0., 0.75), wheel(0., -0.75)],
        Drive::motorcycle(1),
    );
    let bike = world.add_vehicle(&body, &settings)?;
    world.drive_vehicle(&bike, 0.5, 0.1, 0., 0.)?;
    run(&mut world, 180)?;
    let [x, y, z, w]: [f32; 4] = world.rotation(&body).into();
    // The Y component of the up axis.
    let up = 1. - 2. * (x * x + z * z);
    assert!(up > 0.7, "{:?}", [x, y, z, w]);
    assert!(position(&world, &body)[2] > 2.);
    Ok(())
}

#[test]
fn a_tank_drives_and_turns_on_the_spot() -> Result<(), Error> {
    let (mut world, _) = ground()?;
    let body = chassis(&world, [1.5, 0.4, 2.5], 4000.)?;
    let wheels = [1.5, -1.5]
        .into_iter()
        .flat_map(|x| [-2., 0., 2.].map(|z| wheel(x, z)))
        .collect();
    let settings = VehicleSettings::new(wheels, Drive::tracks(vec![0, 1, 2], vec![3, 4, 5]));
    let tank = world.add_vehicle(&body, &settings)?;
    world.drive_tracks(&tank, 1., 1., 1., 0.)?;
    run(&mut world, 120)?;
    let [x, _, z] = position(&world, &body);
    assert!(z > 1. && x.abs() < 0.5, "{x} {z}");
    assert_eq!(
        world.drive_vehicle(&tank, 1., 0., 0., 0.),
        Err(Error::InvalidVehicle)
    );
    world.drive_tracks(&tank, 0., 1., 1., 1.)?;
    run(&mut world, 120)?;
    world.drive_tracks(&tank, 1., -1., 1., 0.)?;
    run(&mut world, 60)?;
    let spin: [f32; 3] = world.angular_velocity(&body).into();
    assert!(spin[1].abs() > 0.1, "{spin:?}");
    Ok(())
}

#[test]
fn a_vehicle_follows_its_own_gravity() -> Result<(), Error> {
    let world = World::new();
    let mut world = world;
    let body = chassis(&world, [0.9, 0.2, 2.], 1500.)?;
    let car = world.add_vehicle(&body, &car())?;
    world.set_vehicle_gravity(&car, Some([5., 0., 0.].into()))?;
    run(&mut world, 60)?;
    let velocity: [f32; 3] = world.linear_velocity(&body).into();
    assert!(velocity[0] > 4. && velocity[1].abs() < 0.1, "{velocity:?}");
    world.set_vehicle_gravity(&car, None)?;
    assert_eq!(world.gravity_factor(&body), 1.);

    // The body keeps its own factor when the vehicle is gone.
    world.set_gravity_factor(&body, 0.5)?;
    world.set_vehicle_gravity(&car, Some([5., 0., 0.].into()))?;
    run(&mut world, 1)?;
    assert_eq!(world.gravity_factor(&body), 0.);
    assert!(world.remove_vehicle(&car));
    assert_eq!(world.gravity_factor(&body), 0.5);
    Ok(())
}

#[test]
fn removing_a_vehicle_or_its_body_invalidates_the_handle() -> Result<(), Error> {
    let (mut world, ground) = ground()?;
    let body = chassis(&world, [0.9, 0.2, 2.], 1500.)?;
    let first = world.add_vehicle(&body, &car())?;
    assert_eq!(world.add_vehicle(&body, &car()), Err(Error::InvalidValue));
    assert_eq!(
        world.set_motion(&body, Motion::Static, Activation::Activate),
        Err(Error::InvalidMotion)
    );
    assert!(world.remove_vehicle(&first));
    assert!(!world.remove_vehicle(&first));
    assert_eq!(world.vehicle_gear(&first), None);
    world.set_motion(&body, Motion::Kinematic, Activation::Activate)?;
    assert_eq!(world.add_vehicle(&body, &car()), Err(Error::InvalidMotion));
    world.set_motion(&body, Motion::Dynamic, Activation::Activate)?;
    let second = world.add_vehicle(&body, &car())?;
    run(&mut world, 60)?;
    // The wheels remember the ground.
    assert!(world.remove(&ground));
    let contact = world.vehicle_wheel(&second, 0).unwrap().contact.unwrap();
    assert_eq!(contact.body, None);
    run(&mut world, 2)?;
    assert!(world.remove(&body));
    assert_eq!(world.vehicle_wheel(&second, 0), None);
    assert_eq!(
        world.drive_vehicle(&second, 1., 0., 0., 0.),
        Err(Error::InvalidVehicle)
    );
    run(&mut world, 2)
}

#[test]
fn vehicles_reject_invalid_settings() -> Result<(), Error> {
    let (mut world, _) = ground()?;
    let body = chassis(&world, [0.9, 0.2, 2.], 1500.)?;
    let mut reject = |change: &dyn Fn(&mut VehicleSettings)| {
        let mut settings = car();
        change(&mut settings);
        assert_eq!(
            world.add_vehicle(&body, &settings),
            Err(Error::InvalidValue),
            "{settings:?}"
        );
    };
    reject(&|s| s.wheels.clear());
    reject(&|s| s.forward = [0.; 3].into());
    reject(&|s| s.anti_roll_bars[0].right = 4);
    reject(&|s| s.wheels[1].radius = 0.);
    reject(&|s| s.wheels[1].suspension_min = f32::NAN);
    reject(&|s| s.wheels[1].longitudinal_friction = Some(vec![[1., 1.], [0., 1.]]));
    reject(&|s| s.collision = WheelCollision::Sphere(0.));
    reject(&|s| {
        s.drive = Drive::wheels(vec![Differential {
            left: Some(0),
            right: Some(4),
            ..Differential::default()
        }]);
    });
    reject(&|s| {
        // The torque adds up to two.
        let axle = Differential {
            left: Some(0),
            right: Some(1),
            ..Differential::default()
        };
        s.drive = Drive::wheels(vec![axle, axle]);
    });
    reject(&|s| {
        if let Drive::Wheels { lean, .. } = &mut s.drive {
            *lean = Some(Lean {
                max_angle: 2.,
                ..Lean::default()
            });
        }
    });
    // Each wheel needs exactly one track.
    reject(&|s| s.drive = Drive::tracks(vec![0, 1], vec![2]));
    reject(&|s| s.drive = Drive::tracks(vec![0, 1], vec![1, 2, 3]));
    reject(&|s| s.drive = Drive::tracks(vec![0, 1, 2, 3], vec![]));
    Ok(())
}

#[test]
fn wheels_find_the_ground_when_the_model_uses_another_up_axis() -> Result<(), Error> {
    for collision in [WheelCollision::Ray, WheelCollision::Sphere(0.05)] {
        let (mut world, ground) = ground()?;
        // Z is up and Y points backward in the space of the body.
        let half = std::f32::consts::FRAC_1_SQRT_2;
        let shape = Shape::cuboid([0.9, 2., 0.2])?.offset_center_of_mass([0., 0., -0.2])?;
        let body = world.add_body(
            &shape,
            BodySettings {
                mass: Some(1500.),
                ..BodySettings::new([0., 1.2, 0.], Motion::Dynamic)
            },
        )?;
        world.set_rotation(&body, [-half, 0., 0., half])?;
        let mut settings = VehicleSettings {
            up: [0., 0., 1.].into(),
            forward: [0., -1., 0.].into(),
            collision,
            ..car()
        };
        for wheel in &mut settings.wheels {
            let [x, y, z]: [f32; 3] = wheel.position.into();
            wheel.position = [x, -z, y].into();
            wheel.suspension_direction = [0., 0., -1.].into();
            wheel.steering_axis = [0., 0., 1.].into();
            wheel.forward = [0., -1., 0.].into();
        }
        // The default up axis is now parallel to forward.
        assert_eq!(
            world.add_vehicle(&body, &settings),
            Err(Error::InvalidValue)
        );
        for wheel in &mut settings.wheels {
            wheel.up = [0., 0., 1.].into();
        }
        let car = world.add_vehicle(&body, &settings)?;
        run(&mut world, 60)?;
        for i in 0..4 {
            let contact = world.vehicle_wheel(&car, i).unwrap().contact;
            assert_eq!(contact.unwrap().body, Some(ground.clone()));
        }
        world.drive_vehicle(&car, 1., 0., 0., 0.)?;
        run(&mut world, 60)?;
        assert!(position(&world, &body)[2] > 0.5);
    }
    Ok(())
}
