//! Ragdolls, their poses and motors.

#![cfg_attr(
    not(feature = "glam"),
    expect(clippy::useless_conversion, reason = "only glam has its own types")
)]

mod common;

use common::run;
use jolt::{
    Activation, BodySettings, Error, Joint, JointLimits, JointPose, Motion, Ragdoll, RagdollPart,
    RagdollPose, Real, Shape, World,
};

/// A chain of capsules that hangs down from the origin.
fn chain(count: usize) -> Result<Vec<RagdollPart>, Error> {
    let shape = Shape::capsule(0.2, 0.1)?;
    let part = |i: usize| {
        let y = -0.6 * i as Real;
        RagdollPart {
            parent: i.checked_sub(1),
            shape: shape.clone(),
            body: BodySettings {
                user_data: i as u64,
                ..BodySettings::new([0., y, 0.], Motion::Dynamic)
            },
            joint: (i > 0).then(|| {
                Joint::swing_twist(
                    [0., y + 0.3, 0.],
                    [0., -1., 0.],
                    [1., 0., 0.],
                    [1.; 2],
                    JointLimits::new(-0.5, 0.5),
                )
            }),
        }
    };
    Ok((0..count).map(part).collect())
}

fn joints(pose: &RagdollPose, count: usize) -> Vec<JointPose> {
    let mut joints = vec![JointPose::default(); count];
    pose.joints(&mut joints);
    joints
}

#[test]
fn a_ragdoll_starts_in_the_given_pose() -> Result<(), Error> {
    let ragdoll = Ragdoll::new(&chain(3)?, true)?;
    let mut pose = ragdoll.rest_pose();
    let mut expected = joints(&pose, 3);
    for (i, joint) in expected.iter().enumerate() {
        let y = if i == 0 { 0. } else { -0.6 };
        assert!((joint.translation[1] - y).abs() < 1e-6, "{joint:?}");
    }
    // Bend the second joint by 0.4 around X.
    expected[1].rotation = [0.2_f32.sin(), 0., 0., 0.2_f32.cos()];
    pose.set_joints(&expected)?;
    pose.set_origin([5., 6., 7.])?;
    let mut world = World::new();
    let id = world.add_ragdoll(&pose, Activation::Activate)?;
    let bodies = world.ragdoll_bodies(&id).unwrap().to_vec();
    assert_eq!(bodies.len(), 3);
    assert_eq!(<[_; 3]>::from(world.position(&bodies[0])), [5., 6., 7.]);
    for (i, body) in bodies.iter().enumerate() {
        assert_eq!(world.user_data(body), i as u64);
        assert_eq!(world.ragdoll_of(body), Some(id.clone()));
    }

    let mut actual = ragdoll.rest_pose();
    world.ragdoll_pose(&id, &mut actual)?;
    assert_eq!(<[_; 3]>::from(actual.origin()), [5., 6., 7.]);
    for (a, b) in joints(&actual, 3).iter().zip(&expected) {
        let values = |j: &JointPose| [&j.rotation[..], &j.translation[..]].concat();
        for (a, b) in values(a).iter().zip(values(b)) {
            assert!((a - b).abs() < 1e-5, "{actual:?}");
        }
    }
    let matrices = actual.matrices();
    assert!((matrices[1][13] + 0.6).abs() < 1e-5, "{matrices:?}");
    assert!(matrices[2][14].abs() > 0.1, "{matrices:?}");
    Ok(())
}

#[test]
fn motors_pull_a_ragdoll_towards_a_pose() -> Result<(), Error> {
    let ragdoll = Ragdoll::new(&chain(3)?, true)?;
    let mut target = ragdoll.rest_pose();
    let mut bent = joints(&target, 3);
    bent[1].rotation = [0.25_f32.sin(), 0., 0., 0.25_f32.cos()];
    target.set_joints(&bent)?;
    let mut world = World::new();
    world.set_gravity([0.; 3])?;
    let id = world.add_ragdoll(&ragdoll.rest_pose(), Activation::DontActivate)?;
    assert_eq!(world.active_bodies().count(), 0);
    world.drive_ragdoll(&id, &target)?;
    assert_eq!(world.active_bodies().count(), 3);
    run(&mut world, 180)?;
    let mut pose = ragdoll.rest_pose();
    world.ragdoll_pose(&id, &mut pose)?;
    let rotation = joints(&pose, 3)[1].rotation;
    assert!((rotation[0] - bent[1].rotation[0]).abs() < 0.02, "{pose:?}");
    Ok(())
}

#[test]
fn a_kinematic_ragdoll_follows_an_animation() -> Result<(), Error> {
    let mut parts = chain(2)?;
    for part in &mut parts {
        part.body.motion = Motion::Kinematic;
    }
    let ragdoll = Ragdoll::new(&parts, false)?;
    let mut world = World::new();
    let mut pose = ragdoll.rest_pose();
    let id = world.add_ragdoll(&pose, Activation::Activate)?;
    pose.set_origin([0.5, 0., 0.])?;
    world.move_ragdoll(&id, &pose, 0.5)?;
    run(&mut world, 30)?;
    for body in world.ragdoll_bodies(&id).unwrap() {
        let [x, ..]: [_; 3] = world.position(body).into();
        assert!((x - 0.5).abs() < 1e-3, "{x}");
    }
    pose.set_origin([9., 0., 0.])?;
    world.set_ragdoll_pose(&id, &pose)?;
    let root = &world.ragdoll_bodies(&id).unwrap()[0];
    assert_eq!(<[_; 3]>::from(world.position(root)), [9., 0., 0.]);
    let root = root.clone();
    assert_eq!(
        world.set_motion(&root, Motion::Static, Activation::Activate),
        Err(Error::InvalidMotion)
    );
    Ok(())
}

#[test]
fn removing_a_body_releases_the_rest_of_a_ragdoll() -> Result<(), Error> {
    let ragdoll = Ragdoll::new(&chain(4)?, true)?;
    let pose = ragdoll.rest_pose();
    let mut world = World::new();
    let first = world.add_ragdoll(&pose, Activation::Activate)?;
    let second = world.add_ragdoll(&pose, Activation::Activate)?;
    assert_eq!((world.body_count(), world.joint_count()), (8, 6));
    run(&mut world, 5)?;

    let bodies = world.ragdoll_bodies(&first).unwrap().to_vec();
    assert!(world.remove(&bodies[1]));
    assert_eq!(world.ragdoll_bodies(&first), None);
    assert_eq!(world.ragdoll_of(&bodies[0]), None);
    assert_eq!((world.body_count(), world.joint_count()), (7, 4));
    run(&mut world, 5)?;
    assert_eq!(
        world.set_ragdoll_pose(&first, &pose),
        Err(Error::InvalidRagdoll)
    );

    let joint = world.ragdoll_joints(&second).unwrap()[2].clone().unwrap();
    assert!(world.remove_joint(&joint));
    world.drive_ragdoll(&second, &pose)?;
    run(&mut world, 5)?;
    assert!(world.remove_ragdoll(&second));
    assert!(!world.remove_ragdoll(&second));
    assert_eq!((world.body_count(), world.joint_count()), (3, 1));
    // One ragdoll is still alive when its world goes away.
    world.add_ragdoll(&pose, Activation::Activate)?;
    run(&mut world, 5)
}

#[test]
fn parts_only_ignore_their_parents() -> Result<(), Error> {
    let mut parts = chain(3)?;
    for part in &mut parts {
        part.joint = None;
        part.body.position = [0.; 3].into();
    }
    let ragdoll = Ragdoll::new(&parts, false)?;
    let mut world = World::new();
    world.set_gravity([0.; 3])?;
    let id = world.add_ragdoll(&ragdoll.rest_pose(), Activation::Activate)?;
    run(&mut world, 1)?;
    let bodies = world.ragdoll_bodies(&id).unwrap();
    assert!(!world.were_in_contact(&bodies[0], &bodies[1]));
    assert!(!world.were_in_contact(&bodies[1], &bodies[2]));
    assert!(world.were_in_contact(&bodies[0], &bodies[2]));
    Ok(())
}

#[test]
fn ragdolls_reject_invalid_parts_and_poses() -> Result<(), Error> {
    let reject = |change: &dyn Fn(&mut Vec<RagdollPart>), error| {
        let mut parts = chain(3).unwrap();
        change(&mut parts);
        assert_eq!(Ragdoll::new(&parts, true), Err(error));
    };
    reject(&|parts| parts.clear(), Error::InvalidValue);
    reject(&|parts| parts[1].parent = Some(1), Error::InvalidValue);
    reject(&|parts| parts[1].parent = None, Error::InvalidValue);
    reject(
        &|parts| parts[2].body.motion = Motion::Static,
        Error::InvalidMotion,
    );
    reject(
        &|parts| parts[2].joint = Some(Joint::gear([1., 0., 0.], [1., 0., 0.], 1.)),
        Error::InvalidJoint,
    );

    let ragdoll = Ragdoll::new(&chain(2)?, true)?;
    let mut pose = ragdoll.rest_pose();
    assert_eq!(
        pose.set_joints(&[JointPose::default()]),
        Err(Error::InvalidValue)
    );
    let mut bad = [JointPose::default(); 2];
    bad[1].rotation = [0.; 4];
    assert_eq!(pose.set_joints(&bad), Err(Error::InvalidRotation));

    let mut world = World::with_settings(jolt::WorldSettings {
        max_bodies: 3,
        ..Default::default()
    })?;
    let id = world.add_ragdoll(&pose, Activation::Activate)?;
    assert_eq!(
        world.add_ragdoll(&pose, Activation::Activate),
        Err(Error::BodyLimit)
    );
    assert_eq!(world.body_count(), 2);
    let other = Ragdoll::new(&chain(2)?, true)?.rest_pose();
    assert_eq!(
        world.set_ragdoll_pose(&id, &other),
        Err(Error::InvalidValue)
    );
    Ok(())
}
