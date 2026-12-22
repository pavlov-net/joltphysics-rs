//! Poses an arm with motors, then lets it go limp.

#![expect(clippy::print_stdout, reason = "example output")]

use jolt::{
    Activation, BodySettings, Error, Joint, JointAxis, JointLimits, JointPose, Motion, Motor,
    MotorMode, Ragdoll, RagdollPart, Real, Shape, Spring, World,
};

fn main() -> Result<(), Error> {
    // The shoulder is fixed in place. The upper arm and forearm hang down from it.
    let shoulder = RagdollPart {
        parent: None,
        shape: Shape::sphere(0.1)?,
        body: BodySettings::new([0.0, 2.0, 0.0], Motion::Kinematic),
        joint: None,
    };
    let limb = |parent, y: Real| -> Result<_, Error> {
        Ok(RagdollPart {
            parent: Some(parent),
            shape: Shape::capsule(0.1, 0.05)?,
            body: BodySettings::new([0.0, y, 0.0], Motion::Dynamic),
            joint: Some(Joint::swing_twist(
                [0.0, y + 0.15, 0.0],
                [0.0, -1.0, 0.0],
                [1.0, 0.0, 0.0],
                [2.0, 2.0],
                JointLimits::new(-0.5, 0.5),
            )),
        })
    };
    let ragdoll = Ragdoll::new(&[shoulder, limb(0, 1.75)?, limb(1, 1.4)?], true)?;

    let mut world = World::new();
    let mut pose = ragdoll.rest_pose();
    let arm = world.add_ragdoll(&pose, Activation::Activate)?;
    let hand = world.ragdoll_bodies(&arm).expect("new ragdoll")[2].clone();
    let motors = |world: &mut World, mode| -> Result<(), Error> {
        let joints = world.ragdoll_joints(&arm).expect("live ragdoll").to_vec();
        // The default spring is too soft to lift an arm.
        let spring = Spring::Frequency {
            hertz: 15.0,
            damping: 1.0,
        };
        let motor = Motor {
            spring,
            ..Motor::default()
        };
        for joint in joints.iter().flatten() {
            for axis in [JointAxis::Swing, JointAxis::Twist] {
                world.set_joint_motor(joint, axis, mode, motor)?;
            }
        }
        Ok(())
    };

    // Bend the elbow by a right angle around X.
    let mut joints = [JointPose::default(); 3];
    pose.joints(&mut joints);
    let half = std::f32::consts::FRAC_PI_4;
    joints[2].rotation = [half.sin(), 0.0, 0.0, half.cos()];
    pose.set_joints(&joints)?;
    motors(&mut world, MotorMode::Position)?;
    world.drive_ragdoll(&arm, &pose)?;
    for _ in 0..120 {
        world.step(1.0 / 60.0)?;
    }
    println!("Bent: hand at {:?}", world.position(&hand));

    motors(&mut world, MotorMode::Off)?;
    for _ in 0..600 {
        world.step(1.0 / 60.0)?;
    }
    println!("Limp: hand at {:?}", world.position(&hand));
    Ok(())
}
