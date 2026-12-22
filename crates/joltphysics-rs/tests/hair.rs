//! Hair simulation on the CPU.

use jolt::{
    BodySettings, CpuHair, Error, Groom, GroomSettings, HairError, HairMaterial, HairVertex,
    JointWeight, Motion, Scalp, ScalpSkin, Shape, World, WorldSettings,
};

const STEP: f32 = 1. / 60.;
const IDENTITY: [f32; 16] = [
    1., 0., 0., 0., 0., 1., 0., 0., 0., 0., 1., 0., 0., 0., 0., 1.,
];

/// Simulates every strand.
fn settings(bend_compliance: f32) -> GroomSettings {
    GroomSettings {
        materials: vec![HairMaterial {
            bend_compliance,
            simulated_fraction: 1.,
            ..Default::default()
        }],
        ..Default::default()
    }
}

/// Keeps the rest pose, which follows the scalp.
fn stiff() -> HairMaterial {
    HairMaterial {
        collision: false,
        rest_pose: 1.0.into(),
        rest_pose_follows_scalp: 1.0.into(),
        simulated_fraction: 1.,
        ..Default::default()
    }
}

fn hair(strands: &[&[[f32; 3]]], settings: &GroomSettings) -> CpuHair {
    CpuHair::new(Groom::new(strands, settings).unwrap()).unwrap()
}

/// Jolt compresses rotations to 32 bits.
fn assert_near(actual: &[[f32; 3]], expected: &[[f32; 3]]) {
    assert_eq!(actual.len(), expected.len());
    for (a, b) in actual.iter().zip(expected) {
        let near = a.iter().zip(b).all(|(a, b)| (a - b).abs() < 2e-3);
        assert!(near, "{actual:?} differs from {expected:?}");
    }
}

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
    let mut default_layer = hair(&[&strand], &settings(1e-4));
    assert!(matches!(
        default_layer.step(&world, STEP),
        Err(Error::InvalidLayer)
    ));
    let mut hair = hair(
        &[&strand],
        &GroomSettings {
            layer: 0,
            ..settings(1e-4)
        },
    );
    hair.step(&world, STEP).unwrap();
    let p = hair.positions().unwrap();
    assert_eq!(p[0], strand[0]);
    assert!(p[2][1] > 0.);
}

#[test]
fn short_steps_accumulate_across_a_pause() {
    let world = World::new();
    let strand = [[0., 0., 0.], [0.1, 0., 0.], [0.2, 0., 0.]];
    let mut split = hair(&[&strand], &settings(1e-4));
    assert_eq!(split.positions(), None);
    split.step(&world, 0.001).unwrap();
    assert_eq!(split.positions().unwrap(), strand);
    split.step(&world, 0.).unwrap();
    split.step(&world, 0.001).unwrap();

    let mut single = hair(&[&strand], &settings(1e-4));
    single.step(&world, 0.002).unwrap();
    assert!(single.positions().unwrap()[2][1] < 0.);
    assert_eq!(split.positions(), single.positions());
}

#[test]
fn strands_that_are_not_simulated_follow_their_neighbors() {
    let world = World::new();
    let strands: Vec<[[f32; 3]; 4]> = (0..20)
        .map(|i| std::array::from_fn(|j| [0.05 * j as f32, 0., 0.01 * i as f32]))
        .collect();
    let strands: Vec<&[[f32; 3]]> = strands.iter().map(<[_; 4]>::as_slice).collect();
    let mut settings = settings(1e-4);
    settings.materials[0].simulated_fraction = 0.1;
    let mut hair = hair(&strands, &settings);
    hair.step(&world, 0.).unwrap();
    assert_near(hair.positions().unwrap(), &strands.concat());
    for _ in 0..10 {
        hair.step(&world, STEP).unwrap();
    }
    for strand in hair.positions().unwrap().chunks(4) {
        assert!(strand[3][1] < -1e-3, "{strand:?}");
    }
}

#[test]
fn vertices_follow_the_guides_that_they_name() {
    let world = World::new();
    let left = [[0., 0., 0.], [0.1, 0., 0.], [0.2, 0., 0.]];
    let right = left.map(|[x, y, _]| [x, y, 0.1]);
    let vertices = [
        HairVertex {
            position: [0.2, 0., 0.05],
            guides: [Some(2), Some(5), None],
        },
        HairVertex {
            position: [0., 0.01, 0.],
            guides: [None, Some(0), None],
        },
    ];
    // Only the guide on the right falls.
    let groom = Groom::with_guides(
        &[&left, &right],
        &vertices,
        &GroomSettings {
            materials: vec![stiff(), settings(1e-4).materials.remove(0)],
            strand_materials: vec![0, 1],
            ..Default::default()
        },
    )
    .unwrap();
    let mut hair = CpuHair::new(groom).unwrap();
    hair.step(&world, 0.).unwrap();
    assert_near(
        hair.positions().unwrap(),
        &vertices.map(|vertex| vertex.position),
    );
    for _ in 0..10 {
        hair.step(&world, STEP).unwrap();
    }
    let p = hair.positions().unwrap();
    assert!(p[0][1] < -1e-3, "{p:?}");
    assert_near(&p[1..], &[vertices[1].position]);
}

#[test]
fn hair_stays_behind_as_its_head_moves_and_jumps_with_a_reset() {
    let world = World::new();
    let strand = [[0., 0., 0.], [0., -0.1, 0.], [0., -0.2, 0.]];
    let mut hair = hair(&[&strand], &settings(1e-4));
    hair.step(&world, STEP).unwrap();
    hair.set_transform([0.05, 0., 0.], [0., 0., 0., 1.])
        .unwrap();
    hair.step(&world, STEP).unwrap();
    // Positions are relative to the head.
    let p = hair.positions().unwrap();
    assert_eq!(p[0], strand[0]);
    assert!(p[2][0] < -0.01, "{p:?}");

    hair.set_transform([10., 0., 0.], [0., 0., 0., 1.]).unwrap();
    hair.reset();
    hair.step(&world, 0.).unwrap();
    hair.step(&world, 0.002).unwrap();
    assert_near(hair.positions().unwrap(), &strand);
    assert!(matches!(
        hair.set_transform([jolt::Real::NAN, 0., 0.], [0., 0., 0., 1.]),
        Err(Error::InvalidPosition)
    ));
    assert!(matches!(
        hair.set_transform([0.; 3], [0.; 4]),
        Err(Error::InvalidRotation)
    ));
}

/// Every vertex follows one joint.
fn skin(inverse_bind: [f32; 16], joint: u32, weights: usize) -> Option<ScalpSkin> {
    Some(ScalpSkin {
        inverse_binds: vec![inverse_bind],
        weights: vec![JointWeight { joint, weight: 1. }; weights],
    })
}

fn scalp() -> Scalp {
    Scalp {
        vertices: vec![[-1., 0., -1.], [-1., 0., 1.], [1., 0., -1.], [1., 0., 1.]],
        // The first triangle has no area.
        triangles: vec![[0, 0, 1], [0, 1, 2], [2, 1, 3]],
        skin: None,
    }
}

#[test]
fn joints_move_the_roots_with_the_scalp() {
    let world = World::new();
    // The rest pose of the joint is one meter up.
    let mut inverse_bind = IDENTITY;
    inverse_bind[13] = -1.;
    let scalp = Scalp {
        skin: skin(inverse_bind, 0, 4),
        ..scalp()
    };
    // The strand attaches to the scalp below it, and keeps its distance.
    let strand = [[0.2, 0.01, 0.2], [0.2, 0.1, 0.2], [0.2, 0.2, 0.2]];
    let groom = Groom::new(
        &[&strand],
        &GroomSettings {
            materials: vec![stiff()],
            scalp: Some(scalp),
            ..Default::default()
        },
    )
    .unwrap();
    assert!((groom.scalp_distance() - 0.01).abs() < 1e-6);
    let mut hair = CpuHair::new(groom).unwrap();
    hair.step(&world, 0.).unwrap();
    assert_near(hair.positions().unwrap(), &strand);

    // Turn the joint around its x axis, and move it.
    let turned = [
        1., 0., 0., 0., 0., 0., 1., 0., 0., -1., 0., 0., 5., 0., 0., 1.,
    ];
    hair.set_joints(&[turned]).unwrap();
    hair.step(&world, STEP).unwrap();
    let expected = strand.map(|[x, y, z]| [x + 5., -z, y - 1.]);
    assert_near(hair.positions().unwrap(), &expected);

    assert!(matches!(hair.set_joints(&[]), Err(Error::InvalidValue)));
    assert!(matches!(
        hair.set_joints(&[[f32::NAN; 16]]),
        Err(Error::InvalidValue)
    ));
}

#[test]
fn invalid_grooms_are_rejected() {
    let good = [[0., 0., 0.], [0.1, 0., 0.], [0.2, 0., 0.]];
    let error = |strands: &[&[[f32; 3]]], settings: &GroomSettings| {
        Groom::new(strands, settings).expect_err("invalid groom")
    };
    let default = GroomSettings::default();

    let strands: [&[[f32; 3]]; 4] = [
        &good[..1],
        &[good[0], good[0]],
        &[good[0], [f32::NAN, 0., 0.]],
        &[good[0], [f32::MAX, 0., 0.]],
    ];
    for strand in strands {
        assert_eq!(error(&[&good, strand], &default), HairError::InvalidStrand);
    }
    assert_eq!(error(&[], &default), HairError::InvalidStrand);
    // Rounding removes the padding at this distance.
    let far = [[1e9, 1e9, 1e9], [1e9, 1.1e9, 1e9]];
    assert_eq!(error(&[&far], &default), HairError::InvalidStrand);
    let long: Vec<_> = (0..256).map(|i| [i as f32, 0., 0.]).collect();
    assert_eq!(error(&[&long], &default), HairError::InvalidStrand);

    let material = |change: fn(&mut HairMaterial)| {
        let mut material = HairMaterial::default();
        change(&mut material);
        GroomSettings {
            materials: vec![material],
            ..Default::default()
        }
    };
    let materials = [
        material(|m| m.bend_compliance = -1.),
        material(|m| m.friction = f32::NAN),
        material(|m| m.bend_multipliers[3] = f32::INFINITY),
        material(|m| m.inertia_multiplier = 0.),
        material(|m| m.simulated_fraction = 1.1),
        material(|m| m.rest_pose.tip = 1.1),
        material(|m| m.radius.end = m.radius.start),
        material(|m| m.gravity_factor.root = f32::NAN),
        GroomSettings {
            materials: vec![],
            ..Default::default()
        },
        GroomSettings {
            strand_materials: vec![1],
            ..Default::default()
        },
        GroomSettings {
            strand_materials: vec![0, 0],
            ..Default::default()
        },
    ];
    for settings in materials {
        assert_eq!(error(&[&good], &settings), HairError::InvalidMaterial);
    }

    let general: [fn(&mut GroomSettings); 6] = [
        |s| s.max_step = 0.,
        |s| s.max_step = f32::NAN,
        |s| s.iterations_per_second = u32::MAX,
        // The longest step has less than half an iteration.
        |s| (s.iterations_per_second, s.max_step) = (60, 1. / 144.),
        |s| s.grid_size = [1, 32, 32],
        |s| s.grid_size = [2048; 3],
    ];
    for change in general {
        let mut settings = GroomSettings::default();
        change(&mut settings);
        assert_eq!(error(&[&good], &settings), HairError::InvalidSettings);
    }

    let scalps: [fn(&mut Scalp); 3] = [
        |s| s.triangles.truncate(1),
        |s| s.triangles[1] = [0, 1, 4],
        |s| s.vertices[3] = [f32::NAN; 3],
    ];
    let mut scalps: Vec<_> = scalps
        .iter()
        .map(|change| {
            let mut scalp = scalp();
            change(&mut scalp);
            scalp
        })
        .collect();
    for skin in [
        skin(IDENTITY, 1, 4),
        skin(IDENTITY, 0, 5),
        skin(IDENTITY, 0, 0),
        skin([0.; 16], 0, 4),
    ] {
        scalps.push(Scalp { skin, ..scalp() });
    }
    for scalp in scalps {
        let settings = GroomSettings {
            scalp: Some(scalp),
            ..Default::default()
        };
        assert_eq!(error(&[&good], &settings), HairError::InvalidScalp);
    }

    let vertex = |position, guides| [HairVertex { position, guides }];
    let vertices = [
        vertex([0.; 3], [None; 3]),
        vertex([0.; 3], [Some(0), Some(3), None]),
        vertex([f32::NAN, 0., 0.], [Some(0), None, None]),
    ];
    for vertices in vertices.iter().map(<[_; 1]>::as_slice).chain([&[][..]]) {
        let groom = Groom::with_guides(&[&good], vertices, &default);
        assert_eq!(
            groom.expect_err("invalid vertices"),
            HairError::InvalidVertex
        );
    }
}
