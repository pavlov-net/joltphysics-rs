//! World settings, body identity and stepping.

use jolt::{Activation, BodySettings, Error, Motion, Shape, Workers, World, WorldSettings};

#[test]
fn removed_handles_stay_invalid_when_the_native_sequence_wraps() {
    let mut world = World::with_settings(WorldSettings {
        max_bodies: 1,
        ..Default::default()
    })
    .unwrap();
    let shape = Shape::sphere(1.).unwrap();
    let add = |w: &World| {
        w.add_body(&shape, BodySettings::new([0.; 3], Motion::Dynamic))
            .unwrap()
    };
    let stale = add(&world);
    assert_eq!(world.body_id_from_bits(stale.bits()).as_ref(), Some(&stale));
    // Queue a cache invalidation, then recycle the slot before the next update.
    world
        .set_shape(&stale, &Shape::sphere(1.5).unwrap(), Activation::Activate)
        .unwrap();
    assert!(world.remove(&stale));
    assert!(world.body_id_from_bits(stale.bits()).is_none());
    for _ in 0..255 {
        let id = add(&world);
        assert!(world.remove(&id));
    }
    let replacement = add(&world);
    assert_eq!(stale.bits(), replacement.bits());
    assert_ne!(stale, replacement);
    assert_eq!(
        world.body_id_from_bits(stale.bits()).as_ref(),
        Some(&replacement)
    );
    assert!(!world.remove(&stale));
    assert!(world.contains(&replacement));
    world.step(1.0 / 60.0).unwrap();
    assert!(world.position(&replacement)[1] < 0.);
}

#[test]
fn parallel_queries_observe_layer_filters_and_dormant_pose_updates() {
    #[cfg(jolt_object_layer_u32)]
    let layer = 65_537;
    #[cfg(not(jolt_object_layer_u32))]
    let layer = 2;
    let mut mapping = vec![0; layer as usize + 1];
    mapping[layer as usize] = 1;
    let mut world = World::with_settings(WorldSettings {
        max_bodies: 32,
        broad_phase_layers: mapping,
        collision_pairs: vec![],
        ..Default::default()
    })
    .unwrap();
    let shape = Shape::capsule(0.5, 0.25).unwrap();
    let shared = &world;
    let bodies = std::thread::scope(|scope| {
        let handles: Vec<_> = (0..8)
            .map(|i| {
                let shape = &shape;
                scope.spawn(move || {
                    let start = [i as jolt::Real * 2., 4., 0.];
                    let id = shared
                        .add_body(
                            shape,
                            BodySettings {
                                activation: Activation::DontActivate,
                                layer,
                                ..BodySettings::new(start, Motion::Kinematic)
                            },
                        )
                        .unwrap();
                    shared
                        .set_pose(
                            &id,
                            [start[0], 0., 0.],
                            [0., 0., 0., 1.],
                            Activation::DontActivate,
                        )
                        .unwrap();
                    assert!(!shared.is_active(&id));
                    let down = [0., -8., 0.];
                    assert_eq!(shared.query().cast_ray(start, down).unwrap().body, id);
                    assert!(
                        shared
                            .query()
                            .skip_broad_phase_layers(2)
                            .cast_ray(start, down)
                            .is_none()
                    );
                    id
                })
            })
            .collect();
        handles
            .into_iter()
            .map(|h| h.join().unwrap())
            .collect::<Vec<_>>()
    });
    world.optimize_broad_phase();
    assert_eq!(world.body_count(), 8);
    for body in bodies {
        assert_eq!(world.object_layer(&body), layer);
    }
}

#[test]
fn worker_pool_obeys_the_pair_table_and_rejects_substep_overflow() {
    let mut world = World::with_settings(WorldSettings {
        max_bodies: 32,
        workers: Workers::Threads(2),
        broad_phase_layers: vec![0, 1, 0],
        collision_pairs: vec![(2, 1)],
        ..Default::default()
    })
    .unwrap();
    let shape = Shape::sphere(0.5).unwrap();
    let ignored = world
        .add_body(&shape, BodySettings::new([0.; 3], Motion::Static))
        .unwrap();
    let floor = world
        .add_body(
            &shape,
            BodySettings {
                layer: 2,
                ..BodySettings::new([0.; 3], Motion::Static)
            },
        )
        .unwrap();
    let moving = world
        .add_body(&shape, BodySettings::new([0., 0.99, 0.], Motion::Dynamic))
        .unwrap();
    assert!(matches!(
        world.step_with_substeps(0.01, u16::MAX),
        Err(Error::InvalidTimeStep)
    ));
    world.step_with_substeps(1. / 60., 2).unwrap();
    assert!(world.were_in_contact(&moving, &floor));
    assert!(!world.were_in_contact(&moving, &ignored));
}

#[test]
fn sparse_broad_phase_layers_survive_churn_without_stepping() -> Result<(), Error> {
    let settings = |last_tree| WorldSettings {
        max_bodies: 11,
        max_contact_constraints: 1,
        broad_phase_layers: vec![0, last_tree],
        ..Default::default()
    };
    assert!(matches!(
        World::with_settings(settings(254)),
        Err(Error::InvalidLayer)
    ));
    let mut world = World::with_settings(settings(253))?;
    let shape = Shape::sphere(0.5).unwrap();
    let add = |world: &World, i: usize| {
        world.add_body(
            &shape,
            BodySettings::new([i as jolt::Real, 0., 0.], Motion::Static),
        )
    };
    let mut ids = (0..11)
        .map(|i| add(&world, i))
        .collect::<Result<Vec<_>, _>>()?;
    assert!(matches!(add(&world, 11), Err(Error::BodyLimit)));
    for n in 0..1024 {
        let i = n % ids.len();
        assert!(world.remove(&ids[i]));
        ids[i] = add(&world, i)?;
        world.set_object_layer(&ids[i], 1)?;
    }
    for (i, id) in ids.iter().enumerate() {
        let hit = world
            .query()
            .cast_ray([i as jolt::Real, 2., 0.], [0., -4., 0.])
            .unwrap();
        assert_eq!(&hit.body, id);
    }
    Ok(())
}

#[test]
fn rebuilding_a_deep_broad_phase_preserves_every_leaf() -> Result<(), Error> {
    let mut world = World::new();
    let sphere = Shape::sphere(0.1).unwrap();
    // Midpoint splits remove one extreme point on each axis in turn.
    for exponent in -10..=12 {
        for axis in 0..3 {
            let mut center = [0.; 3];
            center[axis] = (3.0 as jolt::Real).powi(exponent);
            world.add_body(&sphere, BodySettings::new(center, Motion::Static))?;
        }
    }
    world.optimize_broad_phase();
    let enclosing = Shape::sphere(600_000.).unwrap();
    let hits = world.query().collide_shape(&enclosing, [0.; 3]);
    assert_eq!(hits.len(), world.body_count() as usize);
    Ok(())
}

#[test]
fn a_full_contact_buffer_reports_an_error_and_the_world_can_step_again() -> Result<(), Error> {
    let mut world = World::with_settings(WorldSettings {
        max_contact_constraints: 4,
        ..Default::default()
    })?;
    let floor = world.add_box([0., -0.5, 0.], [20., 0.5, 20.], Motion::Static)?;
    let sphere = Shape::sphere(1.).unwrap();
    for i in 0..5 {
        world.add_body(
            &sphere,
            BodySettings::new([3. * i as jolt::Real, 0.95, 0.], Motion::Dynamic),
        )?;
    }
    let dt = 1. / 60.;
    assert!(matches!(
        world.step(dt),
        Err(Error::Update(
            jolt::sys::EPhysicsUpdateError::ContactConstraintsFull
        ))
    ));
    assert!(world.remove(&floor));
    world.step(dt)
}
