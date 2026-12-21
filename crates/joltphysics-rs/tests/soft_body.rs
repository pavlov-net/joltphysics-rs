//! Soft body meshes and instances.

use jolt::{
    Bend, Error, SoftBodyConstraints, SoftBodyMesh, SoftBodySettings, SoftBodyVertex, Tetrahedron,
    World,
};

#[test]
fn shared_tetrahedral_mesh_has_independent_pressure_and_vertex_state() -> Result<(), Error> {
    let mut world = World::new();
    world.set_gravity([0.; 3])?;
    let vertices = [[0., 0., 0.], [1., 0., 0.], [0., 1., 0.], [0., 0., 1.]]
        .map(|v| SoftBodyVertex::new(v, 1.));
    let faces = [[1, 2, 3], [0, 2, 1], [0, 1, 3], [0, 3, 2]];
    let mesh = SoftBodyMesh::new(
        &vertices,
        &faces,
        SoftBodyConstraints {
            stretch_compliance: 0.1,
            shear_compliance: 0.1,
            bend: Bend::Dihedral(0.1),
            volumes: &[Tetrahedron {
                vertices: [0, 1, 2, 3],
                compliance: 0.01,
            }],
        },
    )?;
    let first = world.add_soft_body(&mesh, SoftBodySettings::new([0.; 3]))?;
    let second = world.add_soft_body(&mesh, SoftBodySettings::new([4., 0., 0.]))?;
    drop(mesh);
    let rest = world.soft_body_volume(&first).unwrap();
    assert!((rest - 1. / 6.).abs() < 1e-6);
    world.deactivate(&first);
    world.set_soft_body_pressure(&first, 20.)?;
    world.step(1. / 60.)?;
    assert!(world.soft_body_volume(&first).unwrap() > rest);
    assert!((world.soft_body_volume(&second).unwrap() - rest).abs() < 1e-6);
    world
        .with_soft_body_vertices(&first, |points| {
            assert!(points.iter().any(|p| p.velocity != [0.; 3]));
        })
        .unwrap();
    Ok(())
}

#[test]
fn edge_length_underflow_is_rejected_even_with_a_nonzero_triangle_area() {
    let vertices =
        [[0., 0., 0.], [1e-25, 0., 0.], [0., 1e10, 0.]].map(|v| SoftBodyVertex::new(v, 1.));
    assert!(matches!(
        SoftBodyMesh::new(&vertices, &[[0, 1, 2]], Default::default()),
        Err(Error::InvalidMesh)
    ));
}

#[test]
fn both_tetrahedron_windings_resist_gravity_with_three_pinned_vertices() -> Result<(), Error> {
    let vertices = [
        SoftBodyVertex::new([0., 0., 0.], 0.),
        SoftBodyVertex::new([1., 0., 0.], 0.),
        SoftBodyVertex::new([0., 1., 0.], 0.),
        SoftBodyVertex::new([0., 0., 1.], 1.),
    ];
    let faces = [[1, 2, 3], [0, 2, 1], [0, 1, 3], [0, 3, 2]];
    for winding in [[0, 1, 2, 3], [0, 2, 1, 3]] {
        let mut world = World::new();
        world.set_gravity([0., 0., -9.81])?;
        let mesh = SoftBodyMesh::new(
            &vertices,
            &faces,
            SoftBodyConstraints {
                stretch_compliance: 1.,
                shear_compliance: 1.,
                volumes: &[Tetrahedron {
                    vertices: winding,
                    compliance: 0.,
                }],
                ..Default::default()
            },
        )?;
        let body = world.add_soft_body(
            &mesh,
            SoftBodySettings {
                iterations: 1,
                ..SoftBodySettings::new([0.; 3])
            },
        )?;
        world.step(1. / 60.)?;
        assert!((world.soft_body_volume(&body).unwrap() - 1. / 6.).abs() < 1e-6);
    }
    Ok(())
}

#[test]
fn steps_too_short_for_the_cloth_solver_are_rejected() -> Result<(), Error> {
    let mut world = World::new();
    let vertices = [
        SoftBodyVertex::new([0., 0., 0.], 0.),
        SoftBodyVertex::new([1., 0., 0.], 1.),
        SoftBodyVertex::new([0., 0., 1.], 1.),
    ];
    let cloth = world.add_cloth([0., 2., 0.], &vertices, &[[0, 2, 1]])?;
    for seconds in [f32::MIN_POSITIVE, 1e-20] {
        assert!(matches!(world.step(seconds), Err(Error::InvalidTimeStep)));
    }
    world.step(0.)?;
    world.step(1e-6)?;
    let finite = world.with_soft_body_vertices(&cloth, |vertices| {
        vertices
            .iter()
            .all(|v| v.position.into_iter().all(f32::is_finite))
    });
    assert_eq!(finite, Some(true));
    Ok(())
}
