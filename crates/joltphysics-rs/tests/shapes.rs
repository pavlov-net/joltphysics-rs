//! Shape construction and transforms.

use jolt::{
    BodySettings, CompoundPart, HEIGHT_FIELD_HOLE, HeightFieldOptions, Motion, Shape, ShapeError,
    World,
};

#[test]
fn body_keeps_transformed_compound_children_alive() {
    let mut world = World::new();
    let bar = Shape::cuboid_with_convex_radius([0.5, 2.0, 0.5], 0.1).unwrap();
    // SAFETY: The handle keeps the shape alive.
    let count = unsafe { jolt::sys::Shape_GetRefCount(bar.as_raw()) };
    let child = bar.clone();
    let same = Shape::compound(&[CompoundPart::new(&child, [0.; 3], [0., 0., 0., 1.])]).unwrap();
    assert_eq!(same.as_raw(), bar.as_raw());
    // SAFETY: As above.
    assert_eq!(unsafe { jolt::sys::Shape_GetRefCount(bar.as_raw()) }, count);
    drop(same);
    drop(bar);
    let compound = std::thread::spawn(move || {
        let s = std::f32::consts::FRAC_1_SQRT_2;
        Shape::compound(&[
            CompoundPart::new(&child, [2.0, 1.0, 0.0], [0.0, 0.0, s, s]),
            CompoundPart::new(&child, [-2.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0]),
        ])
        .unwrap()
    })
    .join()
    .unwrap();
    let id = world
        .add_body(&compound, BodySettings::new([0.0; 3], Motion::Static))
        .unwrap();
    drop(compound);
    let hit = world
        .query()
        .cast_ray([3.5, 2.5, 0.0], [0.0, -4.0, 0.0])
        .unwrap();
    assert!((hit.fraction - 0.25).abs() < 1.0e-5);
    assert!(world.remove(&id));
}

#[test]
fn compound_queries_visit_all_layers_at_different_scales() {
    // Each pair of triangles forms a square. Geometric spacing produces
    // long chains of unbalanced splits in the spatial tree.
    let panels = [0, 1, 2].map(|axis| {
        let corner = |x, y| {
            let mut point = [0., x, y];
            point.rotate_right(axis);
            point
        };
        let a = corner(-1., -1.);
        let c = corner(1., 1.);
        [
            Shape::triangle(a, corner(1., -1.), c).unwrap(),
            Shape::triangle(a, c, corner(-1., 1.)).unwrap(),
        ]
    });
    let mut parts = Vec::new();
    for (axis, panel) in panels.iter().enumerate() {
        for exponent in -26..=5 {
            let mut center = [0.; 3];
            center[axis] = -3.0_f32.powi(exponent);
            for triangle in panel {
                parts.push(CompoundPart::new(triangle, center, [0., 0., 0., 1.]));
            }
        }
    }

    let compound = Shape::compound(&parts).unwrap();
    let world = World::new();
    world
        .add_body(&compound, BodySettings::new([0.; 3], Motion::Static))
        .unwrap();
    let sphere = Shape::sphere(300.).unwrap();
    assert_eq!(
        world.query().collide_shape(&sphere, [0.; 3]).len(),
        parts.len()
    );
    let rays = world.query().cast_ray_all([1., 0.25, 0.], [-300., 0., 0.]);
    assert_eq!(rays.len(), parts.len() / 6);
}

#[test]
fn padded_height_field_preserves_holes_and_transform() {
    let mut heights = [2.0; 25];
    heights[6] = HEIGHT_FIELD_HOLE;
    let terrain = Shape::height_field_with_options(
        &heights,
        5,
        [1.0, 2.0, 3.0],
        [2.0, 1.5, 2.0],
        HeightFieldOptions {
            block_size: 3,
            bits_per_sample: 16,
        },
    )
    .unwrap();
    let world = World::new();
    world
        .add_body(&terrain, BodySettings::new([0.0; 3], Motion::Static))
        .unwrap();
    let down = [0.0, -10.0, 0.0];
    assert!(world.query().cast_ray([2.5, 10.0, 4.5], down).is_none());
    let hit = world.query().cast_ray([7.5, 10.0, 9.75], down).unwrap();
    assert!((hit.fraction - 0.5).abs() < 1.0e-6);
    for (block_size, bits_per_sample) in [(0, 16), (5, 8), (2, 0), (2, 32)] {
        let options = HeightFieldOptions {
            block_size,
            bits_per_sample,
        };
        assert!(
            Shape::height_field_with_options(&heights, 5, [0.0; 3], [1.0; 3], options).is_err()
        );
    }
    let empty = Shape::height_field(&[HEIGHT_FIELD_HOLE; 9], 3, [0.0; 3], [1.0; 3]).unwrap();
    world
        .add_body(&empty, BodySettings::new([15.0, 0.0, 0.0], Motion::Static))
        .unwrap();
    assert!(world.query().cast_ray([16.5, 5.0, 1.5], down).is_none());
    assert!(Shape::height_field(&heights[..24], 5, [0.0; 3], [1.0; 3]).is_err());
}

#[test]
fn mesh_distinguishes_invalid_indices_from_degenerate_geometry() {
    let vertices = [[0.0; 3], [0.0, 0.0, 2.0], [2.0, 0.0, 0.0]];
    assert!(matches!(
        Shape::mesh(&vertices, &[[0, 1, 3]]),
        Err(ShapeError::InvalidInput(_))
    ));
    assert!(matches!(
        Shape::mesh(&vertices, &[[0, 1, 1]]),
        Err(ShapeError::Native(_))
    ));
    let mesh = Shape::mesh(&vertices, &[[0, 1, 1], [0, 1, 2]]).unwrap();
    let world = World::new();
    world
        .add_body(&mesh, BodySettings::new([0.0; 3], Motion::Static))
        .unwrap();
    let hit = world
        .query()
        .cast_ray([0.5, 1.0, 0.5], [0.0, -2.0, 0.0])
        .unwrap();
    assert_eq!(hit.fraction, 0.5);
}

#[test]
fn transformed_shape_keeps_mass_and_geometry_offsets_separate() {
    let world = World::new();
    let s = std::f32::consts::FRAC_1_SQRT_2;
    let shape = Shape::cuboid([0.5; 3])
        .unwrap()
        .scaled([2., 1., 1.])
        .unwrap()
        .rotated_translated([2., 1., 0.], [0., 0., s, s])
        .unwrap()
        .offset_center_of_mass([0., 3., 0.])
        .unwrap();
    let body = world
        .add_body(&shape, BodySettings::new([10., 0., 0.], Motion::Dynamic))
        .unwrap();
    drop(shape);
    let center = world.center_of_mass_position(&body);
    assert_eq!([center[0], center[1]], [12., 4.]);
    let hit = world
        .query()
        .cast_ray([12., 4., 0.], [0., -4., 0.])
        .unwrap();
    assert!((hit.fraction - 0.5).abs() < 1.0e-6);

    let sphere = Shape::sphere(1.).unwrap();
    assert!(sphere.scaled([1., 2., 3.]).is_err());
    assert!(sphere.scaled_approximate([1., 2., 3.]).is_ok());
    assert!(sphere.scaled_approximate([1., 0., 1.]).is_err());
}

#[test]
fn thin_shapes_and_empty_bodies_have_distinct_collision_and_mass_rules() {
    let mut world = World::new();
    let plane = Shape::plane([0., 1., 0.], -1., 20.).unwrap();
    let triangle = Shape::triangle([0., 3., 0.], [0., 3., 2.], [2., 3., 0.]).unwrap();
    for shape in [&plane, &triangle] {
        assert!(
            world
                .add_body(shape, BodySettings::new([0.; 3], Motion::Dynamic))
                .is_err()
        );
    }

    let floor = world
        .add_body(&plane, BodySettings::new([0.; 3], Motion::Static))
        .unwrap();
    let face = world
        .add_body(&triangle, BodySettings::new([0.; 3], Motion::Static))
        .unwrap();
    let empty = Shape::empty([0., 1., 0.]).unwrap();
    let anchor = world
        .add_body(&empty, BodySettings::new([0.5, 3., 0.5], Motion::Dynamic))
        .unwrap();
    assert_eq!(world.center_of_mass_position(&anchor)[1], 4.);
    let origin = [0.5, 5., 0.5];
    let down = [0., -8., 0.];
    let hit = world.query().cast_ray(origin, down).unwrap();
    assert_eq!(hit.body, face);
    assert_eq!(hit.fraction, 0.25);
    assert!(world.remove(&face));
    let hit = world.query().cast_ray(origin, down).unwrap();
    assert_eq!(hit.body, floor);
    assert_eq!(hit.fraction, 0.5);
}

#[test]
fn tapered_shapes_preserve_the_sign_of_the_mass_offset() {
    // A cone's center lies one quarter of its height above the base.
    let cone = Shape::tapered_cylinder(2., 0., 1.).unwrap();
    assert_eq!(cone.center_of_mass()[1], -1.);
    // The smaller cap lies inside the larger one. Jolt reduces the shape to an offset sphere.
    let sphere = Shape::tapered_capsule(0.5, 2., 0.25).unwrap();
    assert_eq!(sphere.center_of_mass()[1], 0.5);
}

#[test]
fn only_an_unshared_simple_shape_takes_a_material() {
    let sphere = Shape::sphere(1.).unwrap();
    assert!(sphere.clone().with_material(1).is_err());
    let offset = sphere.offset_center_of_mass([1., 0., 0.]).unwrap();
    // The offset shape still holds the sphere after this handle is gone.
    assert!(sphere.with_material(1).is_err());
    assert!(offset.with_material(1).is_err());

    let shape = Shape::sphere(1.).unwrap().with_material(1).unwrap();
    assert!(shape.with_material(2).is_ok());
    let plane = Shape::plane([0., 1., 0.], 0., 10.).unwrap();
    assert!(plane.with_material(u32::MAX).is_ok());
}

#[test]
fn a_mesh_holds_up_to_32_materials() {
    let vertices: Vec<_> = (0..99_u8)
        .map(|i| [f32::from(i / 3), f32::from(i % 3 / 2), f32::from(i % 3 % 2)])
        .collect();
    let triangles: Vec<_> = (0..33).map(|i| [3 * i, 3 * i + 1, 3 * i + 2]).collect();
    let mesh = |materials: &[u32]| Shape::mesh_with_materials(&vertices, &triangles, materials);
    let mut materials: Vec<_> = (0..33).map(|i| 1000 * i).collect();
    assert!(matches!(mesh(&materials), Err(ShapeError::InvalidInput(_))));
    assert!(mesh(&materials[..32]).is_err());
    materials[32] = 0;
    assert!(mesh(&materials).is_ok());
}
