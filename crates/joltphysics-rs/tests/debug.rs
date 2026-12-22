//! Captured debug geometry.

#![cfg(feature = "debug-renderer")]

use jolt::{BodySettings, DebugDrawSettings, Error, Joint, Motion, Real, Shape, World};

#[test]
fn reflected_mesh_keeps_the_front_face() {
    let mesh = Shape::mesh(&[[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]], &[[0, 1, 2]]).unwrap();
    let reflected = mesh.scaled([-1., 1., 1.]).unwrap();
    let mut world = World::new();
    world
        .add_body(&reflected, BodySettings::new([0.; 3], Motion::Static))
        .unwrap();
    let frame = world.debug_draw(&DebugDrawSettings::default());
    let [face] = frame.triangles() else {
        panic!("expected one mesh triangle");
    };
    let [a, b, c] = face.vertices;
    assert!(!face.double_sided);
    assert!((b[0] - a[0]) * (c[1] - a[1]) > (b[1] - a[1]) * (c[0] - a[0]));
}

#[test]
fn parallel_worlds_keep_independent_geometry_and_reusable_frames() {
    fn capture(x: Real) -> Result<(), Error> {
        let mut world = World::new();
        let body = world.add_box([x, 2.0, 0.0], [1.; 3], Motion::Dynamic)?;
        world.add_joint(&body, None, Joint::point([x, 3., 0.]))?;
        let mut frame = world.debug_draw(&DebugDrawSettings {
            mass_and_inertia: true,
            ..Default::default()
        });
        assert!(!frame.triangles().is_empty());
        assert!(
            frame
                .triangles()
                .iter()
                .flat_map(|t| t.vertices)
                .all(|p| (p[0] - x).abs() <= 1.0)
        );
        let label = frame.text().next().unwrap();
        assert_eq!(label.position[0], x);
        assert!(!label.text.is_empty());

        frame.capture(
            &mut world,
            &DebugDrawSettings {
                shapes: false,
                joints: true,
                ..Default::default()
            },
        );
        drop(world);
        assert!(frame.triangles().is_empty());
        assert_eq!(frame.text().len(), 0);
        assert!(frame.lines().iter().any(|line| line.from != line.to));
        Ok(())
    }

    // A label narrows to an integer if double precision is lost at the boundary.
    #[cfg(jolt_double_precision)]
    let offset: Real = 16_777_216.25;
    #[cfg(not(jolt_double_precision))]
    let offset: Real = 12.25;
    let other = std::thread::spawn(move || capture(-offset));
    capture(offset).unwrap();
    other.join().unwrap().unwrap();
}

#[test]
fn a_frame_tells_the_geometry_of_its_bodies_apart() -> Result<(), Error> {
    let mut world = World::new();
    let bodies = [0., 10., 20.].map(|x| {
        let body = world.add_box([x, 0., 0.], [1.; 3], Motion::Dynamic);
        body.unwrap()
    });
    let [a, b, _] = &bodies;
    world.add_joint(
        a,
        Some(b),
        Joint::distance([4., 0., 0.], [6., 0., 0.], 0., 2.),
    )?;
    let frame = world.debug_draw(&DebugDrawSettings {
        bounding_boxes: true,
        mass_and_inertia: true,
        joints: true,
        ..Default::default()
    });
    assert_eq!(frame.bodies().len(), 3);
    let labels: Vec<_> = frame.text().collect();
    let [mut triangles, mut lines, mut text] = [0; 3];
    for (part, body) in frame.bodies().iter().zip(&bodies) {
        assert_eq!(part.body, body.bits());
        let faces = frame.triangles()[part.triangles.clone()].iter();
        let edges = frame.lines()[part.lines.clone()].iter();
        assert!(faces.len() > 0 && edges.len() > 0);
        let points = faces.flat_map(|t| t.vertices);
        let points = points.chain(edges.flat_map(|l| [l.from, l.to]));
        let [label] = &labels[part.text.clone()] else {
            panic!("expected the mass of one body");
        };
        let center = world.position(body)[0];
        let mut along = points.map(|p| p[0]).chain([label.position[0]]);
        assert!(along.all(|x| (x - center).abs() < 2.));
        triangles += part.triangles.len();
        lines += part.lines.len();
        text += part.text.len();
    }
    assert_eq!(triangles, frame.triangles().len());
    assert_eq!(text, labels.len() - 1);
    // The rest is the joint.
    assert!(lines < frame.lines().len());
    Ok(())
}
