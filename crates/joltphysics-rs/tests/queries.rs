//! Ray, point and shape queries.

use jolt::{BodySettings, CompoundPart, Motion, Shape, World};
use std::ops::ControlFlow;

#[test]
fn query_filters_select_the_same_body_for_rays_sweeps_and_overlaps() {
    let world = World::new();
    #[cfg(jolt_double_precision)]
    let x = 16_777_216.25;
    #[cfg(not(jolt_double_precision))]
    let x = 0.25;
    let upper = world.add_sphere([x, 2., 0.], 0.5, Motion::Dynamic).unwrap();
    let floor = world
        .add_box([x, -0.5, 0.], [4., 0.5, 4.], Motion::Static)
        .unwrap();
    let start = [x, 4., 0.];
    let down = [0., -8., 0.];
    let ray: Vec<_> = world.query().cast_ray_all(start, down).collect();
    assert_eq!(ray.len(), 2);
    assert_eq!(ray[0].body, upper);
    assert_eq!(ray[1].body, floor);
    assert_eq!(ray[1].normal.unwrap()[1], 1.);
    assert_eq!(ray[1].position[0], x);
    let inside = world.query().cast_ray([x, 2., 0.], down).unwrap();
    assert_eq!(inside.fraction, 0.);
    assert!(inside.normal.is_none());
    assert_eq!(
        world
            .query()
            .collide_point([x, 2., 0.])
            .next()
            .unwrap()
            .body,
        upper
    );

    let probe = Shape::sphere(0.25).unwrap();
    let filtered = world.query().exclude(&upper);
    assert_eq!(filtered.cast_ray(start, down).unwrap().body, floor);
    assert!(filtered.collide_point([x, 2., 0.]).next().is_none());
    assert_eq!(
        world
            .query()
            .skip_object_layers(2)
            .cast_ray(start, down)
            .unwrap()
            .body,
        floor
    );
    assert_eq!(
        world
            .query()
            .skip_broad_phase_layers(1)
            .cast_ray_all(start, down)
            .len(),
        1
    );
    let first = filtered.cast_shape(&probe, start, down).unwrap();
    assert_eq!(first.body, floor);
    assert!((first.fraction * 8. - 3.75).abs() <= filtered.collision_tolerance());
    assert!((first.point_on_body[1] + 4.).abs() <= filtered.collision_tolerance());
    let all: Vec<_> = world.query().cast_shape_all(&probe, start, down).collect();
    assert_eq!(all[0].body, upper);
    assert_eq!(all[1].body, floor);

    let overlaps: Vec<_> = filtered.collide_shape(&probe, [x, 0.125, 0.]).collect();
    assert_eq!(overlaps[0].body, floor);
    assert!(overlaps[0].penetration_depth > 0.);
    assert!(overlaps[0].penetration_axis[1] < 0.);
}

#[test]
fn rotated_queries_keep_the_shape_origin_as_the_contact_offset() {
    let world = World::new();
    let floor = world
        .add_box([11., -0.5, 0.], [0.5; 3], Motion::Static)
        .unwrap();
    let sphere = Shape::sphere(0.25).unwrap();
    let pair = Shape::compound(&[
        CompoundPart::new(&sphere, [1., 0., 0.], [0., 0., 0., 1.]),
        CompoundPart::new(&sphere, [4., 0., 0.], [0., 0., 0., 1.]),
    ])
    .unwrap();
    let query = world
        .query()
        .rotation([0., 0., 1., 0.])
        .return_deepest_point(true)
        .use_shrunken_shape(true);
    let start = [12., 1., 0.];
    let cast = [0., -2., 0.];
    assert!(world.query().cast_shape(&pair, start, cast).is_none());
    let hit = query
        .cast_shape_all(&pair, start, cast)
        .find(|h| h.body == floor)
        .unwrap();
    let tolerance = query.collision_tolerance();
    assert!((hit.point_on_body[0] + 1.).abs() <= tolerance);
    assert!((hit.point_on_body[1] + 1.).abs() <= tolerance);
    let contact = query.collide_shape(&pair, [12., 0.125, 0.]).next().unwrap();
    assert_eq!(contact.body, floor);
    assert_eq!(contact.query_sub_shape, hit.query_sub_shape);
    assert!((contact.point_on_body[0] + 1.).abs() <= tolerance);
    assert!((contact.point_on_body[1] + 0.125).abs() <= tolerance);
}

#[test]
fn reverse_mesh_sweep_finds_convex_targets_and_skips_unsupported_pairs() {
    let world = World::new();
    let mesh = Shape::mesh(&[[-3., 0., -3.], [0., 0., 3.], [3., 0., -3.]], &[[0, 1, 2]]).unwrap();
    let sphere = Shape::sphere(0.5).unwrap();
    let target = world
        .add_body(&sphere, BodySettings::new([0.; 3], Motion::Dynamic))
        .unwrap();
    world
        .add_body(&mesh, BodySettings::new([0.; 3], Motion::Static))
        .unwrap();
    let hit = world
        .query()
        .cast_shape(&mesh, [0., -2., 0.], [0., 4., 0.])
        .unwrap();
    assert_eq!(hit.body, target);
    assert!((hit.fraction - 0.375).abs() <= world.query().collision_tolerance());
    let overlap: Vec<_> = world
        .query()
        .collide_shape(&mesh, [0., -0.25, 0.])
        .collect();
    assert_eq!(overlap.len(), 1);
    assert_eq!(overlap[0].body, target);
}

#[test]
fn streaming_queries_reject_initial_penetration_and_can_stop_after_one_overlap() {
    let world = World::new();
    let sphere = Shape::sphere(0.5).unwrap();
    let near = world
        .add_body(&sphere, BodySettings::new([0.3, 0., 0.], Motion::Static))
        .unwrap();
    let next = world
        .add_body(&sphere, BodySettings::new([0.6, 0., 0.], Motion::Static))
        .unwrap();
    let far = world
        .add_body(&sphere, BodySettings::new([3., 0., 0.], Motion::Static))
        .unwrap();
    let start = [0.; 3];
    let sweep = [5., 0., 0.];
    let query = world.query().return_deepest_point(true);
    let best = query
        .cast_shape_where(&sphere, start, sweep, |_| true)
        .unwrap();
    assert_eq!(best.body, near);
    assert!(best.penetration_depth > 0.);
    let later = world
        .query()
        .cast_shape_where(&sphere, start, sweep, |hit| hit.fraction > 0.)
        .unwrap();
    assert_eq!(later.body, far);
    assert!(
        query
            .cast_shape_where(&sphere, start, sweep, |_| false)
            .is_none()
    );

    let mut count = 0;
    let found = world.query().visit_overlaps(&sphere, start, |hit| {
        count += 1;
        ControlFlow::Break(hit.body)
    });
    assert_eq!(count, 1);
    assert!(matches!(found, ControlFlow::Break(body) if body == near || body == next));

    let mut ids = Vec::new();
    let completed = query.visit_overlaps(&sphere, start, |hit| {
        ids.push(hit.body);
        ControlFlow::<()>::Continue(())
    });
    assert!(completed.is_continue());
    assert_eq!(ids.len(), 2);
    assert!(ids.contains(&near) && ids.contains(&next));
}

#[cfg(panic = "unwind")]
#[test]
fn streaming_panics_resume_after_the_native_query_releases_its_locks() {
    use std::panic::{AssertUnwindSafe, catch_unwind, panic_any};
    let mut world = World::new();
    let sphere = Shape::sphere(0.5).unwrap();
    world
        .add_body(&sphere, BodySettings::new([0.; 3], Motion::Static))
        .unwrap();
    let payload = catch_unwind(AssertUnwindSafe(|| {
        world
            .query()
            .cast_shape_where(&sphere, [-2., 0., 0.], [4., 0., 0.], |_| panic_any(42_u32))
    }))
    .unwrap_err();
    assert_eq!(payload.downcast_ref::<u32>(), Some(&42));
    let nested = world.query();
    assert!(
        catch_unwind(AssertUnwindSafe(|| world.query().visit_overlaps(
            &sphere,
            [0.25, 0., 0.],
            |_| {
                let _ = nested.collide_point([0.; 3]);
                ControlFlow::<()>::Continue(())
            }
        )))
        .is_err()
    );
    world.optimize_broad_phase();
    assert!(
        world
            .query()
            .cast_ray([-2., 0., 0.], [4., 0., 0.])
            .is_some()
    );
}

#[test]
fn decorated_planes_skip_other_planes_and_still_hit_scaled_solids() {
    let world = World::new();
    let plane = Shape::plane([0., 1., 0.], 0., 8.).unwrap();
    let raised = plane
        .rotated_translated([0., 0.25, 0.], [0., 1., 0., 0.])
        .unwrap();
    let floor = world
        .add_body(&raised, BodySettings::new([0.; 3], Motion::Static))
        .unwrap();
    let empty = Shape::empty([0.; 3]).unwrap();
    world
        .add_body(&empty, BodySettings::new([0., 1., 0.], Motion::Static))
        .unwrap();
    assert!(
        world
            .query()
            .collide_shape(&plane, [0.; 3])
            .next()
            .is_none()
    );
    let ball = Shape::sphere(0.5).unwrap().scaled([0.5; 3]).unwrap();
    let hit = world
        .query()
        .cast_shape(&ball, [0., 1.5, 0.], [0., -2., 0.])
        .unwrap();
    assert_eq!(hit.body, floor);
    assert!((hit.fraction - 0.5).abs() <= world.query().collision_tolerance());
    let sphere = world
        .add_body(&ball, BodySettings::new([0., 1., 0.], Motion::Dynamic))
        .unwrap();
    let reverse = world
        .query()
        .cast_shape(&plane, [0.; 3], [0., 2., 0.])
        .unwrap();
    assert_eq!(reverse.body, sphere);
    assert!((reverse.fraction - 0.375).abs() <= world.query().collision_tolerance());
}

#[test]
fn sharp_box_sweeps_rank_initial_hits_by_penetration_without_opt_in() {
    let world = World::new();
    let shape = Shape::cuboid([1.; 3]).unwrap();
    let shallow = world
        .add_body(&shape, BodySettings::new([1.7, 0., 0.], Motion::Static))
        .unwrap();
    let deep = world
        .add_body(&shape, BodySettings::new([0.4, 0., 0.], Motion::Static))
        .unwrap();
    let start = [0.; 3];
    let displacement = [3., 0., 0.];
    let query = world.query();
    let hits: Vec<_> = query.cast_shape_all(&shape, start, displacement).collect();
    assert_eq!(hits.len(), 2);
    for (hit, body, depth) in [(&hits[0], &deep, 1.6), (&hits[1], &shallow, 0.3)] {
        assert_eq!(&hit.body, body);
        assert_eq!(hit.fraction, 0.);
        assert!((hit.penetration_depth - depth).abs() <= query.collision_tolerance());
    }
    assert_eq!(
        query.cast_shape(&shape, start, displacement).unwrap().body,
        deep
    );
    let accepted = query.cast_shape_where(&shape, start, displacement, |hit| hit.body != deep);
    assert_eq!(accepted.unwrap().body, shallow);
}
