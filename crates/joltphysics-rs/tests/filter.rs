//! Materials, compound parts and the filter that uses them.

mod common;

use common::run;
use jolt::{
    BodySettings, CompoundPart, Contact, ContactListener, ContactSettings, Error, Motion, Shape,
    ShapePart, Workers, World, WorldSettings, WorldState,
};
use std::{
    panic::{AssertUnwindSafe, catch_unwind},
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, Ordering},
    },
};

const IDENTITY: [f32; 4] = [0., 0., 0., 1.];

type Sides = [Option<u32>; 2];

/// The user data, materials and parts of new contacts, ordered by user data.
#[derive(Default)]
struct Touching(Mutex<Vec<([u64; 2], Sides, Sides)>>);

impl ContactListener for Touching {
    fn added(&self, contact: &Contact<'_>, _: &mut ContactSettings<'_>) {
        let mut bodies = [contact.user_data1, contact.user_data2];
        let (mut materials, mut parts) = (contact.materials(), contact.parts());
        if bodies[0] > bodies[1] {
            bodies.reverse();
            materials.reverse();
            parts.reverse();
        }
        self.0.lock().unwrap().push((bodies, materials, parts));
    }
}

impl Touching {
    fn take(&self) -> Vec<([u64; 2], Sides, Sides)> {
        let mut contacts = std::mem::take(&mut *self.0.lock().unwrap());
        contacts.sort_unstable();
        contacts
    }
}

fn numbered(position: [f32; 3], motion: Motion, number: u64) -> BodySettings {
    let mut settings = BodySettings::new(position.map(Into::into), motion);
    settings.user_data = number;
    settings
}

/// Three spheres in a row, two meters apart, with materials 10 to 12.
fn row() -> Result<Shape, Error> {
    let spheres: Vec<_> = (0..3)
        .map(|i| Shape::sphere(0.5)?.with_material(10 + i))
        .collect::<Result<_, _>>()?;
    let parts: Vec<_> = spheres
        .iter()
        .zip([-2., 0., 2.])
        .map(|(sphere, x)| CompoundPart::new(sphere, [x, 0., 0.], IDENTITY))
        .collect();
    Ok(Shape::compound(&parts)?)
}

#[test]
fn contacts_report_the_material_and_part_of_each_side() -> Result<(), Error> {
    let mut world = World::new();
    // Two triangles share a quad, split along X = Z.
    let vertices = [[-9., 0., -9.], [-9., 0., 9.], [9., 0., 9.], [9., 0., -9.]];
    let floor = Shape::mesh_with_materials(&vertices, &[[0, 1, 2], [0, 2, 3]], &[7, 8])?;
    world.add_body(&floor, numbered([0.; 3], Motion::Static, 0))?;
    let mut settings = numbered([0., 0.49, 4.], Motion::Dynamic, 1);
    settings.merge_contacts = false;
    let row = world.add_body(&row()?, settings)?;
    let plain = Shape::cuboid([0.5; 3])?;
    world.add_body(&plain, numbered([4., 0.49, -4.], Motion::Dynamic, 2))?;

    let touching = Touching::default();
    world.step_with_contacts(1. / 60., 1, &touching)?;
    let bodies = [0, 1];
    assert_eq!(
        touching.take(),
        [
            (bodies, [Some(7), Some(10)], [None, Some(0)]),
            (bodies, [Some(7), Some(11)], [None, Some(1)]),
            (bodies, [Some(7), Some(12)], [None, Some(2)]),
            ([0, 2], [Some(8), None], [None, None]),
        ]
    );

    let hit = world.query().cast_ray([2., 5., 4.], [0., -5., 0.]).unwrap();
    assert_eq!(world.part(&hit.body, hit.sub_shape), Some(2));
    // Two bits select one of three parts.
    assert_eq!(world.part(&row, u32::MAX), None);
    Ok(())
}

#[test]
fn a_part_belongs_to_the_outermost_compound() -> Result<(), Error> {
    let row = row()?;
    let nested = Shape::compound(&[
        CompoundPart::new(&row, [0., 0., -5.], IDENTITY),
        CompoundPart::new(&row, [0., 0., 5.], IDENTITY),
    ])?
    .scaled([2.; 3])?;
    let world = World::new();
    let body = world.add_body(&nested, BodySettings::new([0.; 3], Motion::Static))?;
    for (x, z, part) in [(-4., -10., 0), (4., -10., 0), (0., 10., 1), (4., 10., 1)] {
        let hit = world.query().cast_ray([x, 5., z], [0., -5., 0.]).unwrap();
        assert_eq!(world.part(&body, hit.sub_shape), Some(part));
    }

    // A single part isn't a compound.
    let moved = Shape::compound(&[CompoundPart::new(&row, [0., 0., 20.], IDENTITY)])?;
    let body = world.add_body(&moved, BodySettings::new([0.; 3], Motion::Static))?;
    let hit = world
        .query()
        .cast_ray([2., 5., 20.], [0., -5., 0.])
        .unwrap();
    assert_eq!(world.part(&body, hit.sub_shape), Some(2));
    Ok(())
}

#[test]
fn a_shape_filter_decides_for_each_part() -> Result<(), Error> {
    for workers in [Workers::None, Workers::Threads(2)] {
        let mut world = World::with_settings(WorldSettings {
            workers,
            ..Default::default()
        })?;
        let base = row()?;
        world.add_body(&base, numbered([0.; 3], Motion::Static, 1))?;
        let bodies = [-2., 0., 2.].map(|x| {
            let sphere = Shape::sphere(0.5).unwrap();
            let settings = numbered([x, 0.99, 0.], Motion::Dynamic, 2);
            world.add_body(&sphere, settings).unwrap()
        });
        let falls = |world: &World| {
            bodies
                .each_ref()
                .map(|body| world.linear_velocity(body)[1] < -0.1)
        };

        world.set_shape_filter(|a, b| {
            let (row, ball) = if a.user_data == 1 { (a, b) } else { (b, a) };
            assert_eq!((row.user_data, ball.user_data), (1, 2));
            assert_eq!(ball.part, None);
            row.part.expect("the compound as a whole isn't a part") != 2
        });
        run(&mut world, 5)?;
        assert_eq!(falls(&world), [false, false, true]);

        // Bodies at rest must notice the change.
        world.set_shape_filter(|_, _| false);
        run(&mut world, 5)?;
        assert_eq!(falls(&world), [true; 3]);
        world.clear_shape_filter();
        for (body, x) in bodies.iter().zip([-2., 0., 2.]) {
            world.set_position(body, [x, 0.99, 0.])?;
            world.set_linear_velocity(body, [0.; 3])?;
        }
        run(&mut world, 5)?;
        assert_eq!(falls(&world), [false; 3]);
    }
    Ok(())
}

#[test]
fn an_updated_shape_filter_leaves_resting_contacts_alone() -> Result<(), Error> {
    let mut world = World::new();
    world.add_box([0., -1., 0.], [5., 1., 5.], Motion::Static)?;
    let mut settings = BodySettings::new([0., 0.5, 0.], Motion::Dynamic);
    settings.allow_sleeping = false;
    world.add_body(&Shape::cuboid([0.5; 3])?, settings)?;
    let asked = Arc::new(AtomicBool::new(false));
    let filter = || {
        let asked = Arc::clone(&asked);
        move |_: ShapePart, _: ShapePart| {
            asked.store(true, Ordering::Relaxed);
            true
        }
    };
    world.set_shape_filter(filter());
    run(&mut world, 60)?;
    assert!(asked.swap(false, Ordering::Relaxed));
    world.update_shape_filter(filter());
    run(&mut world, 5)?;
    assert!(!asked.load(Ordering::Relaxed));
    world.set_shape_filter(filter());
    run(&mut world, 1)?;
    assert!(asked.load(Ordering::Relaxed));
    Ok(())
}

/// Panics as each contact is added.
struct Failing;

impl ContactListener for Failing {
    fn added(&self, _: &Contact<'_>, _: &mut ContactSettings<'_>) {
        panic!("listener");
    }
}

#[test]
fn only_the_first_panic_of_a_step_resumes() -> Result<(), Error> {
    let mut world = World::new();
    world.add_sphere([0.; 3], 0.5, Motion::Static)?;
    world.add_sphere([0., 0.9, 0.], 0.5, Motion::Dynamic)?;
    world.set_shape_filter(|_, _| panic!("filter"));
    let panic = catch_unwind(AssertUnwindSafe(|| {
        world.step_with_contacts(1. / 60., 1, &Failing)
    }))
    .unwrap_err();
    assert_eq!(panic.downcast_ref(), Some(&"filter"));
    world.clear_shape_filter();
    world.step(1. / 60.)
}

#[test]
fn a_panic_in_a_shape_filter_resumes_after_the_step() -> Result<(), Error> {
    let mut world = World::new();
    world.add_sphere([0.; 3], 0.5, Motion::Static)?;
    let ball = world.add_sphere([0., 0.9, 0.], 0.5, Motion::Dynamic)?;
    let called = AtomicBool::new(false);
    world.set_shape_filter(move |_, _| {
        assert!(called.swap(true, Ordering::Relaxed), "filter");
        false
    });
    let panic = catch_unwind(AssertUnwindSafe(|| world.step(1. / 60.))).unwrap_err();
    assert_eq!(panic.downcast_ref(), Some(&"filter"));
    // The pair collided, and the next step uses the filter again.
    assert!(world.linear_velocity(&ball)[1] >= 0.);
    world.step(1. / 60.)?;
    assert!(world.linear_velocity(&ball)[1] < 0.);
    Ok(())
}

#[test]
fn a_restored_state_uses_the_current_filter() -> Result<(), Error> {
    let mut world = World::new();
    world.add_box([0., -1., 0.], [5., 1., 5.], Motion::Static)?;
    let mut settings = BodySettings::new([0., 0.5, 0.], Motion::Dynamic);
    settings.allow_sleeping = false;
    let body = world.add_body(&Shape::cuboid([0.5; 3])?, settings)?;
    let mut state = WorldState::new();
    run(&mut world, 30)?;
    world.save_state(&mut state);
    world.set_shape_filter(|_, _| false);
    world.restore_state(&mut state)?;
    run(&mut world, 5)?;
    assert!(world.linear_velocity(&body)[1] < -0.1);
    world.save_state(&mut state);

    world.clear_shape_filter();
    world.restore_state(&mut state)?;
    run(&mut world, 5)?;
    assert!(world.linear_velocity(&body)[1] > -0.1);
    Ok(())
}
