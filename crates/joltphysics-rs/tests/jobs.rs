//! Steps that run on the application's threads.

mod common;

use common::run;
use jolt::{Error, Motion, Position, Spawner, Workers, World, WorldSettings};
use std::{
    panic::{AssertUnwindSafe, catch_unwind},
    sync::{
        Arc, Mutex,
        atomic::{AtomicUsize, Ordering},
        mpsc,
    },
    thread,
};

type Task = Box<dyn FnOnce() + Send>;

/// Boxes that fall into a heap.
fn heap(spawner: Option<Spawner>) -> Result<World, Error> {
    let world = World::with_settings(WorldSettings {
        workers: spawner.map_or(Workers::None, |spawner| Workers::Pool {
            spawner,
            max_tasks: 3,
        }),
        ..Default::default()
    })?;
    world.add_box([0., -1., 0.], [20., 1., 20.], Motion::Static)?;
    for i in 0..125_u8 {
        let [x, y, z] = [i % 5, i / 5 % 5, i / 25].map(jolt::Real::from);
        let lean = y * 0.1;
        world.add_box(
            [x * 1.1 + lean, y * 1.2 + 0.6, z * 1.1],
            [0.5; 3],
            Motion::Dynamic,
        )?;
    }
    Ok(world)
}

fn positions(world: &World) -> Vec<(u32, Position)> {
    let mut positions: Vec<_> = world
        .active_bodies()
        .map(|body| (body.index(), world.position(body)))
        .collect();
    positions.sort_unstable_by_key(|&(index, _)| index);
    positions
}

#[test]
fn a_step_gives_the_same_result_on_any_pool() -> Result<(), Error> {
    let mut alone = heap(None)?;
    run(&mut alone, 60)?;
    let expected = positions(&alone);
    assert_eq!(expected.len(), 125);

    let (sender, receiver) = mpsc::channel::<Task>();
    let receiver = Arc::new(Mutex::new(receiver));
    let threads: Vec<_> = (0..2)
        .map(|_| {
            let receiver = Arc::clone(&receiver);
            thread::spawn(move || {
                let mut count = 0;
                loop {
                    let task = receiver.lock().unwrap().recv();
                    let Ok(task) = task else { return count };
                    task();
                    count += 1;
                }
            })
        })
        .collect();
    let late = Arc::new(Mutex::new(Vec::<Task>::new()));
    let queue = Arc::clone(&late);
    for spawner in [
        Spawner::new(move |task| sender.send(task).unwrap()),
        Spawner::new(|task| task()),
        Spawner::new(drop),
        Spawner::new(move |task| queue.lock().unwrap().push(task)),
    ] {
        let mut world = heap(Some(spawner))?;
        run(&mut world, 60)?;
        assert_eq!(positions(&world), expected);
    }

    let ran: usize = threads.into_iter().map(|t| t.join().unwrap()).sum();
    assert!(ran > 0);
    // The pool that never ran its tasks got no more than the world asked for. They can still run
    // once the world is gone.
    let late = std::mem::take(&mut *late.lock().unwrap());
    assert_eq!(late.len(), 3);
    for task in late {
        task();
    }
    Ok(())
}

#[test]
fn tasks_do_not_keep_the_spawner() -> Result<(), Error> {
    let tasks = Arc::new(Mutex::new(Vec::<Task>::new()));
    let queue = Arc::clone(&tasks);
    let mut world = heap(Some(Spawner::new(move |task| {
        queue.lock().unwrap().push(task);
    })))?;
    world.step(1. / 60.)?;
    drop(world);
    assert_eq!(tasks.lock().unwrap().len(), 3);
    assert_eq!(Arc::strong_count(&tasks), 1);
    Ok(())
}

#[test]
fn a_panic_in_the_spawner_resumes_after_the_step() -> Result<(), Error> {
    let calls = Arc::new(AtomicUsize::new(0));
    let counter = Arc::clone(&calls);
    let mut world = heap(Some(Spawner::new(move |_| {
        assert!(counter.fetch_add(1, Ordering::Relaxed) > 0, "first");
    })))?;
    let panic = catch_unwind(AssertUnwindSafe(|| world.step(1. / 60.))).unwrap_err();
    assert_eq!(panic.downcast_ref(), Some(&"first"));
    assert_eq!(calls.load(Ordering::Relaxed), 1);
    // The step still finished, and the next one asks for tasks again.
    world.step(1. / 60.)?;
    assert!(calls.load(Ordering::Relaxed) > 1);

    let mut alone = heap(None)?;
    run(&mut alone, 2)?;
    assert_eq!(positions(&world), positions(&alone));
    Ok(())
}
