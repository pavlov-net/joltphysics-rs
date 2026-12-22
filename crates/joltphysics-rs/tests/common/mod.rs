use jolt::{Error, World};

/// Steps the world at 60 Hz.
pub(crate) fn run(world: &mut World, steps: usize) -> Result<(), Error> {
    for _ in 0..steps {
        world.step(1. / 60.)?;
    }
    Ok(())
}
