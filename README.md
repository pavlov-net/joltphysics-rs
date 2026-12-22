# Jolt Physics for Rust

Rust bindings for [Jolt Physics 5.7.0](https://github.com/jrouwe/JoltPhysics/releases/tag/v5.7.0).
The safe API covers rigid and soft bodies, collision queries, joints with motors, vehicles, ragdolls, virtual characters,
saved states and CPU hair simulation.
Everything else, such as serialization and physics materials, is available through [`jolt::sys`](#raw-bindings).

## Installation

```toml
[dependencies]
joltphysics-rs = "0.1"
```

Import the crate as `jolt`. The crates include Jolt's source and build it locally.
You'll need Rust 1.100.1 or newer, a C++17 compiler, CMake 3.20 or newer and libclang.
If the build can't find libclang, set `LIBCLANG_PATH` to the directory containing its shared library.
Visual Studio's headers need a recent libclang. Its "C++ Clang tools for Windows" component has one that works.

## Drop a ball onto a floor

Distances are in meters, time is in seconds and Y points up. `add_box` takes half-extents.

```rust
use jolt::{Motion, World};

fn main() -> Result<(), jolt::Error> {
    let mut world = World::new();
    world.add_box([0.0, -0.5, 0.0], [5.0, 0.5, 5.0], Motion::Static)?;
    let ball = world.add_sphere([0.0, 2.0, 0.0], 0.5, Motion::Dynamic)?;

    for _ in 0..120 {
        world.step(1.0 / 60.0)?;
    }

    println!("Ball height: {} m", world.position(&ball)[1]);
    Ok(())
}
```

The world owns its bodies. Dropping a `BodyId` leaves the body in the world.
Call `world.remove(&ball)` to remove it.

## Examples

- [Rigid bodies and cloth](https://github.com/pavlov-net/joltphysics-rs/blob/main/crates/joltphysics-rs/examples/bodies.rs)
- [Cars](https://github.com/pavlov-net/joltphysics-rs/blob/main/crates/joltphysics-rs/examples/vehicle.rs)
- [Ragdolls and motors](https://github.com/pavlov-net/joltphysics-rs/blob/main/crates/joltphysics-rs/examples/ragdoll.rs)
- [Height fields, ray casts and shape sweeps](https://github.com/pavlov-net/joltphysics-rs/blob/main/crates/joltphysics-rs/examples/terrain.rs)
- [Hair simulation](https://github.com/pavlov-net/joltphysics-rs/blob/main/crates/joltphysics-rs/examples/hair.rs)

CPU hair collides with convex hulls. Use `CpuHair::with_layer` to select a collision layer.

To run an example from a checkout, initialize the submodule first.

```sh
git submodule update --init --recursive
cargo run --example terrain
```

## Cargo features

| Feature | Effect |
| --- | --- |
| `glam` (default) | Uses glam vectors and quaternions. Set `default-features = false` for arrays. |
| `double-precision` | Uses `DVec3` or `[f64; 3]` for world positions. Velocities, rotations and local coordinates stay in single precision. |
| `object-layer-u32` | Uses 32-bit object layers instead of 16-bit layers. |
| `cross-platform-deterministic` | Enables Jolt's deterministic floating-point settings. |
| `debug-renderer` | Captures debug geometry with `World::debug_draw`. |
| `asserts` | Enables Jolt's C++ assertions. |
| `vulkan`, `dx12`, `metal` | Enable GPU compute backends. Each requires the corresponding SDK and shader tools. GPU execution is untested. |

## Performance

Jolt is always built with optimizations, for the CPU features that Rust targets. To use AVX2 on CPUs that
support it, build with `RUSTFLAGS="-C target-cpu=x86-64-v3"`.

If your `ContactListener` doesn't override `validate`, return `false` from `validates`. Jolt can then reuse
contacts between bodies that have barely moved.

## Raw bindings

Call `jolt::initialize()` before using `jolt::sys` directly. The safe API initializes Jolt automatically.

Functions that transfer ownership return `jolt::sys::Owned`, which destroys the object when it is dropped.
`Owned::upcast` turns it into an owner of a base class. References, fields, array elements and other casts are borrowed. Use the generated indexing functions for arrays of opaque C++ types.

Vectors, quaternions and matrices are Rust arrays, so calls need no temporary C++ objects. A result comes back through a
last parameter in functions that end in `_into`. `BodyID` and `SubShapeID` are plain `u32` values.
Each plain struct, such as `BodyCreationSettings`, has a Rust copy with the same fields, named `BodyCreationSettingsData`.
Fill it from `defaults` or `read`, then turn it into a C++ object with `create`, or change one with `_write`.

Keep callback data alive until the callback is unregistered and all calls have returned.
Never unwind across the C++ boundary.
