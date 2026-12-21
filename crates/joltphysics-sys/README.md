# joltphysics-sys

Raw Rust bindings to [Jolt Physics](https://github.com/jrouwe/JoltPhysics), built from source.
[joltphysics-rs](https://crates.io/crates/joltphysics-rs) provides a safe API on top of them and
exports this crate as `jolt::sys`.

The part of this crate's version after the `+` is the version of Jolt that it includes. The build
needs a C++17 compiler, CMake 3.20 or newer and libclang. Set `LIBCLANG_PATH` to the directory
containing libclang's shared library if the build can't find it. To build another copy of the same
Jolt version, set `JOLT_PHYSICS_DIR` to its directory.

The crate's own code is MIT. THIRD_PARTY_LICENSES.md covers Jolt.
