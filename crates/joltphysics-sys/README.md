# joltphysics-sys

Raw Rust bindings to [Jolt Physics](https://github.com/jrouwe/JoltPhysics), built from source.
[joltphysics-rs](https://crates.io/crates/joltphysics-rs) provides a safe API on top of them and
exports this crate as `jolt::sys`.

The part of this crate's version after the `+` is the version of Jolt that it includes. The build
needs a C++17 compiler. To build another copy of the same Jolt version, set `JOLT_PHYSICS_DIR` to
its directory.

The published crate includes the bindings for 64-bit targets, with and without the `debug-renderer`
and `double-precision` features. Builds from a git checkout, with `JOLT_PHYSICS_DIR` or with another
feature that changes the API generate them, which needs libclang. Set `LIBCLANG_PATH` to the
directory containing its shared library if the build can't find it.

The crate's own code is MIT. THIRD_PARTY_LICENSES.md covers Jolt.
