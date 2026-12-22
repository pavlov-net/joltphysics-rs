//! Passes the native build configuration on to the safe API, and the shader directory to its users.

use std::env;

fn main() {
    for option in ["double_precision", "object_layer_u32"] {
        println!("cargo::rustc-check-cfg=cfg(jolt_{option})");
        let key = format!("DEP_JOLT_{}", option.to_ascii_uppercase());
        if env::var(&key).expect("missing Jolt ABI metadata") == "true" {
            println!("cargo::rustc-cfg=jolt_{option}");
        }
    }
    let shaders = env::var("DEP_JOLT_SHADERS").expect("missing Jolt shader directory");
    println!("cargo::metadata=shaders={shaders}");
}
