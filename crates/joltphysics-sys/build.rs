//! Builds Jolt and generates its bindings.

#[path = "generate/mod.rs"]
mod generate;

use std::{env, fs, path::PathBuf};

fn switch(enabled: bool) -> &'static str {
    if enabled { "ON" } else { "OFF" }
}

// Jolt's instruction set options with the Rust target features each one relies on.
// Compilers can emit any of the AVX2 row's instructions once AVX2 is on.
const X86_FEATURES: [(&str, &[&str]); 8] = [
    ("USE_SSE4_1", &["sse4.1"]),
    ("USE_SSE4_2", &["sse4.2", "popcnt"]),
    ("USE_AVX", &["avx", "popcnt"]),
    (
        "USE_AVX2",
        &["avx2", "bmi1", "bmi2", "f16c", "fma", "lzcnt", "popcnt"],
    ),
    ("USE_LZCNT", &["lzcnt"]),
    ("USE_TZCNT", &["bmi1"]),
    ("USE_F16C", &["f16c"]),
    ("USE_FMADD", &["fma"]),
];

fn main() {
    for name in ["JOLT_PHYSICS_DIR", "LIBCLANG_PATH", "VULKAN_SDK"] {
        println!("cargo::rerun-if-env-changed={name}");
    }
    // Dependents must use the ABI selected by the unified sys features.
    println!(
        "cargo::metadata=double_precision={}",
        cfg!(feature = "double-precision")
    );
    println!(
        "cargo::metadata=object_layer_u32={}",
        cfg!(feature = "object-layer-u32")
    );
    let source = env::var_os("JOLT_PHYSICS_DIR").map_or_else(
        || PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("vendor/JoltPhysics"),
        |path| std::path::absolute(path).unwrap(),
    );
    assert!(
        source.join("Jolt/Jolt.h").is_file(),
        "Jolt source missing at {}. Run git submodule update --init --recursive or set JOLT_PHYSICS_DIR",
        source.display()
    );
    // Apps that run Jolt's compute shaders compile them for their own device.
    println!(
        "cargo::metadata=shaders={}",
        source.join("Jolt/Shaders").display()
    );
    let out = PathBuf::from(env::var_os("OUT_DIR").unwrap());
    println!("cargo::rerun-if-changed=CMakeLists.txt");
    println!("cargo::rerun-if-changed=compat.cmake");
    println!("cargo::rerun-if-changed=compound.cmake");
    for path in ["Build/CMakeLists.txt", "Build/Config.cmake.in", "Jolt"] {
        println!("cargo::rerun-if-changed={}", source.join(path).display());
    }

    let os = env::var("CARGO_CFG_TARGET_OS").unwrap();
    let apple = env::var("CARGO_CFG_TARGET_VENDOR").unwrap() == "apple";
    let msvc = env::var("CARGO_CFG_TARGET_ENV").unwrap() == "msvc";
    let arch = env::var("CARGO_CFG_TARGET_ARCH").unwrap();
    let x86 = matches!(arch.as_str(), "x86" | "x86_64");
    let target_features = env::var("CARGO_CFG_TARGET_FEATURE").unwrap();
    let target_features: Vec<_> = target_features.split(',').collect();
    let static_crt = target_features.contains(&"crt-static");
    let dx12 = cfg!(feature = "dx12") && os == "windows";
    let metal = cfg!(feature = "metal") && apple;
    let vulkan = cfg!(feature = "vulkan");

    let mut native = cmake::Config::new(".");
    native
        .profile("Release")
        .define("JOLT_SOURCE", &source)
        .define(
            "DEBUG_RENDERER_IN_DEBUG_AND_RELEASE",
            switch(cfg!(feature = "debug-renderer")),
        )
        .define(
            "OBJECT_LAYER_BITS",
            if cfg!(feature = "object-layer-u32") {
                "32"
            } else {
                "16"
            },
        )
        .define("USE_ASSERTS", switch(cfg!(feature = "asserts")))
        .define(
            "CROSS_PLATFORM_DETERMINISTIC",
            switch(cfg!(feature = "cross-platform-deterministic")),
        )
        .define(
            "DOUBLE_PRECISION",
            switch(cfg!(feature = "double-precision")),
        )
        .define("JPH_USE_DX12", switch(dx12))
        .define("JPH_USE_MTL", switch(metal))
        .define("JPH_USE_VK", switch(vulkan))
        .define("USE_STATIC_MSVC_RUNTIME_LIBRARY", switch(static_crt));
    let mut clang_args = Vec::new();
    for (option, features) in X86_FEATURES {
        let enabled = x86 && features.iter().all(|f| target_features.contains(f));
        native.define(option, switch(enabled));
        if enabled {
            // Clang names bmi1 differently from Rust.
            clang_args.extend(
                features
                    .iter()
                    .map(|f| format!("-m{}", if *f == "bmi1" { "bmi" } else { f })),
            );
        }
    }
    // SIMD types differ between architectures. Parse the headers for the one CMake compiles.
    let target = env::var("TARGET").unwrap();
    if env::var("HOST").unwrap().split('-').next() != target.split('-').next() {
        clang_args.push(format!("--target={target}"));
    }
    if msvc {
        // The cmake crate replaces Visual Studio's Release flags with the CRT flags.
        native.define("CMAKE_CXX_FLAGS_RELEASE", "/O2 /DNDEBUG");
    }
    // The generator only needs the configured definitions. Jolt and the bridge then build together.
    native.build_target("jolt_configured").build();

    let defines: Vec<String> = fs::read_to_string(out.join("build/defines.txt"))
        .unwrap()
        .lines()
        .map(String::from)
        .collect();
    generate::generate(&source, &out, &defines, &clang_args);
    native
        .always_configure(false)
        .build_target("install")
        .build();

    println!(
        "cargo::rustc-link-search=native={}",
        out.join("lib").display()
    );
    println!("cargo::rustc-link-lib=static=jolt_bridge");
    println!("cargo::rustc-link-lib=static=Jolt");
    if dx12 {
        for lib in ["dxgi", "d3d12", "d3dcompiler", "dxguid"] {
            println!("cargo::rustc-link-lib={lib}");
        }
    }
    if metal {
        for lib in ["Foundation", "Metal", "MetalKit"] {
            println!("cargo::rustc-link-lib=framework={lib}");
        }
    }
    if vulkan && matches!(os.as_str(), "linux" | "android") {
        println!("cargo::rustc-link-lib=dl");
    }
    if !msvc {
        let cxx = match os.as_str() {
            "android" => "c++_shared",
            "freebsd" | "openbsd" => "c++",
            _ if apple => "c++",
            _ => "stdc++",
        };
        println!("cargo::rustc-link-lib={cxx}");
    }
}
