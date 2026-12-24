//! Builds Jolt and its bindings.

mod adjust;
#[path = "generate/mod.rs"]
mod generate;

use std::{
    env,
    fmt::Write,
    fs,
    path::{Path, PathBuf},
};

// Jolt's instruction set definitions with the Rust target features each one relies on.
// Compilers can emit any of the AVX2 row's instructions once AVX2 is on.
const X86_FEATURES: [(&str, &[&str]); 9] = [
    ("JPH_USE_SSE4_1", &["sse4.1"]),
    ("JPH_USE_SSE4_2", &["sse4.2", "popcnt"]),
    ("JPH_USE_AVX", &["avx", "popcnt"]),
    (
        "JPH_USE_AVX2",
        &["avx2", "bmi1", "bmi2", "f16c", "fma", "lzcnt", "popcnt"],
    ),
    // Jolt only names the first three, but Visual Studio's option turns on all of them.
    (
        "JPH_USE_AVX512",
        &["avx512f", "avx512vl", "avx512dq", "avx512bw", "avx512cd"],
    ),
    ("JPH_USE_LZCNT", &["lzcnt"]),
    ("JPH_USE_TZCNT", &["bmi1"]),
    ("JPH_USE_F16C", &["f16c"]),
    ("JPH_USE_FMADD", &["fma"]),
];

/// Lists Jolt's sources. Those of a GPU compute backend are empty without its define, but only
/// Apple's compilers take the Metal ones.
fn sources(dir: &Path, metal: bool, files: &mut Vec<PathBuf>) {
    let mut entries: Vec<_> = fs::read_dir(dir)
        .unwrap()
        .map(|entry| entry.unwrap().path())
        .collect();
    entries.sort();
    for path in entries {
        if path.is_dir() {
            sources(&path, metal, files);
        } else if path
            .extension()
            .is_some_and(|extension| extension == "cpp" || metal && extension == "mm")
        {
            files.push(path);
        }
    }
}

/// Writes files that each include several C++ sources, so that the compiler reads the headers they
/// share only a few times. They name no absolute paths, because compilers disagree about the
/// encoding of those.
fn combine(files: &[PathBuf], source: &Path, out: &Path) -> Vec<PathBuf> {
    let (combined, rest): (Vec<_>, Vec<_>) = files
        .iter()
        .partition(|file| file.extension().is_some_and(|extension| extension == "cpp"));
    let mut parts = vec![String::new(); 8];
    for (i, file) in combined.iter().enumerate() {
        let include = match file.strip_prefix(source) {
            Ok(path) => format!("<{}>", path.to_str().unwrap().replace('\\', "/")),
            // The changed copies are next to these files.
            Err(_) => format!("\"{}\"", file.file_name().unwrap().to_str().unwrap()),
        };
        writeln!(parts[i % 8], "#include {include}").unwrap();
    }
    let parts = parts.iter().enumerate().map(|(i, part)| {
        let path = out.join(format!("jolt{i}.cpp"));
        fs::write(&path, part).unwrap();
        path
    });
    parts.chain(rest.into_iter().cloned()).collect()
}

/// The bindings that the published crate includes for these features, if any. The release workflow
/// adds them with bundle-bindings.sh. They fit every 64-bit target.
fn bundled(root: &Path, features: &[&str]) -> Option<PathBuf> {
    if env::var("CARGO_CFG_TARGET_POINTER_WIDTH").unwrap() != "64"
        || env::var_os("JOLT_PHYSICS_DIR").is_some()
    {
        return None;
    }
    let name = if features.is_empty() {
        "default".into()
    } else {
        features.join(",")
    };
    Some(root.join("bindings").join(name)).filter(|dir| dir.is_dir())
}

fn main() {
    for name in ["JOLT_PHYSICS_DIR", "JOLT_BINDINGS_ONLY"] {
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
    let root = PathBuf::from(env::var_os("CARGO_MANIFEST_DIR").unwrap());
    let source = env::var_os("JOLT_PHYSICS_DIR").map_or_else(
        || root.join("vendor/JoltPhysics"),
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
    println!("cargo::rerun-if-changed={}", source.join("Jolt").display());
    let out = PathBuf::from(env::var_os("OUT_DIR").unwrap());

    let apple = env::var("CARGO_CFG_TARGET_VENDOR").unwrap() == "apple";
    let windows = env::var("CARGO_CFG_TARGET_OS").unwrap() == "windows";
    let arch = env::var("CARGO_CFG_TARGET_ARCH").unwrap();
    let x86 = matches!(arch.as_str(), "x86" | "x86_64");
    let target_features = env::var("CARGO_CFG_TARGET_FEATURE").unwrap();
    let target_features: Vec<_> = target_features.split(',').collect();
    let deterministic = cfg!(feature = "cross-platform-deterministic");

    let mut defines = vec!["NDEBUG", "JPH_OBJECT_STREAM", "JPH_USE_CPU_COMPUTE"];
    // The features that change the bindings.
    let mut features = Vec::new();
    for (enabled, feature, define) in [
        (cfg!(feature = "asserts"), "asserts", "JPH_ENABLE_ASSERTS"),
        (
            cfg!(feature = "debug-renderer"),
            "debug-renderer",
            "JPH_DEBUG_RENDERER",
        ),
        (
            cfg!(feature = "double-precision"),
            "double-precision",
            "JPH_DOUBLE_PRECISION",
        ),
        (
            cfg!(feature = "object-layer-u32"),
            "object-layer-u32",
            "JPH_OBJECT_LAYER_BITS=32",
        ),
        (cfg!(feature = "vulkan"), "vulkan", "JPH_USE_VK"),
        (cfg!(feature = "dx12") && windows, "dx12", "JPH_USE_DX12"),
        (cfg!(feature = "metal") && apple, "metal", "JPH_USE_MTL"),
    ] {
        if enabled {
            features.push(feature);
            defines.push(define);
        }
    }
    if deterministic {
        defines.push("JPH_CROSS_PLATFORM_DETERMINISTIC");
    }
    let mut cpu_flags = Vec::new();
    if x86 {
        for (define, features) in X86_FEATURES {
            if features.iter().all(|f| target_features.contains(f)) {
                // Fused operations give other results than separate ones.
                if define != "JPH_USE_FMADD" || !deterministic {
                    defines.push(define);
                }
                // Compilers name bmi1 differently from Rust.
                cpu_flags.extend(
                    features
                        .iter()
                        .filter(|f| **f != "fma" || !deterministic)
                        .map(|f| format!("-m{}", if *f == "bmi1" { "bmi" } else { f })),
                );
            }
        }
    }

    if let Some(bindings) = bundled(&root, &features) {
        println!("cargo::rerun-if-changed={}", bindings.display());
        for name in ["bindings.rs", "bridge.cpp"] {
            // A copy would keep the permissions, and a published crate can be read-only.
            fs::write(out.join(name), fs::read(bindings.join(name)).unwrap()).unwrap();
        }
    } else {
        println!("cargo::rerun-if-env-changed=LIBCLANG_PATH");
        let mut clang_args = cpu_flags.clone();
        // SIMD types differ between architectures. Parse the headers for the target's.
        let target = env::var("TARGET").unwrap();
        if env::var("HOST").unwrap().split('-').next() != target.split('-').next() {
            clang_args.push(format!("--target={target}"));
        }
        generate::generate(&source, &out, &defines, &clang_args);
    }

    // Checks, lints and docs don't link Jolt, so they can skip the slow part. Tests and apps can't.
    if env::var_os("JOLT_BINDINGS_ONLY").is_some() {
        return;
    }

    let mut files = Vec::new();
    sources(
        &source.join("Jolt"),
        features.contains(&"metal"),
        &mut files,
    );
    adjust::adjust(&mut files, &out);
    let files = combine(&files, &source, &out);

    let mut native = cc::Build::new();
    native
        .cpp(true)
        .std("c++17")
        .opt_level(3)
        .debug(false)
        .warnings(false)
        .include(&source)
        // The bridge takes the longest, so start with it.
        .file(out.join("bridge.cpp"))
        .files(files)
        .flags(defines.iter().map(|define| format!("-D{define}")));
    if cfg!(feature = "vulkan") {
        println!("cargo::rerun-if-env-changed=VULKAN_SDK");
        if let Some(sdk) = env::var_os("VULKAN_SDK") {
            native.include(Path::new(&sdk).join("include"));
        }
    }
    // These follow the options in Jolt's CMake files.
    let compiler = native.get_compiler();
    if compiler.is_like_msvc() {
        native.flags([
            "/Zc:__cplusplus",
            "/Zc:inline",
            "/fp:except-",
            "/GR-",
            "/Gy",
            "/Gw",
        ]);
        if compiler.is_like_clang_cl() {
            native.flags(&cpu_flags);
        } else {
            native.flag(if deterministic {
                "/fp:precise"
            } else {
                "/fp:fast"
            });
            if defines.contains(&"JPH_USE_AVX512") {
                native.flag("/arch:AVX512");
            } else if defines.contains(&"JPH_USE_AVX2") {
                native.flag("/arch:AVX2");
            } else if defines.contains(&"JPH_USE_AVX") {
                native.flag("/arch:AVX");
            }
        }
    } else {
        native.flags([
            "-fno-rtti",
            "-fno-exceptions",
            "-pthread",
            // GCC notes where its calling convention once changed.
            "-Wno-psabi",
        ]);
        native.flag(if defines.contains(&"JPH_USE_FMADD") {
            "-ffp-contract=fast"
        } else {
            "-ffp-contract=off"
        });
        if x86 {
            // The x87 instructions that 32-bit targets default to are too precise for Jolt.
            native.flags(["-msse2", "-mfpmath=sse"]).flags(&cpu_flags);
        }
        if apple {
            // Older macOS versions lack aligned allocation, but Jolt brings its own.
            native.flag("-faligned-allocation");
        }
    }
    native.compile("Jolt");

    if features.contains(&"dx12") {
        for lib in ["dxgi", "d3d12", "d3dcompiler", "dxguid"] {
            println!("cargo::rustc-link-lib={lib}");
        }
    }
    if features.contains(&"metal") {
        for lib in ["Foundation", "Metal", "MetalKit"] {
            println!("cargo::rustc-link-lib=framework={lib}");
        }
    }
}
