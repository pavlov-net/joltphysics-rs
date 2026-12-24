//! Generates the C++ bridge and Rust bindings for Jolt.

use clang::{Accessibility, Clang, Entity, EntityKind as K, Index, Unsaved};
use std::{fs, mem::ManuallyDrop, path::Path, process::Command};

fn headers(dir: &Path, names: &mut Vec<String>, root: &Path) {
    for entry in fs::read_dir(dir).unwrap() {
        let path = entry.unwrap().path();
        let name = path
            .strip_prefix(root)
            .unwrap()
            .to_str()
            .unwrap()
            .replace('\\', "/");
        if path.is_dir() {
            if !matches!(
                name.as_str(),
                "Shaders" | "Renderer" | "Compute/DX12" | "Compute/MTL" | "Compute/VK"
            ) {
                headers(&path, names, root);
            }
        } else if name.ends_with(".h")
            && !name.starts_with("Compute/CPU/")
            && !matches!(
                name.as_str(),
                "Core/IncludeWindows.h" | "ObjectStream/ObjectStreamTypes.h" | "Jolt.h"
            )
        {
            names.push(name);
        }
    }
}

fn public(e: Entity) -> bool {
    !matches!(
        e.get_accessibility(),
        Some(Accessibility::Private | Accessibility::Protected)
    )
}

/// The macOS SDK's path. Apple's compilers find the SDK themselves, but libclang doesn't.
fn macos_sdk() -> String {
    let output = Command::new("xcrun")
        .args(["--sdk", "macosx", "--show-sdk-path"])
        .output()
        .expect("could not run xcrun. Install Xcode or its command line tools");
    assert!(
        output.status.success(),
        "xcrun could not find the macOS SDK:\n{}",
        String::from_utf8_lossy(&output.stderr)
    );
    String::from_utf8(output.stdout).unwrap().trim().into()
}

/// Writes the bridge, the bindings and reports of what they cover to `out`.
/// `clang_args` select the target and instruction set when they differ from the host's defaults.
/// Call this once per process, because libclang stays loaded.
pub(crate) fn generate(source: &Path, out: &Path, defines: &[&str], clang_args: &[String]) {
    fs::create_dir_all(out).unwrap();
    let mut names = Vec::new();
    let root = source.join("Jolt");
    headers(&root, &mut names, &root);
    names.sort();
    let mut includes = String::from(
        "#include <Jolt/Jolt.h>\n#include <Jolt/Physics/PhysicsSystem.h>\n#include <Jolt/Physics/Collision/Shape/ScaleHelpers.h>\n#include <Jolt/Compute/CPU/ComputeSystemCPU.h>\n#include <Jolt/Shaders/HairWrapper.h>\n",
    );
    if defines.contains(&"JPH_DEBUG_RENDERER") {
        includes.push_str("#include <Jolt/Renderer/DebugRendererSimple.h>\n");
    }
    for name in names {
        includes.push_str(&format!("#include <Jolt/{name}>\n"));
    }
    let input = out.join("api.hpp");
    fs::write(&input, &includes).unwrap();
    // Linux defines `size_t` and `uint64_t` as the same type, but macOS doesn't. This makes Jolt's
    // `uint64` a type of its own for the parser, so that the bridge can name each as every platform
    // expects.
    let core = root.join("Core/Core.h");
    let text = fs::read_to_string(&core).unwrap();
    let distinct = text.replace(
        "using uint64 = std::uint64_t;",
        "using uint64 = unsigned long long;",
    );
    assert!(distinct != text, "Review how Core.h defines uint64");

    // Dropping `Clang` unloads libclang, and on Windows the process can then crash as it exits.
    let clang = ManuallyDrop::new(
        Clang::new().expect("set LIBCLANG_PATH to the directory containing libclang"),
    );
    let index = Index::new(&clang, false, false);
    let mut args = vec![
        "-xc++".to_string(),
        "-std=c++17".into(),
        format!("-I{}", source.display()),
        "-ferror-limit=0".into(),
        // libc++ uses this attribute to have Clang print `std::basic_istream<char>` as
        // `std::istream`. Replacing it with one that doesn't matter here gives types the same
        // names with every standard library.
        "-D__preferred_name__(x)=__lto_visibility_public__".into(),
    ];
    args.extend(defines.iter().map(|d| format!("-D{d}")));
    if cfg!(target_os = "macos") {
        args.extend(["-isysroot".into(), macos_sdk()]);
    }
    args.extend_from_slice(clang_args);
    let tu = index
        .parser(input)
        .arguments(&args)
        .unsaved(&[Unsaved::new(core, distinct)])
        .parse()
        .unwrap();
    let errors: Vec<_> = tu
        .get_diagnostics()
        .iter()
        .filter(|d| d.get_severity() >= clang::diagnostic::Severity::Error)
        .map(ToString::to_string)
        .collect();
    assert!(
        errors.is_empty(),
        "could not parse Jolt headers:\n{}",
        errors.join("\n")
    );

    let mut g = Generator {
        double: defines.contains(&"JPH_DOUBLE_PRECISION"),
        cpp: includes,
        ..Generator::default()
    };
    g.cpp.push_str(include_str!("support.hpp"));
    g.docs.insert(
        "install_trace_handler".into(),
        "Routes Jolt diagnostics and failed assertions to stderr. Install before starting threads that use Jolt.".into(),
    );
    g.emit(
        "install_trace_handler",
        &[],
        &Abi::void(),
        "install_handlers()",
    );
    g.protected();
    for n in tu.get_entity().get_children() {
        if n.get_kind() == K::Namespace && n.get_name().as_deref() == Some("JPH") {
            g.scan(n, "JPH");
        }
    }
    let items = std::mem::take(&mut g.items);
    let mut counts = BTreeMap::new();
    for (scope, e) in items.values() {
        *counts.entry((scope, e.get_name())).or_insert(0) += 1;
    }
    for (signature, (scope, e)) in &items {
        let owner = Abi::class(scope);
        let overloaded = counts[&(scope, e.get_name())] > 1;
        let result = match e.get_kind() {
            K::FieldDecl | K::VarDecl => g.field(&owner, *e),
            K::FunctionTemplate
                if owner.rs == "HairSettings_GridSampler"
                    && e.get_name().as_deref() == Some("Sample") =>
            {
                g.grid_sample(&owner, *e)
            }
            K::FunctionTemplate | K::ClassTemplate => Err("template".into()),
            _ => g.function(&owner, *e, overloaded),
        };
        match result {
            Ok(name) => {
                writeln!(g.report, "{signature}\t{name}").unwrap();
            }
            Err(reason) => {
                writeln!(g.skipped, "{signature}\t{reason}").unwrap();
            }
        }
    }
    g.records();
    g.views();
    g.callables();
    g.streams();
    if defines.contains(&"JPH_DEBUG_RENDERER") {
        g.debug();
    }
    g.collectors();
    g.queries();
    g.containers();
    let types = audit::audit(&g);
    for name in std::mem::take(&mut g.types).into_keys() {
        g.opaque(&name);
    }
    g.rust
        .push_str("#[cfg(test)] #[test] fn every_generated_entry_point_links() {\n");
    for symbol in &g.symbols {
        writeln!(g.rust, "::std::hint::black_box({symbol} as *const ());").unwrap();
    }
    g.rust.push_str("}\n");
    // libclang spells these types out.
    let cpp = g
        .cpp
        .replace("unsigned long long", "uint64_t")
        .replace("unsigned long", "size_t");
    assert!(
        !cpp.split(|c: char| !c.is_ascii_alphanumeric() && c != '_')
            .any(|word| word == "long"),
        "The size of long depends on the platform, so the bridge can't use it"
    );
    for (name, text) in [
        ("types.tsv", &types),
        ("bridge.cpp", &cpp),
        ("bindings.rs", &g.rust),
        ("api.tsv", &g.report),
        ("unbound.tsv", &g.skipped),
    ] {
        fs::write(out.join(name), text).unwrap();
    }
}

mod audit;
mod callables;
mod callbacks;
mod collectors;
mod containers;
mod debug;
mod emit;
mod inherited;
mod queries;
mod streams;
mod subclasses;
mod types;
mod values;
mod views;
use std::{
    collections::{BTreeMap, BTreeSet},
    fmt::Write,
};
use types::{Abi, PROTECTED, cpp_name, ident, scalar, simd};

#[derive(Default)]
struct Generator<'tu> {
    double: bool,
    types: BTreeMap<String, clang::Type<'tu>>,
    items: BTreeMap<String, (String, Entity<'tu>)>,
    symbols: BTreeSet<String>,
    deletable: BTreeSet<String>,
    signatures: Vec<audit::Signature>,
    abi_aliases: BTreeMap<String, String>,
    callback_args: Vec<Abi>,
    callback_aliases: BTreeMap<String, Vec<String>>,
    docs: BTreeMap<String, String>,
    callbacks: BTreeSet<String>,
    records: BTreeMap<String, Option<values::Value>>,
    constructors: BTreeMap<String, Vec<(String, Entity<'tu>)>>,
    rust: String,
    cpp: String,
    report: String,
    skipped: String,
}

impl<'tu> Generator<'tu> {
    fn scan(&mut self, e: Entity<'tu>, scope: &str) {
        for c in e.get_children() {
            let Some(name) = c.get_name().filter(|n| !n.is_empty()) else {
                continue;
            };
            let q = format!("{scope}::{name}");
            if !public(c) && !PROTECTED.contains(&q.as_str()) || simd(&q) {
                continue;
            }
            match c.get_kind() {
                K::Namespace => self.scan(c, &q),
                K::ClassDecl | K::StructDecl
                    if c.is_definition() && !c.is_anonymous() && c.get_template().is_none() =>
                {
                    let obj = Abi::class(&q);
                    self.class(c, &obj);
                    self.scan(c, &q);
                }
                K::EnumDecl if c.is_definition() && !c.is_anonymous() => self.enumeration(c),
                K::FieldDecl
                | K::VarDecl
                | K::Method
                | K::Constructor
                | K::FunctionDecl
                | K::ClassTemplate
                | K::FunctionTemplate
                | K::ConversionFunction => {
                    if name.starts_with("operator new") || name.starts_with("operator delete") {
                        continue;
                    }
                    if c.get_semantic_parent() != c.get_lexical_parent() {
                        continue;
                    }
                    let signature = format!(
                        "{q}\t{}",
                        c.get_type().map_or_default(|t| t.get_display_name())
                    );
                    self.items.insert(signature, (scope.to_string(), c));
                }
                _ => {}
            }
        }
    }
}
