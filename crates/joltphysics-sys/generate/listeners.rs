use super::{Abi, Generator, callbacks::CallbackArgs, scalar};
use clang::{Entity, EntityKind, TypeKind};
use std::fmt::Write;

/// Lists the methods that a subclass can override, including those of the bases.
fn virtual_methods<'tu>(class: Entity<'tu>, methods: &mut Vec<Entity<'tu>>) {
    for c in class.get_children() {
        if c.get_kind() == EntityKind::BaseSpecifier {
            let base = c.get_type().unwrap().get_canonical_type();
            virtual_methods(
                base.get_declaration().unwrap().get_definition().unwrap(),
                methods,
            );
        } else if c.get_kind() == EntityKind::Method && c.is_virtual_method() {
            let signature = |m: &Entity| (m.get_name(), m.get_type().map(|t| t.get_display_name()));
            // The most derived class comes last. Two bases can also share a signature.
            match methods.iter_mut().find(|m| signature(m) == signature(&c)) {
                Some(method) => *method = c,
                None => methods.push(c),
            }
        }
    }
}

impl<'tu> Generator<'tu> {
    pub(crate) fn listeners(&mut self, class: Entity<'tu>, name: &str) {
        if !matches!(
            name,
            "ContactListener"
                | "SoftBodyContactListener"
                | "BodyActivationListener"
                | "PhysicsStepListener"
                | "CharacterContactListener"
                | "GroupFilter"
                | "BroadPhaseLayerInterface"
                | "BodyFilter"
                | "ShapeFilter"
                | "SimShapeFilter"
                | "ObjectLayerFilter"
                | "ObjectLayerPairFilter"
                | "ObjectVsBroadPhaseLayerFilter"
                | "BroadPhaseLayerFilter"
                | "StateRecorder"
        ) {
            return;
        }

        let mut methods = Vec::new();
        virtual_methods(class, &mut methods);
        methods.retain(|m| name != "GroupFilter" || m.get_name().as_deref() == Some("CanCollide"));
        assert!(!methods.is_empty(), "no callbacks found on {name}");
        let default = if methods.iter().any(Entity::is_pure_virtual_method) {
            ""
        } else {
            ", Default"
        };
        writeln!(
            self.rust,
            "/// Optional callbacks use Jolt's base implementation when set to None.
#[repr(C)]
#[derive(Clone, Copy{default})]
pub struct {name}Callbacks {{"
        )
        .unwrap();
        let mut fields = String::new();
        let mut overrides = String::new();
        for method in &methods {
            let method_name = method.get_name().unwrap();
            let args = method.get_arguments().unwrap();
            let overloaded = methods
                .iter()
                .any(|m| m != method && m.get_name().as_ref() == Some(&method_name));
            let field = if overloaded {
                format!("{method_name}_{}", args.len())
            } else {
                method_name.clone()
            };

            let forwarded: Vec<_> = args.iter().map(|arg| arg.get_name().unwrap()).collect();
            let CallbackArgs {
                cpp: cpp_args,
                rust: rust_args,
                native: params,
                forward: arguments,
                ..
            } = self
                .callback_parameters(method.get_type().unwrap(), "data", None, &forwarded)
                .unwrap();

            let ret = method.get_result_type().unwrap().get_canonical_type();
            let layer = ret.get_display_name() == "JPH::BroadPhaseLayer";
            let result = if layer {
                Abi::new("JPH::BroadPhaseLayer", "u8")
            } else {
                scalar(ret).unwrap()
            };
            let callback = format!("jph_{name}_{field}_callback");
            let mut call = format!("callbacks.{field}({arguments})");
            let cpp_ret = if layer {
                call = format!("JPH::BroadPhaseLayer({call})");
                "uint8_t".into()
            } else if ret.get_kind() == TypeKind::Enum {
                call = format!("static_cast<{}>({call})", result.cpp);
                format!("std::underlying_type_t<{}>", result.cpp)
            } else {
                result.cpp.clone()
            };
            writeln!(
                self.cpp,
                "extern \"C\" {{ typedef {cpp_ret} {callback}({cpp_args}); }}"
            )
            .unwrap();
            writeln!(fields, "    {callback} *{field};").unwrap();

            let qualifier = if method.is_const_method() {
                " const"
            } else {
                ""
            };
            writeln!(
                overrides,
                "    {} {method_name}({params}){qualifier} override {{",
                result.cpp
            )
            .unwrap();
            let mut signature = format!("unsafe extern \"C\" fn({rust_args})");
            if ret.get_kind() != TypeKind::Void {
                write!(signature, " -> {}", result.rs).unwrap();
            }
            if !method.is_pure_virtual_method() {
                signature = format!("Option<{signature}>");
                writeln!(
                    overrides,
                    "        if (!callbacks.{field}) return JPH::{name}::{method_name}({});",
                    forwarded.join(", ")
                )
                .unwrap();
            }
            writeln!(overrides, "        return {call};\n    }}").unwrap();
            writeln!(self.rust, "    pub {field}: {signature},").unwrap();
        }
        self.rust.push_str("}\n");
        writeln!(
            self.cpp,
            r#"struct jph_{name}_callbacks {{
{fields}}};
struct jph_{name}_proxy final : JPH::{name} {{
    void *data;
    jph_{name}_callbacks callbacks;
    jph_{name}_proxy(void *d, jph_{name}_callbacks c) : data(d), callbacks(c) {{}}
    ~jph_{name}_proxy() override = default;
{overrides}}};"#
        )
        .unwrap();
        let label = format!("{name}_from_callbacks");
        self.docs.insert(label.clone(), "Creates an owned listener or filter. The second argument points to a callback table that is copied. Its functions receive the first argument as user data.

# Safety
Pass a valid table. Keep the callback code and user data live and safe for
concurrent calls. Unregister the object and wait for all calls before dropping it.
Callbacks must not unwind or retain borrowed arguments. Follow Jolt's locking
and access rules for each callback, as bodies may already be locked.".into());
        let context = Abi::user_data();
        let table = Abi::new(format!("jph_{name}_callbacks"), format!("{name}Callbacks")).ptr(true);
        let base = Abi::class(&format!("JPH::{name}"));
        self.emit(
            &label,
            &[context, table],
            &base.owned(),
            &format!("return own(new jph_{name}_proxy(a0, *a1))"),
        );
    }
}
