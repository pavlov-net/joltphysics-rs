use super::{Abi, Generator, PROTECTED, emit::counted};
use clang::{Entity, EntityKind};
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
        } else if c.get_kind() == EntityKind::Method
            && c.is_virtual_method()
            // Jolt's macros declare these for its type registry.
            && !matches!(c.get_name().as_deref(), Some("GetRTTI" | "CastTo"))
        {
            let signature = |m: &Entity| (m.get_name(), m.get_type().map(|t| t.get_display_name()));
            // The most derived class comes last. Two bases can also share a signature.
            match methods.iter_mut().find(|m| signature(m) == signature(&c)) {
                Some(method) => *method = c,
                None => methods.push(c),
            }
        }
    }
}

/// The parameters that a subclass passes to its base. None if it has a default constructor.
fn base_parameters<'tu>(class: Entity<'tu>) -> Vec<Entity<'tu>> {
    class
        .get_children()
        .into_iter()
        .filter(|c| {
            c.get_kind() == EntityKind::Constructor
                && !c.is_copy_constructor()
                && !c.is_move_constructor()
        })
        .map(|c| c.get_arguments().unwrap())
        .min_by_key(Vec::len)
        .unwrap_or_default()
}

impl<'tu> Generator<'tu> {
    /// Gives protected classes a name that the bridge can use.
    pub(crate) fn protected(&mut self) {
        for class in PROTECTED {
            let (owner, name) = class.rsplit_once("::").unwrap();
            let alias = Abi::class(class).cpp;
            writeln!(
                self.cpp,
                "struct {alias}_access : {owner} {{ using Class = {owner}::{name}; }};\nusing {alias} = {alias}_access::Class;"
            )
            .unwrap();
        }
    }

    /// Lets Rust implement the virtual methods of a class.
    pub(crate) fn subclass(&mut self, class: Entity<'tu>, name: &str) {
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
                | "BodyDrawFilter"
                | "ShapeFilter"
                | "SimShapeFilter"
                | "ObjectLayerFilter"
                | "ObjectLayerPairFilter"
                | "ObjectVsBroadPhaseLayerFilter"
                | "BroadPhaseLayerFilter"
                | "StateRecorder"
                | "PhysicsMaterial"
                | "JobSystemWithBarrier"
                | "ComputeSystem"
                | "ComputeQueue"
                | "ComputeShader"
                | "ComputeBuffer"
        ) {
            return;
        }

        let mut methods = Vec::new();
        virtual_methods(class, &mut methods);
        let shared = counted(class);
        assert!(
            shared || !methods.is_empty(),
            "no callbacks found on {name}"
        );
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
            let mut args = self
                .callback_parameters(method.get_type().unwrap(), "data", None, &forwarded)
                .unwrap();
            let ret = method.get_result_type().unwrap().get_canonical_type();
            let (result, call) = self
                .callback_result(ret, &format!("callbacks.{field}"), &mut args)
                .unwrap();
            let callback = format!("jph_{name}_{field}_callback");
            writeln!(
                self.cpp,
                "extern \"C\" {{ typedef {} {callback}({}); }}",
                result.cpp, args.cpp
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
                "    {} {method_name}({}){qualifier} override {{",
                ret.get_display_name(),
                args.native
            )
            .unwrap();
            let mut signature = format!("unsafe extern \"C\" fn({})", args.rust);
            if result.rs != "()" {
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
            writeln!(overrides, "        {call};\n    }}").unwrap();
            writeln!(self.rust, "    pub {field}: {signature},").unwrap();
        }
        let destructor = if shared {
            self.rust.push_str(
                "    /// Called with the user data once Jolt has released the last reference.
    pub Drop: Option<unsafe extern \"C\" fn(data: *mut ::core::ffi::c_void)>,\n",
            );
            writeln!(
                self.cpp,
                "extern \"C\" {{ typedef void jph_{name}_Drop_callback(void *); }}"
            )
            .unwrap();
            writeln!(fields, "    jph_{name}_Drop_callback *Drop;").unwrap();
            "{ if (callbacks.Drop) callbacks.Drop(data); }"
        } else {
            "= default;"
        };
        self.rust.push_str("}\n");
        writeln!(
            self.cpp,
            r#"struct jph_{name}_callbacks {{
{fields}}};
struct jph_{name}_proxy final : JPH::{name} {{
    void *data;
    jph_{name}_callbacks callbacks;
    template<class... Args> jph_{name}_proxy(void *d, const jph_{name}_callbacks &c, Args &&...args)
        : JPH::{name}(std::forward<Args>(args)...), data(d), callbacks(c) {{}}
    ~jph_{name}_proxy() override {destructor}
{overrides}}};"#
        )
        .unwrap();
        let label = format!("{name}_from_callbacks");
        self.docs.insert(label.clone(), "Creates an owned object whose methods call into Rust. The second argument points to a callback table that is copied. Its functions receive the first argument as user data. Any others go to the constructor of the base class.

# Safety
Pass a valid table. Keep the callback code and user data live and safe for
concurrent calls. Unregister the object and wait for all calls before dropping it.
Callbacks must not unwind or retain borrowed arguments. Follow Jolt's locking
and access rules for each callback, as bodies may already be locked.".into());
        let table = Abi::new(format!("jph_{name}_callbacks"), format!("{name}Callbacks")).ptr(true);
        let base = Abi::class(&format!("JPH::{name}"));
        let mut inputs = vec![Abi::user_data(), table];
        let mut values = String::from("a0, *a1");
        for parameter in base_parameters(class) {
            let (abi, pass) = self
                .param(parameter.get_type().unwrap(), &format!("a{}", inputs.len()))
                .unwrap();
            inputs.push(abi);
            write!(values, ", {pass}").unwrap();
        }
        self.emit(
            &label,
            &inputs,
            &base.owned(),
            &format!("return own(new jph_{name}_proxy({values}))"),
        );
        let label = format!("{name}_callback_data");
        self.docs.insert(
            label.clone(),
            format!("Returns the user data.\n\n# Safety\nThe object must come from `{name}_from_callbacks`."),
        );
        self.emit(
            &label,
            &[base.ptr(true)],
            &Abi::user_data(),
            &format!("return static_cast<const jph_{name}_proxy *>(a0)->data"),
        );
    }
}
