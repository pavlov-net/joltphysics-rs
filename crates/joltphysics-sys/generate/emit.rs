use super::*;
use clang::TypeKind as T;
use values::{Use, Value, id, primitive};

fn operation(name: &str) -> &str {
    match name {
        "operator=" => "assign",
        "operator==" => "eq",
        "operator!=" => "ne",
        "operator[]" => "index",
        "operator<" => "lt",
        "operator>" => "gt",
        "operator()" => "call",
        "operator+" => "add",
        "operator-" => "sub",
        "operator*" => "mul",
        "operator/" => "div",
        "operator^" => "xor",
        "operator~" => "not",
        "operator&" => "and",
        "operator|" => "or",
        "operator++" => "inc",
        "operator+=" => "add_assign",
        "operator-=" => "sub_assign",
        "operator*=" => "mul_assign",
        "operator/=" => "div_assign",
        "operator|=" => "or_assign",
        "operator&=" => "and_assign",
        "operator^=" => "xor_assign",
        _ => name,
    }
}

/// The name of a type whose precision depends on the build, so that overloads keep their names.
fn precise(t: &clang::Type) -> Option<&'static str> {
    let name = t.get_display_name();
    let name = name
        .trim_start_matches("const ")
        .trim_start_matches("JPH::");
    ["RVec3", "RMat44"].into_iter().find(|alias| {
        name.strip_prefix(alias)
            .is_some_and(|rest| matches!(rest, "" | "Arg" | " &"))
    })
}

/// The class that a base specifier names.
fn definition(base: Entity) -> Option<Entity> {
    base.get_type()?
        .get_canonical_type()
        .get_declaration()?
        .get_definition()
}

/// Whether a class or one of its bases fits.
fn inherits(class: Entity, fits: &impl Fn(Entity) -> bool) -> bool {
    fits(class)
        || class
            .get_children()
            .into_iter()
            .filter(|c| c.get_kind() == K::BaseSpecifier)
            .filter_map(definition)
            .any(|base| inherits(base, fits))
}

/// Whether objects of the class count their references.
pub(crate) fn counted(class: Entity) -> bool {
    inherits(class, &|c| {
        counts_itself(c) || c.get_name().as_deref() == Some("RefTarget")
    })
}

/// Whether the class implements a reference count of its own.
fn counts_itself(class: Entity) -> bool {
    class
        .get_children()
        .iter()
        .any(|m| m.get_kind() == K::Method && m.get_name().as_deref() == Some("AddRef"))
}

/// Whether releasing an object through a pointer to the base does the same as through the class.
fn releases(base: Entity, class: Entity) -> bool {
    let Some(base) = definition(base) else {
        return false;
    };
    inherits(base, &|c| {
        c.get_children()
            .iter()
            .any(|m| m.get_kind() == K::Destructor && m.is_virtual_method() && public(*m))
    }) && counted(base) == counted(class)
}

impl<'tu> Generator<'tu> {
    /// Finishes a function that returns a plain value, or writes it to an added last argument.
    pub(crate) fn lower(
        value: &Value,
        expr: &str,
        label: &mut String,
        args: &mut Vec<Abi>,
    ) -> (Abi, String) {
        if value.is_scalar() {
            let abi = value.abi.clone();
            let body = format!("return store<{}>({expr})", abi.cpp);
            (abi, body)
        } else {
            label.push_str("_into");
            args.push(value.abi.ptr(false));
            let body = format!("convert({expr}, *a{})", args.len() - 1);
            (Abi::void(), body)
        }
    }

    pub(crate) fn emit(&mut self, name: &str, args: &[Abi], result: &Abi, body: &str) {
        assert!(
            self.symbols.insert(name.to_owned()),
            "duplicate symbol {name}"
        );
        let join = |rs| {
            args.iter()
                .enumerate()
                .map(|(i, a)| {
                    if rs {
                        format!("a{i}: {}", a.rs)
                    } else {
                        format!("{} a{i}", a.cpp)
                    }
                })
                .collect::<Vec<_>>()
                .join(", ")
        };
        writeln!(
            self.cpp,
            "extern \"C\" {} jph_{name}({}) noexcept {{ {body}; }}",
            result.cpp,
            join(false)
        )
        .unwrap();
        self.signatures
            .push(audit::Signature::new(name, args, result));
        let doc = self
            .docs
            .remove(name)
            .map_or_default(|doc| format!("#[doc = {doc:?}] "));
        // Owned is a transparent non-null pointer, so None is the null pointer.
        let output = match result.rs.strip_prefix("*mut ") {
            Some(class) if result.nullable => format!("Option<Owned<{class}>>"),
            Some(class) if result.owned => format!("Owned<{class}>"),
            _ => result.rs.clone(),
        };
        writeln!(
            self.rust,
            "unsafe extern \"C\" {{ {doc}#[link_name = \"jph_{name}\"] pub fn {name}({}) -> {}; }}",
            join(true),
            output
        )
        .unwrap();
    }

    pub(crate) fn opaque(&mut self, name: &str) {
        writeln!(self.rust, "#[repr(C)] pub struct {name} {{ _opaque: [u8; 0], _pin: ::core::marker::PhantomData<(*mut u8, ::core::marker::PhantomPinned)> }}").unwrap();
    }

    pub(crate) fn delete(&mut self, obj: &Abi) {
        if !self.deletable.insert(obj.rs.clone()) {
            return;
        }
        let name = &obj.rs;
        self.emit(
            &format!("{name}_delete"),
            &[obj.ptr(false)],
            &Abi::void(),
            "destroy(a0)",
        );
        writeln!(self.rust,"unsafe impl Delete for {name} {{ unsafe fn delete(ptr: *mut Self) {{ unsafe {{ {name}_delete(ptr) }} }} }}").unwrap();
    }

    /// Lets an owner of the class become an owner of the base.
    fn upcast(&mut self, obj: &Abi, base: &Abi) {
        self.delete(base);
        writeln!(
            self.cpp,
            "static_assert(std::has_virtual_destructor_v<{1}> && Intrusive<{0}>::value == Intrusive<{1}>::value);",
            obj.cpp, base.cpp
        )
        .unwrap();
        writeln!(
            self.rust,
            "unsafe impl Upcast<{1}> for {0} {{ unsafe fn upcast(ptr: *mut Self) -> *mut {1} {{ unsafe {{ {0}_as_{1}(ptr) }} }} }}",
            obj.rs, base.rs
        )
        .unwrap();
    }

    pub(crate) fn construct(&mut self, obj: &Abi) {
        self.emit(
            &format!("{}_new", obj.rs),
            &[],
            &obj.owned(),
            &format!("return own(new {}())", obj.cpp),
        );
    }

    pub(crate) fn enumeration(&mut self, e: Entity) {
        let name = ident(
            &e.get_type()
                .unwrap()
                .get_canonical_type()
                .get_display_name(),
        );
        let underlying =
            scalar(e.get_enum_underlying_type().unwrap().get_canonical_type()).unwrap();
        writeln!(self.rust,"#[repr(transparent)] #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)] pub struct {name}(pub {});\nimpl {name} {{",underlying.rs).unwrap();
        for v in e
            .get_children()
            .iter()
            .filter(|v| v.get_kind() == K::EnumConstantDecl)
        {
            let label = v.get_name().unwrap();
            let (signed, unsigned) = v.get_enum_constant_value().unwrap();
            let value = if underlying.rs.starts_with('i') {
                signed.to_string()
            } else {
                unsigned.to_string()
            };
            writeln!(self.rust, "pub const {label}: Self = Self({value});").unwrap();
        }
        self.rust.push_str("}\n");
    }

    pub(crate) fn class(&mut self, class: Entity<'tu>, obj: &Abi) {
        self.ty(class.get_type().unwrap()).unwrap();
        self.subclass(class, &obj.rs);
        let members = class.get_children();
        for alias in members.iter().filter(|m| public(**m)) {
            if matches!(alias.get_kind(), K::TypeAliasDecl | K::TypedefDecl)
                && let Some(t) = alias.get_typedef_underlying_type()
                && let Some(name) = alias.get_name()
            {
                let t = t.get_canonical_type();
                let cpp = t.get_display_name();
                if Self::needs_callback_adapter(t)
                    || (cpp.starts_with("std::") && cpp.contains("::function<"))
                {
                    self.callback_aliases
                        .entry(cpp)
                        .or_default()
                        .push(format!("{}_{name}", obj.rs));
                }
            }
        }
        let destructible = !members
            .iter()
            .any(|m| m.get_kind() == K::Destructor && !public(*m));
        if destructible {
            self.delete(obj);
            if !class.is_abstract_record()
                && !matches!(
                    obj.rs.as_str(),
                    "BodyLockRead"
                        | "BodyLockWrite"
                        | "BodyLockMultiRead"
                        | "BodyLockMultiWrite"
                        | "BodyLockInterfaceNoLock"
                        | "BodyLockInterfaceLocking"
                        | "ShapeCast"
                        | "ContactConstraintManager_ContactAllocator"
                )
                && !members.iter().any(|m| m.get_kind() == K::Constructor)
            {
                self.construct(obj);
            }
        }
        let name = &obj.rs;
        let cpp = &obj.cpp;
        if destructible && counts_itself(class) && !class.is_abstract_record() {
            let label = format!("{name}_free");
            self.docs.insert(
                label.clone(),
                "Deletes the object, whatever its reference count. Its class leaves this to the owner once the last reference is released.".into(),
            );
            self.emit(&label, &[obj.ptr(false)], &Abi::void(), "delete a0");
        }
        self.emit(
            &format!("{name}_at"),
            &[obj.ptr(true), Abi::size()],
            &obj.ptr(true),
            "return a0 + a1",
        );
        for base in members
            .iter()
            .filter(|c| public(**c) && c.get_kind() == K::BaseSpecifier)
        {
            let t = base.get_type().unwrap().get_canonical_type();
            if !t.get_display_name().contains('<')
                || t.get_display_name().starts_with("JPH::CollisionCollector<")
            {
                let b = self.ty(t).unwrap();
                self.emit(
                    &format!("{name}_as_{}", b.rs),
                    &[obj.ptr(false)],
                    &b.ptr(false),
                    "return a0",
                );
                self.emit(
                    &format!("{name}_as_const_{}", b.rs),
                    &[obj.ptr(true)],
                    &b.ptr(true),
                    "return a0",
                );
                if !base.is_virtual_base() && b.rs != "NonCopyable" {
                    let label = format!("{name}_from_{}", b.rs);
                    self.docs.insert(
                        label.clone(),
                        format!("Downcasts without a check. The object must be a `{cpp}`."),
                    );
                    self.emit(
                        &label,
                        &[b.ptr(false)],
                        &obj.ptr(false),
                        &format!("return static_cast<{cpp} *>(a0)"),
                    );
                }
                if destructible && releases(*base, class) {
                    self.upcast(obj, &b);
                }
            }
            if t.get_display_name().starts_with("JPH::RefTarget<") {
                self.emit(
                    &format!("{name}_AddRef"),
                    &[obj.ptr(true)],
                    &Abi::void(),
                    "a0->AddRef()",
                );
                self.emit(
                    &format!("{name}_Release"),
                    &[obj.ptr(true)],
                    &Abi::void(),
                    "a0->Release()",
                );
                self.emit(
                    &format!("{name}_GetRefCount"),
                    &[obj.ptr(true)],
                    &Abi::id(),
                    "return a0->GetRefCount()",
                );
            }
        }
        self.inherited(obj);
        if [
            "BodyLockRead",
            "BodyLockWrite",
            "BodyLockMultiRead",
            "BodyLockMultiWrite",
        ]
        .contains(&name.as_str())
        {
            let mut args = vec![Abi::class("JPH::BodyLockInterface").ptr(true)];
            let mut get = vec![obj.ptr(true)];
            let (init, query) = if name.contains("Multi") {
                args.push(Abi::class("JPH::BodyID").ptr(true));
                args.push(Abi::new("int", "i32"));
                get.push(Abi::new("int", "i32"));
                ("*a0, a1, a2", "return a0->GetBody(a1)")
            } else {
                for check in ["Succeeded", "SucceededAndIsInBroadPhase"] {
                    self.emit(
                        &format!("{name}_{check}"),
                        &get,
                        &Abi::bool(),
                        &format!("return a0->{check}()"),
                    );
                }
                args.push(Abi::id());
                ("*a0, load<JPH::BodyID>(a1)", "return &a0->GetBody()")
            };
            self.emit(
                &format!("{name}_new"),
                &args,
                &obj.owned(),
                &format!("return own(new {cpp}({init}))"),
            );
            self.emit(
                &format!("{name}_GetBody"),
                &get,
                &Abi::class("JPH::Body").ptr(name.ends_with("Read")),
                query,
            );
        }
    }

    pub(crate) fn field(&mut self, owner: &Abi, e: Entity<'tu>) -> Result<String, String> {
        let name = e.get_name().unwrap();
        let mut t = e.get_type().unwrap().get_canonical_type();
        let global = e.get_kind() == K::VarDecl;
        let read_only = t.is_const_qualified();
        let mut args = Vec::new();
        let mut expr = if global {
            format!("{}::{name}", owner.cpp)
        } else {
            format!("a0->{name}")
        };
        let mut indices = Vec::new();
        while t.get_kind() == T::ConstantArray {
            expr.push_str(&format!("[a{}]", indices.len() + usize::from(!global)));
            indices.push(Abi::size());
            t = t.get_element_type().unwrap();
        }
        let abi = self.ty(t)?;
        let plain = primitive(&cpp_name(t));
        let borrow = plain.is_none() && matches!(t.get_kind(), T::Record | T::LValueReference);
        if !global {
            args.push(owner.ptr(!borrow || t.is_const_qualified()));
        }
        args.extend(indices);
        let mut label = format!("{}_{}", owner.rs, name);
        let access = if borrow {
            "Borrows the native field."
        } else {
            "Reads the native field."
        };
        let doc = format!("`{}::{name}`. {access}", owner.cpp);
        if borrow {
            self.docs.insert(label.clone(), doc);
            let ret = if t.get_kind() == T::Record {
                abi.ptr(t.is_const_qualified())
            } else {
                abi.clone()
            };
            self.emit(&label, &args, &ret, &format!("return &{expr}"));
            if !global && t.get_kind() == T::Record && !t.is_const_qualified() {
                args[0] = owner.ptr(true);
                self.emit(
                    &format!("{label}_const"),
                    &args,
                    &abi.ptr(true),
                    &format!("return &{expr}"),
                );
            }
        } else {
            let idx = args.len();
            let (ret, body) = match &plain {
                Some(value) => Self::lower(value, &expr, &mut label, &mut args),
                None => (abi.clone(), format!("return {expr}")),
            };
            self.docs.insert(label.clone(), doc);
            self.emit(&label, &args, &ret, &body);
            args.truncate(idx);
            if !read_only && !t.is_const_qualified() {
                if !global {
                    args[0] = owner.ptr(false);
                }
                let (input, body) = match plain {
                    Some(v) if v.is_scalar() => (v.abi, format!("convert(a{idx}, {expr})")),
                    Some(v) => (v.abi.ptr(true), format!("convert(*a{idx}, {expr})")),
                    None => (abi, format!("{expr} = a{idx}")),
                };
                args.push(input);
                self.emit(
                    &format!("{}_set_{name}", owner.rs),
                    &args,
                    &Abi::void(),
                    &body,
                );
            }
        }
        Ok(label)
    }

    pub(crate) fn function(
        &mut self,
        owner: &Abi,
        e: Entity<'tu>,
        overloaded: bool,
    ) -> Result<String, String> {
        let orig = e.get_name().unwrap();
        if owner.rs == "NonCopyable" && (e.is_copy_constructor() || orig == "operator=") {
            return Err("deleted".into());
        }
        if owner.rs == "QuadTree" && orig == "Init" {
            return Err("private Node template argument".into());
        }
        let ctor = e.get_kind() == K::Constructor;
        let method =
            matches!(e.get_kind(), K::Method | K::ConversionFunction) && !e.is_static_method();
        if e.is_variadic() {
            return Err("variadic".into());
        }
        if ctor && e.get_semantic_parent().unwrap().is_abstract_record() {
            return Err("abstract class".into());
        }
        let conversion = e.get_kind() == K::ConversionFunction;
        let stem = if ctor {
            "new"
        } else if conversion {
            "convert"
        } else {
            operation(&orig)
        };
        if stem.starts_with("operator") {
            return Err("C++ operator".into());
        }
        let mut label = if owner.cpp == "JPH" {
            stem.to_owned()
        } else {
            format!("{}_{stem}", owner.rs)
        };
        let returned = e.get_result_type().map(|t| t.get_canonical_type());
        let borrowed = returned.is_some_and(|t| {
            matches!(t.get_kind(), T::Pointer | T::LValueReference)
                && self.plain_result(t).is_none()
        });
        let mut args = Vec::new();
        let mut receiver = "a0->".to_owned();
        if method {
            let class = e.get_semantic_parent().unwrap().get_type().unwrap();
            match self.plain_param(class, "a0", Use::default()) {
                Some((plain, value))
                    if e.is_const_method() && !borrowed && primitive(&owner.cpp).is_some() =>
                {
                    args.push(plain);
                    receiver = format!("{value}.");
                }
                _ => args.push(owner.ptr(e.is_const_method())),
            }
        }
        let mut params = Vec::new();
        for p in e.get_arguments().unwrap() {
            let name = format!("a{}", args.len());
            let t = p.get_type().unwrap();
            let (ty, pass) = self.param(t, &name)?;
            let usage = Use {
                borrowed: borrowed || ctor,
                // Jolt starts the names of these parameters with `out`, or `io` if it also reads them.
                written: p.get_name().is_some_and(|n| n.starts_with("out")),
            };
            let plain = self.plain_param(t, &name, usage);
            if overloaded {
                label.push('_');
                if p.get_type().unwrap().get_canonical_type().get_kind() == T::RValueReference {
                    label.push_str("move_");
                }
                let raw = precise(&t).unwrap_or(&ty.rs);
                let raw = raw
                    .strip_prefix("*mut ")
                    .or_else(|| raw.strip_prefix("*const "))
                    .unwrap_or(raw);
                label.push_str(
                    &raw.replace("*mut ", "ptr_")
                        .replace("*const ", "const_ptr_")
                        .replace("::std::ffi::", "")
                        .replace("::core::ffi::c_char", "i8"),
                );
            }
            let (ty, pass) = plain.unwrap_or((ty, pass));
            args.push(ty);
            params.push(pass);
        }
        if overloaded && e.is_const_method() {
            label.push_str("_const");
        }
        let params = params.join(", ");
        let target = if method {
            format!("{receiver}{orig}")
        } else {
            format!("{}::{orig}", owner.cpp)
        };
        let call = if conversion {
            format!(
                "static_cast<{}>({})",
                returned.unwrap().get_display_name(),
                receiver
                    .strip_suffix('.')
                    .map_or_else(|| "*a0".to_owned(), str::to_owned)
            )
        } else {
            format!("{target}({params})")
        };
        let plain = match returned {
            Some(t) if !ctor => self.plain_result(t),
            _ => None,
        };
        let (result, body, ownership) = if ctor {
            self.delete(owner);
            if !e.is_move_constructor() && !e.is_copy_constructor() {
                let suffix = label
                    .strip_prefix(&format!("{}_new", owner.rs))
                    .unwrap()
                    .to_string();
                self.constructors
                    .entry(owner.rs.clone())
                    .or_default()
                    .push((suffix, e));
            }
            if let Some(Value { abi, .. }) = id(&owner.cpp) {
                let body = format!("return store<{}>({}({params}))", abi.cpp, owner.cpp);
                (abi, body, "Value")
            } else {
                (
                    owner.owned(),
                    format!("return own(new {}({params}))", owner.cpp),
                    "Owned",
                )
            }
        } else if let Some(plain) = plain {
            let (result, body) = Self::lower(&plain, &call, &mut label, &mut args);
            let ownership = if plain.is_scalar() {
                "Value"
            } else {
                "Writes the result to the last argument"
            };
            (result, body, ownership)
        } else {
            let t = returned.unwrap();
            let r = self.ty(t)?;
            match t.get_kind() {
                T::Record => {
                    // Template specializations and SIMD records can have no scanned class declaration.
                    self.delete(&r);
                    (
                        r.owned(),
                        format!("return own(new {}({call}))", r.cpp),
                        "Owned",
                    )
                }
                T::LValueReference
                    if t.get_pointee_type().unwrap().get_kind() == T::ConstantArray =>
                {
                    (r, format!("return {call}"), "Borrowed")
                }
                T::LValueReference => (r, format!("return &({call})"), "Borrowed"),
                T::Pointer if Self::needs_callback_adapter(t) => (
                    r.owned(),
                    format!("return new {}({call})", r.cpp),
                    "Owned callback snapshot. Keep the original callback alive through any use of this function",
                ),
                T::Pointer => (r, format!("return {call}"), "Raw pointer"),
                _ => (r, format!("return {call}"), "Value"),
            }
        };
        let doc = format!(
            "`{}::{}` — {ownership}. {}",
            owner.cpp,
            e.get_display_name().unwrap(),
            e.get_comment_brief().unwrap_or_default()
        );
        self.docs.insert(label.clone(), doc);
        self.emit(&label, &args, &result, &body);
        Ok(label)
    }
}
