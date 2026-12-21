use super::*;
use clang::TypeKind as T;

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

impl<'tu> Generator<'tu> {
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
        self.listeners(class, &obj.rs);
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
                    &Abi::new("uint32_t", "u32"),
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
            let mut args = vec![
                Abi::class("JPH::BodyLockInterface").ptr(true),
                Abi::class("JPH::BodyID").ptr(true),
            ];
            let mut get = vec![obj.ptr(true)];
            let (init, query) = if name.contains("Multi") {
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
                ("*a0, *a1", "return &a0->GetBody()")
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
        let borrow = matches!(t.get_kind(), T::Record | T::LValueReference);
        if !global {
            args.push(owner.ptr(!borrow || t.is_const_qualified()));
        }
        args.extend(indices);
        let label = format!("{}_{}", owner.rs, name);
        let access = if borrow {
            "Borrows the native field."
        } else {
            "Reads the native field."
        };
        self.docs
            .insert(label.clone(), format!("`{}::{name}`. {access}", owner.cpp));
        if borrow {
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
            self.emit(&label, &args, &abi, &format!("return {expr}"));
            if !read_only && !t.is_const_qualified() {
                if !global {
                    args[0] = owner.ptr(false);
                }
                let idx = args.len();
                args.push(abi);
                self.emit(
                    &format!("{}_set_{name}", owner.rs),
                    &args,
                    &Abi::void(),
                    &format!("{expr} = a{idx}"),
                );
            }
        }
        Ok(label)
    }

    // BodyInterface consumes its math arguments synchronously. Construct the SIMD
    // values inside the bridge so callers can pass ordinary, unaligned arrays.
    fn body_components(
        &mut self,
        label: &str,
        args: &[Abi],
        params: &[String],
        method: &str,
        result: &str,
    ) {
        if !matches!(result, "void" | "bool" | "JPH::Vec3") {
            return;
        }
        let mut lowered = args.to_owned();
        let mut inputs = params.to_owned();
        let mut changed = false;
        for (i, arg) in args.iter().enumerate().skip(1) {
            if params[i - 1] != format!("*a{i}") {
                continue;
            }
            let (ty, count, abi) = match arg.rs.as_str() {
                "*const Vec3" => ("JPH::Vec3", 3, Abi::new("const float *", "*const [f32; 3]")),
                "*const DVec3" => (
                    "JPH::DVec3",
                    3,
                    Abi::new("const double *", "*const [f64; 3]"),
                ),
                "*const Quat" => ("JPH::Quat", 4, Abi::new("const float *", "*const [f32; 4]")),
                _ => continue,
            };
            changed = true;
            lowered[i] = abi;
            let lanes = (0..count)
                .map(|j| format!("a{i}[{j}]"))
                .collect::<Vec<_>>()
                .join(",");
            inputs[i - 1] = format!("{ty}({lanes})");
        }
        if !changed {
            return;
        }
        let call = format!("a0->{method}({})", inputs.join(", "));
        let (name, body, output) = if result == "JPH::Vec3" {
            let n = lowered.len();
            lowered.push(Abi::new("float *", "*mut [f32; 3]"));
            (
                format!("{label}_components_into"),
                format!(
                    "const auto v = {call}; a{n}[0] = v.GetX(); a{n}[1] = v.GetY(); a{n}[2] = v.GetZ()"
                ),
                Abi::void(),
            )
        } else {
            let output = if result == "bool" {
                Abi::bool()
            } else {
                Abi::void()
            };
            (
                format!("{label}_components"),
                format!("return {call}"),
                output,
            )
        };
        self.docs.insert(name.clone(),format!("BodyInterface::{method} using XYZ vectors and XYZW rotations. Array pointers need only scalar alignment."));
        self.emit(&name, &lowered, &output, &body);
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
        let mut args = Vec::new();
        if method {
            args.push(owner.ptr(e.is_const_method()));
        }
        let mut params = Vec::new();
        for p in e.get_arguments().unwrap() {
            let (ty, pass) = self.param(p.get_type().unwrap(), &format!("a{}", args.len()))?;
            if overloaded {
                label.push('_');
                if p.get_type().unwrap().get_canonical_type().get_kind() == T::RValueReference {
                    label.push_str("move_");
                }
                let raw = ty
                    .rs
                    .strip_prefix("*mut ")
                    .or_else(|| ty.rs.strip_prefix("*const "))
                    .unwrap_or(&ty.rs);
                label.push_str(
                    &raw.replace("*mut ", "ptr_")
                        .replace("*const ", "const_ptr_")
                        .replace("::std::ffi::", ""),
                );
            }
            args.push(ty);
            params.push(pass);
        }
        if overloaded && e.is_const_method() {
            label.push_str("_const");
        }
        if method
            && owner.rs == "BodyInterface"
            && let Some(ty) = e.get_result_type()
        {
            self.body_components(
                &label,
                &args,
                &params,
                &orig,
                &ty.get_canonical_type().get_display_name(),
            );
        }
        let params = params.join(", ");
        let target = if method {
            format!("a0->{orig}")
        } else {
            format!("{}::{orig}", owner.cpp)
        };
        let call = if conversion {
            format!(
                "static_cast<{}>(*a0)",
                e.get_result_type()
                    .unwrap()
                    .get_canonical_type()
                    .get_display_name()
            )
        } else {
            format!("{target}({params})")
        };
        if !ctor && let Some(ty) = e.get_result_type() {
            let ret = ty.get_canonical_type().get_display_name();
            if matches!(
                ret.as_str(),
                "JPH::DVec3" | "JPH::Vec3" | "JPH::Quat" | "JPH::Vec4"
            ) {
                let mut out = args.clone();
                let n = out.len();
                let lane = if ret == "JPH::DVec3" {
                    Abi::new("double", "f64")
                } else {
                    Abi::new("float", "f32")
                };
                out.push(lane.ptr(false));
                let mut body = format!("const auto value = {call}");
                let axes = if ret.ends_with("Vec3") { "XYZ" } else { "XYZW" };
                for (idx, axis) in axes.chars().enumerate() {
                    write!(body, "; a{n}[{idx}] = value.Get{axis}()").unwrap();
                }
                let symbol = format!("{label}_into");
                self.docs.insert(
                    symbol.clone(),
                    format!(
                        "Writes {} consecutive {} values into the last argument in {axes} order.",
                        axes.len(),
                        lane.rs
                    ),
                );
                self.emit(&symbol, &out, &Abi::void(), &body);
            }
        }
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
            (
                owner.owned(),
                format!("return own(new {}({params}))", owner.cpp),
                "Owned",
            )
        } else {
            let t = e.get_result_type().unwrap().get_canonical_type();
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
