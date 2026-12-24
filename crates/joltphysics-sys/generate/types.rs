use super::*;
use clang::{Type, TypeKind as T};

pub(crate) fn ident(cpp: &str) -> String {
    let name = cpp
        .trim_start_matches("const ")
        .replace("JPH::", "")
        .replace('*', "_ptr_")
        .replace('&', "_ref_");
    name.split(|c: char| !c.is_ascii_alphanumeric() && c != '_')
        .filter(|s| !s.is_empty())
        .collect::<Vec<_>>()
        .join("_")
}

/// The canonical C++ spelling of a type without its outer const.
pub(crate) fn cpp_name(t: Type) -> String {
    let name = t.get_display_name();
    name.trim_start_matches("const ").to_owned()
}

/// Protected classes that appear in the virtual methods of a class that Rust can subclass.
pub(crate) const PROTECTED: &[&str] = &["JPH::JobSystem::Job"];

/// Whether a type stands for SIMD registers, which differ between CPUs and compilers.
pub(crate) fn simd(cpp: &str) -> bool {
    matches!(cpp, "JPH::DVec3::Type" | "float64x2x2_t") || cpp.starts_with("__m")
}

#[derive(Clone)]
pub(crate) struct Abi {
    pub cpp: String,
    pub rs: String,
    /// This result transfers ownership. The Rust signature wraps it in Owned.
    pub owned: bool,
    /// An owned result can be null. The Rust signature wraps it in Option.
    pub nullable: bool,
}

impl Abi {
    pub(crate) fn new(cpp: impl Into<String>, rs: impl Into<String>) -> Self {
        Self {
            cpp: cpp.into(),
            rs: rs.into(),
            owned: false,
            nullable: false,
        }
    }
    pub(crate) fn class(cpp: &str) -> Self {
        let name = ident(cpp);
        if PROTECTED.contains(&cpp) {
            Self::new(format!("jph_{name}"), name)
        } else {
            Self::new(cpp, name)
        }
    }
    pub(crate) fn ptr(&self, constant: bool) -> Self {
        let (c, r) = if constant {
            (" const", "const")
        } else {
            ("", "mut")
        };
        Self::new(format!("{}{c} *", self.cpp), format!("*{r} {}", self.rs))
    }
    pub(crate) fn owned(&self) -> Self {
        Self {
            owned: true,
            ..self.ptr(false)
        }
    }
    pub(crate) fn owned_or_null(&self) -> Self {
        Self {
            nullable: true,
            ..self.owned()
        }
    }
    pub(crate) fn void() -> Self {
        Self::new("void", "()")
    }
    pub(crate) fn bool() -> Self {
        Self::new("bool", "bool")
    }
    pub(crate) fn size() -> Self {
        Self::new("size_t", "usize")
    }
    /// Counts and the plain form of IDs.
    pub(crate) fn id() -> Self {
        Self::new("uint32_t", "u32")
    }
    pub(crate) fn user_data() -> Self {
        Self::new("void", "::core::ffi::c_void").ptr(false)
    }
}

pub(crate) fn scalar(t: Type) -> Result<Abi, String> {
    let name = t.get_display_name();
    let mut cpp = name.trim_start_matches("const ");
    let rs = match t.get_kind() {
        T::Void => return Ok(Abi::void()),
        T::Bool => "bool".into(),
        T::Float => "f32".into(),
        T::Double => "f64".into(),
        T::Enum => ident(cpp),
        // Whether it is signed depends on the platform.
        T::CharS | T::CharU => "::core::ffi::c_char".into(),
        _ if t.is_signed_integer() => {
            let size = t.get_sizeof().unwrap();
            if size == 8 {
                // `long` only has 32 bits on Windows.
                cpp = "int64_t";
            }
            format!("i{}", size * 8)
        }
        _ if t.is_integer() => format!("u{}", t.get_sizeof().unwrap() * 8),
        _ => return Err(format!("unsupported type {name}")),
    };
    Ok(Abi::new(cpp, rs))
}

impl<'tu> Generator<'tu> {
    pub(crate) fn ty(&mut self, t: Type<'tu>) -> Result<Abi, String> {
        let t = t.get_canonical_type();
        let name = t.get_display_name();
        let cpp = name.trim_start_matches("const ").trim_end_matches(" const");
        match t.get_kind() {
            T::Record => {
                if cpp.contains("(unnamed")
                    || cpp.contains("(anonymous")
                    || cpp.contains("lambda at")
                {
                    return Err(format!("unnamed record {cpp}"));
                }
                if simd(cpp) {
                    return Err("SIMD register".into());
                }
                if let Some(d) = t.get_declaration()
                    && !public(d)
                    && !PROTECTED.contains(&cpp)
                {
                    return Err(format!("nonpublic type {cpp}"));
                }
                let abi = Abi::class(cpp);
                if let Some(prev) = self.types.insert(abi.rs.clone(), t) {
                    let other = prev.get_display_name();
                    assert_eq!(
                        other.trim_start_matches("const "),
                        cpp,
                        "ambiguous type name {}",
                        abi.rs
                    );
                }
                Ok(abi)
            }
            T::Pointer | T::LValueReference | T::RValueReference => {
                let inner = t.get_pointee_type().unwrap();
                if inner.get_kind() == T::FunctionPrototype {
                    if Self::needs_callback_adapter(t) {
                        return self.callback_adapter(t);
                    }
                    let mut inputs = Vec::new();
                    for arg in inner.get_argument_types().unwrap() {
                        inputs.push(self.ty(arg)?.rs);
                    }
                    if inner.is_variadic() {
                        inputs.push("...".into());
                    }
                    let result = inner.get_result_type().unwrap();
                    if matches!(
                        result.get_kind(),
                        T::Record | T::LValueReference | T::RValueReference
                    ) {
                        return Err("requires C++ callback result adapter".into());
                    }
                    let result = self.ty(result)?;
                    // A leading const can qualify the return pointee, as in pGetMemberPrimitiveType.
                    let alias = ident(&format!("jph_fn_{name}"));
                    if self.callbacks.insert(alias.clone()) {
                        writeln!(self.cpp, "using {alias} = {name};").unwrap();
                        writeln!(
                            self.rust,
                            "pub type {alias} = Option<unsafe extern \"C\" fn({}) -> {}>;",
                            inputs.join(", "),
                            result.rs
                        )
                        .unwrap();
                    }
                    return Ok(Abi::new(&alias, &alias));
                }
                if inner.get_kind() == T::ConstantArray && t.get_kind() == T::LValueReference {
                    let item = inner.get_element_type().unwrap();
                    return Ok(self
                        .ty(item)?
                        .ptr(inner.is_const_qualified() || item.is_const_qualified()));
                }
                if inner.get_kind() == T::Void {
                    return Ok(
                        Abi::new("void", "::std::ffi::c_void").ptr(inner.is_const_qualified())
                    );
                }
                Ok(self.ty(inner)?.ptr(inner.is_const_qualified()))
            }
            T::ConstantArray => self
                .ty(t.get_element_type().unwrap())
                .map(|a| a.ptr(t.is_const_qualified())),
            T::Enum => {
                if let Some(d) = t.get_declaration()
                    && !public(d)
                {
                    return Err(format!("nonpublic enum {cpp}"));
                }
                scalar(t)
            }
            _ => scalar(t),
        }
    }
    pub(crate) fn param(&mut self, t: Type<'tu>, name: &str) -> Result<(Abi, String), String> {
        let ty = self.ty(t)?;
        let t = t.get_canonical_type();
        if Self::needs_callback_adapter(t) {
            return Ok((ty.ptr(true), format!("{name} ? {name}->native : nullptr")));
        }
        Ok(match t.get_kind() {
            T::Record => (ty.ptr(true), format!("*{name}")),
            T::LValueReference => (ty, format!("*{name}")),
            T::RValueReference => (ty, format!("std::move(*{name})")),
            _ => (ty, name.to_owned()),
        })
    }
}
