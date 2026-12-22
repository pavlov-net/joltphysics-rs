//! Plain values cross the ABI as arrays, integers and generated `#[repr(C)]` structs,
//! so callers never allocate a native object to pass an argument or read a result.

use super::*;
use clang::{Availability, TypeKind as T};

/// The plain form of a C++ type. `convert` in the bridge copies in both directions.
#[derive(Clone)]
pub(crate) struct Value {
    pub abi: Abi,
    /// Every part of the C++ value is in the plain form, so one can replace the other.
    pub complete: bool,
    pub default: bool,
    size: usize,
    align: usize,
}

impl Value {
    fn plain(abi: Abi, size: usize) -> Self {
        Self {
            abi,
            complete: true,
            default: true,
            size,
            align: size,
        }
    }

    /// Passed and returned by value rather than through a pointer.
    pub(crate) fn is_scalar(&self) -> bool {
        self.size == self.align && !self.abi.rs.starts_with('[') && !self.abi.rs.ends_with("Data")
    }

    fn array(&self, n: usize) -> Self {
        Self {
            abi: Abi::new(
                format!("Lanes<{}, {n}>", self.abi.cpp),
                format!("[{}; {n}]", self.abi.rs),
            ),
            size: self.size * n,
            ..self.clone()
        }
    }
}

struct Field {
    name: String,
    value: Value,
    doc: Option<String>,
}

#[derive(Default)]
struct Fields {
    list: Vec<Field>,
    partial: bool,
}

/// How a function uses a parameter.
#[derive(Clone, Copy, Default)]
pub(crate) struct Use {
    /// The result can point into the argument, or the new object can keep a reference to it.
    pub borrowed: bool,
    /// The function sets the argument without reading it.
    pub written: bool,
}

/// The lane type and count of a Jolt math type.
fn lanes(cpp: &str) -> Option<(&'static str, usize)> {
    let name = cpp.strip_prefix("JPH::")?;
    if let Some(n) = name.strip_prefix("Vector<") {
        return Some(("float", n.strip_suffix('>')?.parse().ok()?));
    }
    Some(match name {
        "Float2" => ("float", 2),
        "Vec3" | "Float3" => ("float", 3),
        "Vec4" | "Quat" | "Float4" => ("float", 4),
        "Mat44" => ("float", 16),
        "UVec4" => ("uint32_t", 4),
        "DVec3" | "Double3" => ("double", 3),
        "DMat44" => ("double", 16),
        _ => return None,
    })
}

/// The plain form of a Jolt math type.
pub(crate) fn math(cpp: &str) -> Option<Value> {
    let (lane, n) = lanes(cpp)?;
    let (rs, size) = match lane {
        "float" => ("f32", 4),
        "uint32_t" => ("u32", 4),
        _ => ("f64", 8),
    };
    Some(Value::plain(Abi::new(lane, rs), size).array(n))
}

/// The plain form of a class that wraps an integer.
pub(crate) fn id(cpp: &str) -> Option<Value> {
    let (abi, size) = match cpp {
        "JPH::BodyID" | "JPH::SubShapeID" | "JPH::CharacterID" => (Abi::id(), 4),
        "JPH::BroadPhaseLayer" => (Abi::new("uint8_t", "u8"), 1),
        _ => return None,
    };
    Some(Value::plain(abi, size))
}

/// The plain form of a math type or ID. Rust never sees native ones.
pub(crate) fn primitive(cpp: &str) -> Option<Value> {
    id(cpp).or_else(|| math(cpp))
}

/// What a parameter passes by value or reference, and whether it is constant.
fn passed(t: clang::Type<'_>) -> Option<(clang::Type<'_>, bool)> {
    let t = t.get_canonical_type();
    let (inner, constant) = match t.get_kind() {
        T::Record => (t, true),
        T::LValueReference => {
            let inner = t.get_pointee_type().unwrap().get_canonical_type();
            (inner, inner.is_const_qualified())
        }
        _ => return None,
    };
    (inner.get_kind() == T::Record).then_some((inner, constant))
}

/// The object that a `Ref` or `RefConst` points to, and whether it is constant.
pub(crate) fn pointee(t: clang::Type<'_>) -> Option<(clang::Type<'_>, bool)> {
    let constant = match cpp_name(t).split_once('<')?.0 {
        "JPH::Ref" => false,
        "JPH::RefConst" => true,
        _ => return None,
    };
    Some((t.get_template_argument_types()?[0]?, constant))
}

fn default_constructible(class: Entity) -> bool {
    fn constructor(class: Entity, base: bool) -> bool {
        let members = class.get_children();
        let mut declared = members
            .iter()
            .filter(|c| c.get_kind() == K::Constructor)
            .peekable();
        if declared.peek().is_none() {
            // The implicit constructor needs one in every base.
            return members
                .iter()
                .filter(|c| c.get_kind() == K::BaseSpecifier)
                .filter_map(|c| c.get_type()?.get_canonical_type().get_declaration())
                .all(|c| constructor(c, true));
        }
        declared.any(|c| {
            // A derived class can also use a protected constructor.
            (public(*c) || base && c.get_accessibility() == Some(Accessibility::Protected))
                && c.get_availability() == Availability::Available
                && c.get_arguments().is_some_and(|args| args.is_empty())
        })
    }
    !class.is_abstract_record() && constructor(class, false)
}

impl<'tu> Generator<'tu> {
    pub(crate) fn value(&mut self, t: clang::Type<'tu>) -> Option<Value> {
        let t = t.get_canonical_type();
        let cpp = cpp_name(t);
        match t.get_kind() {
            T::ConstantArray => Some(self.value(t.get_element_type()?)?.array(t.get_size()?)),
            T::Record => primitive(&cpp).or_else(|| self.record(t, &cpp)),
            T::Void => None,
            T::Enum => {
                let abi = self.ty(t).ok()?;
                Some(Value::plain(abi, t.get_sizeof().ok()?))
            }
            _ => Some(Value::plain(scalar(t).ok()?, t.get_sizeof().ok()?)),
        }
    }

    fn record(&mut self, t: clang::Type<'tu>, cpp: &str) -> Option<Value> {
        if cpp.contains('<') || !cpp.starts_with("JPH::") || self.ty(t).is_err() {
            return None;
        }
        let class = t.get_declaration()?.get_definition()?;
        let name = ident(cpp);
        if let Some(known) = self.records.get(&name) {
            return known.clone();
        }
        let mut fields = Fields::default();
        self.record_fields(class, &mut fields);
        let value = (!fields.list.is_empty()).then(|| self.emit_record(class, cpp, &name, &fields));
        self.records.insert(name, value.clone());
        value
    }

    fn record_fields(&mut self, class: Entity<'tu>, fields: &mut Fields) {
        for c in class.get_children() {
            match c.get_kind() {
                K::BaseSpecifier => {
                    let base = c.get_type().unwrap().get_canonical_type();
                    let decl = base.get_declaration().and_then(|d| d.get_definition());
                    match decl {
                        Some(d) if public(c) && !cpp_name(base).contains('<') => {
                            self.record_fields(d, fields);
                        }
                        _ => fields.partial = true,
                    }
                }
                K::UnionDecl if c.is_anonymous() => {
                    // One member that covers the whole union stands for all of them.
                    let size = c.get_type().and_then(|t| t.get_sizeof().ok());
                    let member = c.get_children().into_iter().find(|m| {
                        m.get_kind() == K::FieldDecl
                            && m.get_type().and_then(|t| t.get_sizeof().ok()) == size
                    });
                    match member {
                        Some(m) if public(c) => self.record_field(m, fields),
                        _ => fields.partial = true,
                    }
                }
                K::FieldDecl => self.record_field(c, fields),
                // A copy of the members would lose the overrides.
                K::Method | K::Destructor if c.is_virtual_method() => fields.partial = true,
                _ => {}
            }
        }
    }

    fn record_field(&mut self, field: Entity<'tu>, fields: &mut Fields) {
        let t = field.get_type().unwrap();
        let name = field.get_name().unwrap_or_default();
        let value = if public(field)
            && !field.is_bit_field()
            && !t.is_const_qualified()
            && !fields.list.iter().any(|f| f.name == name)
        {
            self.value(t)
        } else {
            None
        };
        let Some(value) = value else {
            fields.partial = true;
            return;
        };
        fields.partial |= !value.complete;
        fields.list.push(Field {
            name,
            value,
            doc: field.get_comment_brief(),
        });
    }

    fn emit_record(&mut self, class: Entity<'tu>, cpp: &str, name: &str, fields: &Fields) -> Value {
        let data = format!("{name}Data");
        let (mut size, mut align) = (0_usize, 1);
        let (mut members, mut copies, mut rust) = (String::new(), String::new(), String::new());
        for Field { name, value, doc } in &fields.list {
            write!(members, "{} {name}; ", value.abi.cpp).unwrap();
            write!(copies, "convert(from.{name}, to.{name}); ").unwrap();
            if let Some(doc) = doc {
                writeln!(rust, "    #[doc = {doc:?}]").unwrap();
            }
            writeln!(rust, "    pub {name}: {},", value.abi.rs).unwrap();
            size = size.next_multiple_of(value.align) + value.size;
            align = align.max(value.align);
        }
        size = size.next_multiple_of(align);
        writeln!(
            self.cpp,
            "struct {data} {{ {members}}};\n\
             static_assert(sizeof({data}) == {size} && alignof({data}) == {align});\n\
             [[maybe_unused]] static void convert(const {cpp} &from, {data} &to) {{ {copies}}}\n\
             [[maybe_unused]] static void convert(const {data} &from, {cpp} &to) {{ {copies}}}"
        )
        .unwrap();
        let left_out = if fields.partial {
            " Leaves out members without a plain form."
        } else {
            ""
        };
        writeln!(
            self.rust,
            "/// The plain members of `{cpp}`.{left_out}\n\
             #[repr(C)]\n#[derive(Clone, Copy, Debug, PartialEq)]\npub struct {data} {{\n{rust}}}\n\
             const _: () = assert!(size_of::<{data}>() == {size} && align_of::<{data}>() == {align});"
        )
        .unwrap();

        let native = Abi::class(cpp);
        let plain = Abi::new(&data, &data);
        self.docs.insert(
            format!("{name}_read"),
            format!("Copies the members of `{data}` out of the object."),
        );
        self.emit(
            &format!("{name}_read"),
            &[native.ptr(true), plain.ptr(false)],
            &Abi::void(),
            "convert(*a0, *a1)",
        );
        self.docs.insert(
            format!("{name}_write"),
            format!("Sets the members of `{data}` and leaves the others alone."),
        );
        self.emit(
            &format!("{name}_write"),
            &[native.ptr(false), plain.ptr(true)],
            &Abi::void(),
            "convert(*a1, *a0)",
        );
        writeln!(
            self.rust,
            "impl {data} {{\n\
             /// Reads the members of a native object.\n///\n/// # Safety\n/// Pass a live object.\n\
             pub unsafe fn read(native: *const {name}) -> Self {{ let mut data = ::core::mem::MaybeUninit::uninit(); unsafe {{ {name}_read(native, data.as_mut_ptr()); data.assume_init() }} }}\n}}"
        )
        .unwrap();
        let default = default_constructible(class);
        if default {
            self.delete(&native);
            self.docs.insert(
                format!("{name}_from_data"),
                "Creates an object with these members and Jolt's defaults for the others.".into(),
            );
            self.emit(
                &format!("{name}_from_data"),
                &[plain.ptr(true)],
                &native.owned(),
                &format!("auto *value = new {cpp}(); convert(*a0, *value); return own(value)"),
            );
            self.emit(
                &format!("{name}_defaults"),
                &[plain.ptr(false)],
                &Abi::void(),
                &format!("const {cpp} value{{}}; convert(value, *a0)"),
            );
            writeln!(
                self.rust,
                "impl {data} {{\n\
                 /// Creates an object with these members and Jolt's defaults for the others.\n///\n/// # Safety\n/// Register Jolt's allocator first.\n\
                 pub unsafe fn create(&self) -> Owned<{name}> {{ unsafe {{ {name}_from_data(self) }} }}\n\
                 /// Jolt's defaults.\n///\n/// # Safety\n/// Register Jolt's allocator first.\n\
                 pub unsafe fn defaults() -> Self {{ let mut data = ::core::mem::MaybeUninit::uninit(); unsafe {{ {name}_defaults(data.as_mut_ptr()); data.assume_init() }} }}\n}}"
            )
            .unwrap();
        }
        Value {
            abi: plain,
            complete: !fields.partial,
            default,
            size,
            align,
        }
    }

    pub(crate) fn records(&mut self) {
        for t in self.types.clone().into_values() {
            self.value(t);
        }
    }

    /// The plain form that replaces a parameter, and the expression that passes it on.
    pub(crate) fn plain_param(
        &mut self,
        t: clang::Type<'tu>,
        name: &str,
        usage: Use,
    ) -> Option<(Abi, String)> {
        let (inner, constant) = passed(t)?;
        let cpp = cpp_name(inner);
        if primitive(&cpp).is_none() && (usage.borrowed || !constant) {
            return None;
        }
        if let Some((object, constant)) = pointee(inner) {
            let abi = self.ty(object).ok()?.ptr(constant);
            return Some((abi, format!("{cpp}({name})")));
        }
        let wrapper = match (constant, usage.written) {
            (true, _) => "load",
            (false, true) => "out",
            (false, false) => "in_out",
        };
        let value = self.value(inner).filter(|v| v.complete && v.default)?;
        Some(if constant && value.is_scalar() {
            (value.abi, format!("{wrapper}<{cpp}>({name})"))
        } else {
            (
                value.abi.ptr(constant),
                format!("{wrapper}<{cpp}>(*{name})"),
            )
        })
    }

    /// The expression that lends a native parameter to a callback, in the form that
    /// [`Self::plain_param`] takes. None unless it is a math type or ID.
    pub(crate) fn lent_param(t: clang::Type<'tu>, name: &str) -> Option<String> {
        let (inner, constant) = passed(t)?;
        let cpp = cpp_name(inner);
        let value = primitive(&cpp)?;
        let plain = &value.abi.cpp;
        Some(if !constant {
            format!("LentBack<{cpp}, {plain}>({name})")
        } else if value.is_scalar() {
            format!("store<{plain}>({name})")
        } else {
            format!("Lent<{plain}>({name})")
        })
    }

    /// The plain form of a value that a function returns, or of a math type or ID that it lends.
    pub(crate) fn plain_result(&mut self, t: clang::Type<'tu>) -> Option<Value> {
        let mut t = t.get_canonical_type();
        if t.get_kind() == T::LValueReference {
            t = t.get_pointee_type().unwrap().get_canonical_type();
            if !t.is_const_qualified() || primitive(&cpp_name(t)).is_none() {
                return None;
            }
        }
        if t.get_kind() != T::Record {
            return None;
        }
        self.value(t).filter(|v| v.complete)
    }
}
