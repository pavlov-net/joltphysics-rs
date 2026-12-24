use super::{Abi, Generator, cpp_name, scalar};
use crate::generate::values::{Use, primitive};
use clang::{Type, TypeKind as T};
use std::fmt::Write;

// Jolt stores a plain function pointer. Each live target needs a distinct
// native entry point because there is no context argument in that pointer.
const SLOTS: usize = 16;

/// The parts of a function that calls into Rust.
pub(super) struct CallbackArgs {
    pub data: Abi,
    pub cpp: String,
    pub rust: String,
    pub native: String,
    pub forward: String,
    pub parameters: Vec<Abi>,
    pub values: String,
}

impl<'tu> Generator<'tu> {
    pub(crate) fn needs_callback_adapter(t: Type<'tu>) -> bool {
        if t.get_kind() != T::Pointer {
            return false;
        }
        let f = t.get_pointee_type().unwrap();
        f.get_kind() == T::FunctionPrototype
            && f.get_argument_types().unwrap().iter().any(|arg| {
                matches!(
                    arg.get_kind(),
                    T::Record | T::LValueReference | T::RValueReference
                )
            })
    }

    pub(super) fn callback_parameters(
        &mut self,
        signature: Type<'tu>,
        context: &str,
        receiver: Option<&Abi>,
        names: &[String],
    ) -> Result<CallbackArgs, String> {
        let data = Abi::user_data();
        let mut cpp = data.cpp.clone();
        let mut rust = format!("data: {}", data.rs);
        let mut native = Vec::new();
        let mut forward = context.to_owned();
        let mut parameters = Vec::new();
        let mut values = Vec::new();
        if let Some(obj) = receiver {
            parameters.push(obj.ptr(true));
        }
        for (i, arg) in signature
            .get_argument_types()
            .unwrap()
            .into_iter()
            .enumerate()
        {
            let ty = arg.get_canonical_type();
            let name = names.get(i).cloned().unwrap_or_else(|| format!("p{i}"));
            let input = format!("a{}", i + 1);
            let ((abi, pass), lent) = match Self::lent_param(ty, &name) {
                Some(lent) => (self.plain_param(ty, &input, Use::default()).unwrap(), lent),
                None => {
                    let address = match ty.get_kind() {
                        T::Record | T::LValueReference | T::RValueReference => "&",
                        _ => "",
                    };
                    (self.param(ty, &input)?, format!("{address}{name}"))
                }
            };
            write!(cpp, ", {}", abi.cpp).unwrap();
            write!(rust, ", {name}: {}", abi.rs).unwrap();
            // Jolt's Arg aliases pass by value or by reference, depending on the CPU.
            native.push(match arg.get_display_name().trim_start_matches("JPH::") {
                alias if alias.ends_with("Arg") => format!("JPH::{alias} {name}"),
                _ => format!("{} {name}", ty.get_display_name()),
            });
            write!(forward, ", {lent}").unwrap();
            self.callback_args.push(abi.clone());
            parameters.push(abi);
            values.push(pass);
        }
        Ok(CallbackArgs {
            data,
            cpp,
            rust,
            native: native.join(", "),
            forward,
            parameters,
            values: values.join(", "),
        })
    }

    /// Returns the result of a callback to Jolt. Gives the C++ and Rust types that the callback
    /// returns, and the statements that call it.
    pub(super) fn callback_result(
        &mut self,
        native: Type<'tu>,
        callback: &str,
        args: &mut CallbackArgs,
    ) -> Result<(Abi, String), String> {
        let native = native.get_canonical_type();
        let cpp = cpp_name(native);
        let forward = &args.forward;
        let plain = primitive(&cpp);
        let out = match (native.get_kind(), &plain) {
            (T::Record, Some(value)) if value.is_scalar() => {
                let call = format!("return load<{cpp}>({callback}({forward}))");
                return Ok((value.abi.clone(), call));
            }
            (T::Record, Some(value)) => value.abi.clone(),
            // The callback assigns to an object that starts out empty.
            (T::Record, None) => self.ty(native)?,
            (T::Enum, _) => {
                let underlying = format!("std::underlying_type_t<{cpp}>");
                let call = format!("return static_cast<{cpp}>({callback}({forward}))");
                return Ok((Abi::new(underlying, self.ty(native)?.rs), call));
            }
            _ => return Ok((self.ty(native)?, format!("return {callback}({forward})"))),
        };
        let result = if plain.is_some() {
            format!("load<{cpp}>(result)")
        } else {
            "result".into()
        };
        let call = format!(
            "{} result; {callback}({forward}, &result); return {result}",
            out.cpp
        );
        let out = out.ptr(false);
        write!(args.cpp, ", {}", out.cpp).unwrap();
        write!(args.rust, ", result: {}", out.rs).unwrap();
        Ok((Abi::void(), call))
    }

    pub(crate) fn callback_adapter(&mut self, pointer: Type<'tu>) -> Result<Abi, String> {
        let native = pointer.get_display_name();
        let name = self
            .callback_aliases
            .get(&native)
            .and_then(|names| names.first())
            .cloned()
            .ok_or_else(|| format!("anonymous callback {native}"))?;
        let cpp = format!("jph_{name}");
        let handle = Abi::new(&cpp, &name);
        if self.callbacks.contains(&cpp) {
            return Ok(handle);
        }
        let signature = pointer.get_pointee_type().unwrap();
        if signature.is_variadic() {
            return Err("variadic callback".into());
        }
        let result = scalar(signature.get_result_type().unwrap())?;
        let CallbackArgs {
            data,
            cpp: cpp_params,
            rust: rust_params,
            native: params,
            forward: callback_args,
            parameters: invoke_params,
            values: invoke_args,
        } = self.callback_parameters(signature, "target->data", Some(&handle), &[])?;
        self.callbacks.insert(cpp.clone());
        let callback = Abi::new(format!("{cpp}_callback *"), format!("{name}_Callback"));
        self.opaque(&name);
        writeln!(
            self.rust,
            r#"
pub type {name}_Callback = unsafe extern "C" fn({rust_params}) -> {};
pub const {name}_CAPACITY: usize = {SLOTS};"#,
            result.rs
        )
        .unwrap();
        writeln!(self.cpp, r#"
#include <atomic>
extern "C" {{ typedef {ret} {cpp}_callback({cpp_params}); }}
struct {cpp} {{
    using Native = {native};
    struct Slot {{ std::atomic<{cpp} *> owner{{nullptr}}; }};
    static Slot *slots() {{ static Slot pool[{SLOTS}]; return pool; }}
    Native native;
    void *data = nullptr;
    {cpp}_callback *callback = nullptr;
    Slot *slot = nullptr;

    explicit {cpp}(Native f) : native(f) {{}}
    ~{cpp}() {{ if (slot) slot->owner.store(nullptr); }}

    template<size_t I> static {ret} thunk({params}) {{
        auto *target = slots()[I].owner.load();
        return target->callback({callback_args});
    }}
    template<size_t... I> static {cpp} *bind(void *data, {cpp}_callback *f, std::index_sequence<I...>) {{
        static constexpr Native entries[] = {{ &thunk<I>... }};
        auto *target = new {cpp}(nullptr);
        target->data = data;
        target->callback = f;
        for (size_t i = 0; i < sizeof...(I); ++i) {{
            auto &slot = slots()[i];
            {cpp} *empty = nullptr;
            if (slot.owner.compare_exchange_strong(empty, target)) {{
                target->slot = &slot;
                target->native = entries[i];
                return target;
            }}
        }}
        delete target;
        return nullptr;
    }}
}};"#, ret=result.cpp).unwrap();
        self.delete(&handle);
        self.docs.insert(format!("{name}_from_callback"), format!(
            "Returns None when all {SLOTS} slots for this signature are in use. Dropping the handle releases its slot.\n\n# Safety\nThe first argument passed to the callback is the data pointer. Keep the handle and data alive until every registration and copy is gone and all calls have completed. Do not unwind or retain borrowed arguments. Calls can occur concurrently."
        ));
        self.emit(
            &format!("{name}_from_callback"),
            &[data, callback],
            &handle.owned_or_null(),
            &format!("return {cpp}::bind(a0, a1, std::make_index_sequence<{SLOTS}>{{}})"),
        );
        self.docs.insert(format!("{name}_call"), "The native target and its registration must be live. Pass valid arguments for the target.".into());
        self.emit(
            &format!("{name}_call"),
            &invoke_params,
            &result,
            &format!("return a0->native({invoke_args})"),
        );
        Ok(handle)
    }
}
