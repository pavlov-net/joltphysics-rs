use super::{Abi, Generator, callbacks::CallbackArgs, cpp_name, scalar};
use clang::Type;
use std::fmt::Write;

impl<'tu> Generator<'tu> {
    // GridSampler's template invokes the same callable for each trilinear weight.
    pub(crate) fn grid_sample(
        &mut self,
        owner: &Abi,
        method: clang::Entity<'tu>,
    ) -> Result<String, String> {
        let mut args = vec![owner.ptr(true)];
        let mut params = Vec::new();
        let mut label = format!("{}_Sample", owner.rs);
        let inputs: Vec<_> = method
            .get_children()
            .into_iter()
            .filter(|c| c.get_kind() == clang::EntityKind::ParmDecl)
            .collect();
        let (_, values) = inputs.split_last().ok_or("expected a sampling callback")?;
        for p in values {
            let (abi, pass) = self.param(p.get_type().unwrap(), &format!("a{}", args.len()))?;
            label.push_str(&format!("_{}", abi.rs.trim_start_matches("*const ")));
            args.push(abi);
            params.push(pass);
        }
        let n = args.len();
        let fun = format!("jph_{label}_callback");
        writeln!(
            self.cpp,
            "extern \"C\" {{ typedef void {fun}(void *,uint32_t,float); }}"
        )
        .unwrap();
        args.push(Abi::user_data());
        args.push(Abi::new(
            format!("{fun} *"),
            "unsafe extern \"C\" fn(*mut ::core::ffi::c_void,u32,f32)",
        ));
        self.docs.insert(label.clone(),"Calls the supplied function synchronously with each grid index and weight. The callback must not unwind.".into());
        params.push(format!(
            "[=](uint32_t i,float w){{ a{}(a{n}, i, w); }}",
            n + 1
        ));
        self.emit(
            &label,
            &args,
            &Abi::void(),
            &format!("a0->Sample({})", params.join(", ")),
        );
        Ok(label)
    }

    pub(crate) fn callables(&mut self) {
        for (name, ty) in self.types.clone() {
            let cpp = &cpp_name(ty);
            let Some((template, _)) = cpp.strip_prefix("std::").and_then(|t| t.split_once('<'))
            else {
                continue;
            };
            let obj = Abi::new(cpp, &name);
            // libc++ and libstdc++ expose different inline namespaces.
            match template.rsplit("::").next().unwrap() {
                "function" => {
                    let signature = ty.get_template_argument_types().unwrap()[0]
                        .unwrap()
                        .get_canonical_type();
                    if let Err(reason) = self.callable(&obj, signature) {
                        writeln!(self.skipped, "{cpp}\tcallback\t{reason}").unwrap();
                        continue;
                    }
                    for alias in self.callback_aliases.remove(cpp).into_iter().flatten() {
                        self.reexport(
                            &name,
                            &alias,
                            &[
                                "Callback",
                                "new",
                                "delete",
                                "from_callback",
                                "set_callback",
                                "clear",
                                "is_set",
                                "call",
                            ],
                        );
                    }
                }
                kind @ ("basic_string" | "basic_string_view") => {
                    let char_type = ty.get_template_argument_types().unwrap()[0]
                        .unwrap()
                        .get_canonical_type();
                    assert_eq!(
                        char_type.get_display_name(),
                        "char",
                        "unsupported string {cpp}"
                    );
                    let view = kind == "basic_string_view";
                    self.string(&obj, view);
                    let alias = if view {
                        "StringView"
                    } else if cpp.contains("JPH::STLAllocator<char>") {
                        "JoltString"
                    } else {
                        "StdString"
                    };
                    self.reexport(
                        &name,
                        alias,
                        &["new", "delete", "from_bytes", "assign", "data", "len"],
                    );
                }
                _ => {}
            }
        }
    }

    fn reexport(&mut self, name: &str, alias: &str, members: &[&str]) {
        writeln!(self.rust, "pub use self::{name} as {alias};").unwrap();
        for member in members {
            writeln!(
                self.rust,
                "pub use self::{name}_{member} as {alias}_{member};"
            )
            .unwrap();
        }
    }

    fn string(&mut self, obj: &Abi, view: bool) {
        let name = &obj.rs;
        let size = Abi::size();
        let bytes = Abi::new("const char *", "*const ::core::ffi::c_char");
        self.construct(obj);
        self.delete(obj);
        self.emit(
            &format!("{name}_len"),
            &[obj.ptr(true)],
            &size,
            "return a0->size()",
        );
        self.emit(
            &format!("{name}_data"),
            &[obj.ptr(true)],
            &bytes,
            "return a0->data()",
        );
        let lifetime = if view {
            "The view borrows the bytes. Keep them live through all uses of the view and its copies."
        } else {
            "The string copies the bytes."
        };
        let doc = format!(
            "{lifetime} Pass a non-null pointer and byte count. No terminator is required."
        );
        self.docs.insert(format!("{name}_from_bytes"), doc.clone());
        self.emit(
            &format!("{name}_from_bytes"),
            &[bytes.clone(), size.clone()],
            &obj.owned(),
            &format!("return new {}(a0, a1)", obj.cpp),
        );
        self.docs.insert(format!("{name}_assign"), doc);
        let assignment = if view {
            format!("*a0 = {}(a1, a2)", obj.cpp)
        } else {
            "a0->assign(a1, a2)".into()
        };
        self.emit(
            &format!("{name}_assign"),
            &[obj.ptr(false), bytes, size],
            &Abi::void(),
            &assignment,
        );
    }

    fn callable(&mut self, obj: &Abi, signature: Type<'tu>) -> Result<(), String> {
        let name = &obj.rs;
        let ret = signature.get_result_type().unwrap().get_canonical_type();
        let vector_result = ret.get_display_name() == "JPH::Vec3";
        let result = if vector_result {
            Abi::void()
        } else {
            scalar(ret)?
        };
        let CallbackArgs {
            data,
            cpp: mut cpp_args,
            rust: mut rust_args,
            native: lambda_params,
            forward: callback_args,
            parameters: mut call_params,
            values: call_args,
        } = self.callback_parameters(signature, "a1", Some(obj), &[])?;

        self.construct(obj);
        self.delete(obj);
        self.emit(
            &format!("{name}_clear"),
            &[obj.ptr(false)],
            &Abi::void(),
            "*a0 = nullptr",
        );
        self.emit(
            &format!("{name}_is_set"),
            &[obj.ptr(true)],
            &Abi::bool(),
            "return bool(*a0)",
        );
        self.docs.insert(
            format!("{name}_call"),
            "The callable must have a target. Pass valid arguments as required by that target."
                .into(),
        );
        let call = format!("(*a0)({call_args})");
        let (invoke, callback_body) = if vector_result {
            let n = call_params.len();
            call_params.push(Abi::new("float *", "*mut f32"));
            cpp_args.push_str(", float *");
            rust_args.push_str(", output: *mut f32");
            self.docs.insert(format!("{name}_call"),"Writes the returned vector to three floats in the last argument. The callable must have a target.".into());
            (
                format!(
                    "const auto v={call}; a{n}[0]=v.GetX(); a{n}[1]=v.GetY(); a{n}[2]=v.GetZ()"
                ),
                format!(
                    "float output[3]; a2({callback_args}, output); return JPH::Vec3(output[0],output[1],output[2])"
                ),
            )
        } else {
            (
                format!("return {call}"),
                format!("return a2({callback_args})"),
            )
        };
        self.emit(&format!("{name}_call"), &call_params, &result, &invoke);

        let callback = Abi::new(format!("jph_{name}_callback *"), format!("{name}_Callback"));
        writeln!(
            self.cpp,
            "extern \"C\" {{ typedef {} jph_{name}_callback({cpp_args}); }}",
            result.cpp
        )
        .unwrap();
        writeln!(
            self.rust,
            "pub type {} = unsafe extern \"C\" fn({rust_args}) -> {};",
            callback.rs, result.rs
        )
        .unwrap();
        let safety = "# Safety\nThe callback receives the user data pointer first. Jolt may copy the callable. Keep both the data and callback valid until the last copy is gone and all calls have finished. Respect Jolt's threading rules and never unwind or retain borrowed arguments.";
        let safety = if vector_result {
            format!(
                "{safety} Write all three result components to the final pointer before returning."
            )
        } else {
            safety.to_string()
        };
        self.docs.insert(
            format!("{name}_set_callback"),
            format!("Replaces the target in place.\n\n{safety}"),
        );
        self.emit(
            &format!("{name}_set_callback"),
            &[obj.ptr(false), data.clone(), callback.clone()],
            &Abi::void(),
            &format!("*a0 = [a1, a2]({lambda_params}) {{ {callback_body}; }}"),
        );
        self.docs.insert(
            format!("{name}_from_callback"),
            format!("Creates an owned callable.\n\n{safety}"),
        );
        self.emit(
            &format!("{name}_from_callback"),
            &[data, callback],
            &obj.owned(),
            &format!("auto *f = jph_{name}_new(); jph_{name}_set_callback(f, a0, a1); return f"),
        );
        Ok(())
    }
}
