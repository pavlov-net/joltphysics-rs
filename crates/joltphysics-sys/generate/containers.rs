use super::*;
use clang::TypeKind as T;

impl<'tu> Generator<'tu> {
    pub(crate) fn containers(&mut self) {
        let mut seen = BTreeSet::new();
        while let Some((name, t)) = self
            .types
            .iter()
            .find(|(n, _)| !seen.contains(*n))
            .map(|(n, t)| (n.clone(), *t))
        {
            seen.insert(name.clone());
            let cpp = &cpp_name(t);
            let Some((kind, _)) = cpp.split_once('<') else {
                continue;
            };
            let obj = Abi::class(cpp);
            let p = obj.ptr(false);
            let c = obj.ptr(true);
            if matches!(kind, "JPH::UnorderedMap" | "JPH::UnorderedSet") {
                self.construct(&obj);
                self.delete(&obj);
                self.emit(
                    &format!("{name}_len"),
                    &[c],
                    &Abi::size(),
                    "return a0->size()",
                );
                self.emit(&format!("{name}_clear"), &[p], &Abi::void(), "a0->clear()");
                continue;
            }
            if kind == "JPH::Vector" {
                self.emit(
                    &format!("{name}_index_const"),
                    &[c, Abi::new("uint32_t", "u32")],
                    &Abi::new("float", "f32"),
                    "return (*a0)[a1]",
                );
                continue;
            }
            if cpp.starts_with("std::") && cpp.ends_with("::pair<int, int>") {
                for member in ["first", "second"] {
                    self.emit(
                        &format!("{name}_{member}"),
                        std::slice::from_ref(&c),
                        &Abi::new("int", "i32"),
                        &format!("return a0->{member}"),
                    );
                }
                continue;
            }
            if !matches!(
                kind,
                "JPH::Array"
                    | "JPH::StaticArray"
                    | "JPH::Result"
                    | "JPH::Ref"
                    | "JPH::RefConst"
                    | "JPH::StridedPtr"
            ) {
                continue;
            }
            let item = t.get_template_argument_types().unwrap()[0]
                .unwrap()
                .get_canonical_type();
            let inner = self.ty(item).unwrap();
            self.delete(&obj);
            if !cpp.contains("JPH::STLTempAllocator<") {
                self.construct(&obj);
            }
            match kind {
                "JPH::Ref" | "JPH::RefConst" => {
                    let pointee = inner.ptr(kind == "JPH::RefConst");
                    self.emit(
                        &format!("{name}_GetPtr"),
                        &[c],
                        &pointee,
                        "return a0->GetPtr()",
                    );
                    self.emit(
                        &format!("{name}_set"),
                        &[p, pointee],
                        &Abi::void(),
                        "*a0 = a1",
                    );
                }
                "JPH::Result" => {
                    for check in ["IsValid", "IsEmpty", "HasError"] {
                        self.emit(
                            &format!("{name}_{check}"),
                            std::slice::from_ref(&c),
                            &Abi::bool(),
                            &format!("return a0->{check}()"),
                        );
                    }
                    self.emit(
                        &format!("{name}_GetError"),
                        std::slice::from_ref(&c),
                        &Abi::new("const char *", "*const ::std::ffi::c_char"),
                        "return a0->GetError().c_str()",
                    );
                    self.emit(
                        &format!("{name}_Get"),
                        &[c],
                        &inner.ptr(true),
                        "return &a0->Get()",
                    );
                }
                "JPH::StridedPtr" => {
                    self.emit(
                        &format!("{name}_index"),
                        &[c, Abi::new("int", "i32")],
                        &inner.ptr(item.is_const_qualified()),
                        "return &(*a0)[a1]",
                    );
                }
                _ => {
                    let size = Abi::size();
                    self.emit(
                        &format!("{name}_len"),
                        std::slice::from_ref(&c),
                        &size,
                        "return a0->size()",
                    );
                    self.emit(
                        &format!("{name}_data_const"),
                        std::slice::from_ref(&c),
                        &inner.ptr(true),
                        "return a0->data()",
                    );
                    self.emit(
                        &format!("{name}_data"),
                        std::slice::from_ref(&p),
                        &inner.ptr(false),
                        "return a0->data()",
                    );
                    self.emit(
                        &format!("{name}_index"),
                        &[p.clone(), size.clone()],
                        &inner.ptr(false),
                        "return &(*a0)[a1]",
                    );
                    self.emit(
                        &format!("{name}_index_const"),
                        &[c, size.clone()],
                        &inner.ptr(true),
                        "return &(*a0)[a1]",
                    );
                    self.emit(
                        &format!("{name}_clear"),
                        std::slice::from_ref(&p),
                        &Abi::void(),
                        "a0->clear()",
                    );
                    if kind == "JPH::Array" {
                        if let Some(ctors) = self.constructors.get(&inner.rs).cloned() {
                            for (suffix, ctor) in ctors {
                                let mut args = vec![p.clone()];
                                let mut values = Vec::new();
                                for field in ctor.get_arguments().unwrap() {
                                    let arg = format!("a{}", args.len());
                                    let t = field.get_type().unwrap();
                                    let (abi, expr) = if t.get_canonical_type().get_display_name()
                                        == "const JPH::Float3 &"
                                    {
                                        (
                                            Abi::new("const float *", "*const [f32;3]"),
                                            format!("JPH::Float3({arg}[0],{arg}[1],{arg}[2])"),
                                        )
                                    } else {
                                        self.param(t, &arg).unwrap()
                                    };
                                    args.push(abi);
                                    values.push(expr);
                                }
                                self.emit(
                                    &format!("{name}_emplace{suffix}"),
                                    &args,
                                    &inner.ptr(false),
                                    &format!("return &a0->emplace_back({})", values.join(", ")),
                                );
                            }
                        } else if self.symbols.contains(&format!("{}_new", inner.rs)) {
                            self.emit(
                                &format!("{name}_emplace"),
                                std::slice::from_ref(&p),
                                &inner.ptr(false),
                                "return &a0->emplace_back()",
                            );
                        }
                        self.emit(
                            &format!("{name}_reserve"),
                            &[p.clone(), size.clone()],
                            &Abi::void(),
                            "a0->reserve(a1)",
                        );
                    }
                    if matches!(
                        inner.rs.as_str(),
                        "PhysicsUpdateContext_BodyPairQueue" | "PhysicsUpdateContext_Step"
                    ) {
                        continue;
                    }
                    let (param, pass) = self.param(item, "a1").unwrap();
                    self.emit(
                        &format!("{name}_push"),
                        &[p.clone(), param],
                        &Abi::void(),
                        &format!("a0->push_back({pass})"),
                    );
                    if item.get_kind() != T::Record {
                        self.emit(
                            &format!("{name}_resize"),
                            &[p, size],
                            &Abi::void(),
                            "a0->resize(a1)",
                        );
                    }
                }
            }
        }
    }
}
