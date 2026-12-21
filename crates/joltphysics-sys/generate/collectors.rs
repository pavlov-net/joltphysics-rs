use super::{Abi, Generator, cpp_name, public};
use clang::{Entity, EntityKind as K, Type};
use std::{collections::BTreeMap, fmt::Write};

fn aliases(root: Entity) -> BTreeMap<String, String> {
    root.get_children()
        .into_iter()
        .filter(|n| n.get_kind() == K::Namespace && n.get_name().as_deref() == Some("JPH"))
        .flat_map(|n| n.get_children())
        .filter(|d| d.get_kind() == K::TypeAliasDecl)
        .filter_map(|d| {
            let cpp = d.get_type()?.get_canonical_type().get_display_name();
            cpp.starts_with("JPH::CollisionCollector<")
                .then(|| (cpp, d.get_name().unwrap()))
        })
        .collect()
}

// Jolt's Sort and closest-hit templates compare fractions, including inherited ones.
fn ordered(hit: Type) -> bool {
    let class = hit.get_declaration().unwrap().get_definition().unwrap();
    class
        .get_children()
        .into_iter()
        .filter(|m| public(*m))
        .any(|m| match m.get_kind() {
            K::Method => m.get_name().as_deref() == Some("GetEarlyOutFraction"),
            K::BaseSpecifier => ordered(m.get_type().unwrap().get_canonical_type()),
            _ => false,
        })
}

impl<'tu> Generator<'tu> {
    pub(crate) fn collectors(&mut self) {
        let mut names = None;
        for (canonical, t) in self.types.clone() {
            let cpp = &cpp_name(t);
            if !cpp.starts_with("JPH::CollisionCollector<") {
                continue;
            }
            let aliases = names.get_or_insert_with(|| {
                aliases(
                    t.get_declaration()
                        .unwrap()
                        .get_translation_unit()
                        .get_entity(),
                )
            });
            let name = &aliases[cpp];
            self.abi_aliases.insert(name.clone(), canonical.clone());
            writeln!(self.rust, "pub type {name} = {canonical};").unwrap();
            let base = Abi::class(&format!("JPH::{name}"));
            let result = t.get_template_argument_types().unwrap()[0]
                .unwrap()
                .get_canonical_type();
            let hit = self.ty(result).unwrap();
            self.callback_args.push(hit.ptr(true));
            self.collector_interface(&base, &hit);
            self.collector_callback(&base, &hit);
            let sortable = ordered(result);
            self.collector_impl("AllHit", &base, &hit, sortable);
            self.collector_impl("AnyHit", &base, &hit, sortable);
            if sortable {
                self.collector_impl("ClosestHit", &base, &hit, sortable);
                self.collector_impl("ClosestHitPerBody", &base, &hit, sortable);
            }
        }
    }

    fn collector_interface(&mut self, base: &Abi, hit: &Abi) {
        let name = &base.rs;
        let float = Abi::new("float", "f32");
        let context = Abi::class("JPH::TransformedShape").ptr(true);
        self.docs.insert(format!("{name}_GetContext"), "The returned pointer may be null. It is only valid during AddHit and can dangle after the callback returns.".into());
        for (method, result) in [
            ("GetEarlyOutFraction", float.clone()),
            ("GetPositiveEarlyOutFraction", float.clone()),
            ("ShouldEarlyOut", Abi::bool()),
            ("GetContext", context.clone()),
        ] {
            self.emit(
                &format!("{name}_{method}"),
                &[base.ptr(true)],
                &result,
                &format!("return a0->{method}()"),
            );
        }
        for method in ["Reset", "ForceEarlyOut", "OnBodyEnd"] {
            self.emit(
                &format!("{name}_{method}"),
                &[base.ptr(false)],
                &Abi::void(),
                &format!("a0->{method}()"),
            );
        }
        for (method, param, arg) in [
            ("UpdateEarlyOutFraction", float.clone(), "a1"),
            ("ResetEarlyOutFraction", float, "a1"),
            ("SetContext", context, "a1"),
            ("SetUserData", Abi::new("uint64_t", "u64"), "a1"),
            ("OnBody", Abi::class("JPH::Body").ptr(true), "*a1"),
            ("AddHit", hit.ptr(true), "*a1"),
        ] {
            self.emit(
                &format!("{name}_{method}"),
                &[base.ptr(false), param],
                &Abi::void(),
                &format!("a0->{method}({arg})"),
            );
        }
    }

    fn collector_callback(&mut self, base: &Abi, hit: &Abi) {
        let name = &base.rs;
        let callback = format!("jph_{name}_callback");
        let proxy = format!("jph_{name}_proxy");
        writeln!(
            self.cpp,
            r#"extern "C" {{ typedef void {callback}(void *, {base_cpp} *, const {hit_cpp} *); }}
struct {proxy}_hooks {{
    {callback} *hit;
    void (*reset)(void *, {base_cpp} *);
    void (*begin)(void *, {base_cpp} *, const JPH::Body *);
    void (*end)(void *, {base_cpp} *);
    void (*user)(void *, {base_cpp} *, uint64_t);
}};
struct {proxy} final : {base_cpp} {{
    void *data;
    {proxy}_hooks hooks;
    {proxy}(void *d, {proxy}_hooks f) : data(d), hooks(f) {{}}
    void Reset() override {{ {base_cpp}::Reset(); if (hooks.reset) hooks.reset(data,this); }}
    void OnBody(const JPH::Body &b) override {{ if (hooks.begin) hooks.begin(data,this,&b); }}
    void OnBodyEnd() override {{ if (hooks.end) hooks.end(data,this); }}
    void SetUserData(uint64_t value) override {{ if (hooks.user) hooks.user(data,this,value); }}
    void AddHit(const {hit_cpp} &hit) override {{ hooks.hit(data, this, &hit); }}
}};"#,
            base_cpp = base.cpp,
            hit_cpp = hit.cpp
        )
        .unwrap();
        let data = Abi::user_data();
        let signature = format!(
            "unsafe extern \"C\" fn({}, *mut {name}, *const {})",
            data.rs, hit.rs
        );
        self.delete(base);
        let hooks = format!("{name}Callbacks");
        writeln!(
            self.rust,
            r#"#[repr(C)]
pub struct {hooks} {{
    pub AddHit: {signature},
    pub Reset: Option<unsafe extern "C" fn(*mut ::core::ffi::c_void,*mut {name})>,
    pub OnBody: Option<unsafe extern "C" fn(*mut ::core::ffi::c_void,*mut {name},*const Body)>,
    pub OnBodyEnd: Option<unsafe extern "C" fn(*mut ::core::ffi::c_void,*mut {name})>,
    pub SetUserData: Option<unsafe extern "C" fn(*mut ::core::ffi::c_void,*mut {name},u64)>,
}}"#
        )
        .unwrap();
        self.docs.insert(format!("{name}_from_callbacks"),"Creates an owned collector from a copied callback table. Reset restores the native early-out fraction before the callback. Keep user data live and do not unwind or retain borrowed arguments.".into());
        self.emit(
            &format!("{name}_from_callbacks"),
            &[
                data.clone(),
                Abi::new(format!("{proxy}_hooks"), hooks).ptr(true),
            ],
            &base.owned(),
            &format!("return own(new {proxy}(a0, *a1))"),
        );
        let label = format!("{name}_from_callback");
        self.docs.insert(label.clone(), "Creates an owned collector. AddHit calls the function with user data, the collector and the borrowed hit.

# Safety
Keep the callback and its user data valid for all queries. The callback must not unwind, destroy the collector or retain the hit or context pointers. Respect Jolt's locking rules for the query.".into());
        self.emit(
            &label,
            &[data, Abi::new(format!("{callback} *"), signature)],
            &base.owned(),
            &format!(
                "return own(new {proxy}(a0, {proxy}_hooks{{a1,nullptr,nullptr,nullptr,nullptr}}))"
            ),
        );
    }

    fn collector_impl(&mut self, kind: &str, base: &Abi, hit: &Abi, sortable: bool) {
        let name = format!("{kind}{}", base.rs);
        let obj = Abi::new(
            format!("JPH::{kind}CollisionCollector<{}>", base.cpp),
            &name,
        );
        self.opaque(&name);
        if kind == "ClosestHitPerBody" {
            self.docs.insert(format!("{name}_new"), "Requires OnBody and OnBodyEnd calls around each body's hits. NarrowPhaseQuery makes these calls automatically.".into());
        }
        self.construct(&obj);
        self.delete(&obj);
        let upcast = format!("{name}_as_{}", base.rs);
        self.docs.insert(
            upcast.clone(),
            "Borrows the collector for a query. Keep its owner alive.".into(),
        );
        self.emit(&upcast, &[obj.ptr(false)], &base.ptr(false), "return a0");
        self.emit(
            &format!("{name}_HadHit"),
            &[obj.ptr(true)],
            &Abi::bool(),
            "return a0->HadHit()",
        );
        if matches!(kind, "AllHit" | "ClosestHitPerBody") {
            let size = Abi::size();
            self.emit(
                &format!("{name}_len"),
                &[obj.ptr(true)],
                &size,
                "return a0->mHits.size()",
            );
            let index = format!("{name}_index");
            self.docs.insert(index.clone(), "The index must be less than the hit count. The returned hit is borrowed until the collector changes or is dropped.".into());
            self.emit(
                &index,
                &[obj.ptr(true), size],
                &hit.ptr(true),
                "return &a0->mHits[a1]",
            );
            if sortable {
                self.emit(
                    &format!("{name}_Sort"),
                    &[obj.ptr(false)],
                    &Abi::void(),
                    "a0->Sort()",
                );
            }
        } else {
            let label = format!("{name}_mHit");
            self.docs.insert(label.clone(), "Read only when HadHit is true. The hit is borrowed until the collector changes or is dropped.".into());
            self.emit(&label, &[obj.ptr(true)], &hit.ptr(true), "return &a0->mHit");
        }
    }
}
