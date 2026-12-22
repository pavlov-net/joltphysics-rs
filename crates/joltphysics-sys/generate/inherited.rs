use super::*;

impl Generator<'_> {
    // libclang does not visit constructors inherited through a using declaration.
    pub(crate) fn inherited(&mut self, obj: &Abi) {
        let name = &obj.rs;
        let cpp = &obj.cpp;
        let input = |s: &str| Abi::class(&format!("JPH::{s}")).ptr(true);
        let wide = self.double && matches!(name.as_str(), "RRayCast" | "RShapeCast");
        let (pos, mat) = if wide {
            ("DVec3", "DMat44")
        } else {
            ("Vec3", "Mat44")
        };
        let plain = |s: &str| values::math(&format!("JPH::{s}")).unwrap().abi;
        let v = plain("Vec3").ptr(true);
        let pos_in = plain(pos).ptr(true);
        let mat_in = plain(mat).ptr(true);
        let cast = format!("a0,load<JPH::Vec3>(*a1),load<JPH::{mat}>(*a2),load<JPH::Vec3>(*a3)");
        let mut make = |suffix: &str, args: &[Abi], values: &str| {
            self.emit(
                &format!("{name}_new{suffix}"),
                args,
                &obj.owned(),
                &format!("return own(new {cpp}({values}))"),
            );
        };
        match name.as_str() {
            "BodyLockInterfaceNoLock" | "BodyLockInterfaceLocking" => {
                make("", &[Abi::class("JPH::BodyManager").ptr(false)], "*a0");
            }
            "ContactConstraintManager_ContactAllocator" => make(
                "",
                &[Abi::class("JPH::LFHMAllocator").ptr(false), Abi::id()],
                "*a0,a1",
            ),
            "IndexedTriangle" => {
                make("_indices", &vec![Abi::id(); 3], "a0,a1,a2");
                make("_default", &[], "");
            }
            "RayCast" | "RRayCast" => {
                make(
                    "_ray",
                    &[pos_in.clone(), v],
                    &format!("load<JPH::{pos}>(*a0),load<JPH::Vec3>(*a1)"),
                );
                for (field, native) in [("mOrigin", pos), ("mDirection", "Vec3")] {
                    let value = plain(native);
                    self.emit(
                        &format!("{name}_{field}_into"),
                        &[obj.ptr(true), value.ptr(false)],
                        &Abi::void(),
                        &format!("convert(a0->{field}, *a1)"),
                    );
                    self.emit(
                        &format!("{name}_set_{field}"),
                        &[obj.ptr(false), value.ptr(true)],
                        &Abi::void(),
                        &format!("convert(*a1, a0->{field})"),
                    );
                }
            }
            "ShapeCast" | "RShapeCast" => {
                let mut args = vec![input("Shape"), v.clone(), mat_in.clone(), v];
                make("_cast", &args, &cast);
                args.push(input("AABox"));
                make("_with_bounds", &args, &format!("{cast},*a4"));
                self.emit(
                    &format!("{name}_sFromWorldTransform"),
                    &args[..4],
                    &obj.owned(),
                    &format!("return own(new {cpp}({cpp}::sFromWorldTransform({cast})))"),
                );
            }
            _ => return,
        }
        if name.ends_with("Cast") {
            let post = if name.ends_with("ShapeCast") {
                "Post"
            } else {
                ""
            };
            for (method, arg, native) in [("Transformed", mat_in, mat), ("Translated", pos_in, pos)]
            {
                self.emit(
                    &format!("{name}_{post}{method}"),
                    &[obj.ptr(true), arg],
                    &obj.owned(),
                    // ShapeCastT::PostTransformed stores its product in Mat44, even for DMat44.
                    &if wide && name=="RShapeCast" && method=="Transformed" {
                        "const auto m = load<JPH::DMat44>(*a1); return own(new JPH::RShapeCast(a0->mShape, a0->mScale, m * a0->mCenterOfMassStart, m.Multiply3x3(a0->mDirection)))".to_string()
                    } else {format!("return own(new {cpp}(a0->{post}{method}(load<JPH::{native}>(*a1))))")},
                );
            }
            self.emit(
                &format!("{name}_GetPointOnRay_into"),
                &[
                    obj.ptr(true),
                    Abi::new("float", "f32"),
                    plain(pos).ptr(false),
                ],
                &Abi::void(),
                "convert(a0->GetPointOnRay(a1), *a2)",
            );
        }
    }
}
