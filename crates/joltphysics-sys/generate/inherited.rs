use super::*;

impl Generator<'_> {
    // libclang does not visit constructors inherited through a using declaration.
    pub(crate) fn inherited(&mut self, obj: &Abi) {
        let name = &obj.rs;
        let cpp = &obj.cpp;
        let input = |s: &str| Abi::class(&format!("JPH::{s}")).ptr(true);
        let v = input("Vec3");
        let wide = self.double && matches!(name.as_str(), "RRayCast" | "RShapeCast");
        let pos = if wide { "DVec3" } else { "Vec3" };
        let mat = if wide { "DMat44" } else { "Mat44" };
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
                &[
                    Abi::class("JPH::LFHMAllocator").ptr(false),
                    Abi::new("uint32_t", "u32"),
                ],
                "*a0,a1",
            ),
            "IndexedTriangle" => {
                make(
                    "_indices",
                    &vec![Abi::new("uint32_t", "u32"); 3],
                    "a0,a1,a2",
                );
                make("_default", &[], "");
            }
            "RayCast" | "RRayCast" => {
                make("_ray", &[input(pos), v], "*a0,*a1");
                for field in ["mOrigin", "mDirection"] {
                    self.emit(
                        &format!("{name}_{field}"),
                        &[obj.ptr(false)],
                        &Abi::class(if wide && field == "mOrigin" {
                            "JPH::DVec3"
                        } else {
                            "JPH::Vec3"
                        })
                        .ptr(false),
                        &format!("return &a0->{field}"),
                    );
                }
            }
            "ShapeCast" | "RShapeCast" => {
                let mut args = vec![input("Shape"), v.clone(), input(mat), v];
                make("_cast", &args, "a0,*a1,*a2,*a3");
                args.push(input("AABox"));
                make("_with_bounds", &args, "a0,*a1,*a2,*a3,*a4");
                self.emit(
                    &format!("{name}_sFromWorldTransform"),
                    &args[..4],
                    &obj.owned(),
                    &format!("return own(new {cpp}({cpp}::sFromWorldTransform(a0,*a1,*a2,*a3)))"),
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
            for (method, arg) in [("Transformed", input(mat)), ("Translated", input(pos))] {
                self.emit(
                    &format!("{name}_{post}{method}"),
                    &[obj.ptr(true), arg],
                    &obj.owned(),
                    // ShapeCastT::PostTransformed stores its product in Mat44, even for DMat44.
                    &if wide && name=="RShapeCast" && method=="Transformed" {
                        "return own(new JPH::RShapeCast(a0->mShape, a0->mScale, *a1 * a0->mCenterOfMassStart, a1->Multiply3x3(a0->mDirection)))".to_string()
                    } else {format!("return own(new {cpp}(a0->{post}{method}(*a1)))")},
                );
            }
            self.emit(
                &format!("{name}_GetPointOnRay"),
                &[obj.ptr(true), Abi::new("float", "f32")],
                &Abi::class(&format!("JPH::{pos}")).owned(),
                &format!("return own(new JPH::{pos}(a0->GetPointOnRay(a1)))"),
            );
        }
    }
}
