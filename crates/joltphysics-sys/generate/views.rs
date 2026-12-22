use super::*;

impl Generator<'_> {
    // Only expose fields initialized by the corresponding simulation or readback.
    // The remaining bytes can include uninitialized SIMD lanes and padding.
    pub(crate) fn view(&mut self, record: &str, fields: &[(&str, &str, &str)]) {
        let t = self.types[record];
        let cpp = format!("JPH::{record}");
        let (size, align) = (t.get_sizeof().unwrap(), t.get_alignof().unwrap());
        let name = format!("{record}View");
        writeln!(self.cpp,"static_assert(std::is_standard_layout_v<{cpp}> && std::is_trivially_copyable_v<{cpp}>);").unwrap();
        writeln!(
            self.cpp,
            "static_assert(sizeof({cpp}) == {size} && alignof({cpp}) == {align});"
        )
        .unwrap();
        writeln!(self.rust, "#[repr(C, align({align}))] pub struct {name} {{").unwrap();
        let mut cursor = 0;
        let mut checks = String::new();
        for &(member, field, kind) in fields {
            let bit_offset = t.get_offsetof(member).unwrap();
            assert_eq!(bit_offset % 8, 0);
            let offset = bit_offset / 8;
            assert!(cursor <= offset);
            writeln!(self.cpp,"static_assert(offsetof({cpp}, {member}) == {offset} && std::is_same_v<decltype({cpp}::{member}), {kind}>);").unwrap();
            writeln!(
                checks,
                "const _: () = assert!(::core::mem::offset_of!({name},{field}) == {offset});"
            )
            .unwrap();
            let (rust, bytes) = match kind {
                "float" => ("f32", 4),
                "JPH::Vec3" => ("[f32;3]", 12),
                _ => unreachable!(),
            };
            writeln!(
                self.rust,
                "_before_{field}: [::core::mem::MaybeUninit<u8>; {}], pub {field}: {rust},",
                offset - cursor
            )
            .unwrap();
            cursor = offset + bytes;
        }
        writeln!(
            self.rust,
            "_tail: [::core::mem::MaybeUninit<u8>; {}] }}",
            size - cursor
        )
        .unwrap();
        writeln!(self.rust,"const _: () = assert!(size_of::<{name}>() == {size} && align_of::<{name}>() == {align});\n{checks}").unwrap();
    }

    fn simd_lanes(&mut self) {
        for (name, cpp, rs, n) in [
            ("__m128", "float", "f32", 4),
            ("__m128d", "double", "f64", 2),
            ("__m256d", "double", "f64", 4),
            ("__m128i", "uint32_t", "u32", 4),
        ] {
            if !self.types.contains_key(name) {
                continue;
            }
            let obj = Abi::class(name);
            let lane = Abi::new(cpp, rs);
            self.delete(&obj);
            writeln!(
                self.cpp,
                "static_assert(sizeof({name}) == {n} * sizeof({cpp}));"
            )
            .unwrap();
            self.docs.insert(
                format!("{name}_from_lanes"),
                format!("Reads {n} native-endian {rs} lanes."),
            );
            self.emit(
                &format!("{name}_from_lanes"),
                &[lane.ptr(true)],
                &obj.owned(),
                &format!(
                    "auto *value = new {name}; std::memcpy(value,a0,sizeof(*value)); return value"
                ),
            );
            self.docs.insert(
                format!("{name}_into"),
                format!("Writes {n} native-endian {rs} lanes into the second argument."),
            );
            self.emit(
                &format!("{name}_into"),
                &[obj.ptr(true), lane.ptr(false)],
                &Abi::void(),
                "std::memcpy(a1,a0,sizeof(*a0))",
            );
        }
    }

    pub(crate) fn views(&mut self) {
        self.simd_lanes();
        // The safe layer passes the address of a stored u32 as a BodyID.
        self.cpp.push_str("static_assert(same_bytes<JPH::BodyID, uint32_t> && alignof(JPH::BodyID) == alignof(uint32_t));\n");
        // The safe layer lends the matrices of a pose as arrays.
        self.cpp
            .push_str("static_assert(same_bytes<JPH::Mat44, Lanes<float, 16>>);\n");
        self.cpp.push_str("static_assert(offsetof(JPH::Vec3, mF32) == 0 && std::is_same_v<decltype(JPH::Vec3::mF32), float[4]>);\n");
        self.view(
            "SoftBodyVertex",
            &[
                ("mPosition", "position", "JPH::Vec3"),
                ("mVelocity", "velocity", "JPH::Vec3"),
                ("mInvMass", "inverse_mass", "float"),
            ],
        );
        for (name, is_const, qualifier) in [
            ("Body_soft_motion", false, ""),
            ("Body_soft_motion_const", true, "const "),
        ] {
            self.docs.insert(name.into(), "Borrows the soft body motion properties or returns null for a rigid body. The caller holds the corresponding body lock.".into());
            self.emit(
                name,
                &[Abi::class("JPH::Body").ptr(is_const)],
                &Abi::class("JPH::SoftBodyMotionProperties").ptr(is_const),
                &format!("return a0->IsSoftBody() ? static_cast<{qualifier}JPH::SoftBodyMotionProperties *>(a0->GetMotionProperties()) : nullptr"),
            );
        }
    }
}
