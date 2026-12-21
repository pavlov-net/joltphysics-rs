use super::{Abi, Generator, cpp_name};

impl Generator<'_> {
    fn standard_stream_type(&self, kind: &str) -> Abi {
        self.types
            .iter()
            .find_map(|(name, ty)| {
                let cpp = &cpp_name(*ty);
                let (template, arguments) = cpp.strip_prefix("std::")?.split_once('<')?;
                (template.rsplit("::").next() == Some(kind)
                    && arguments.starts_with("char")
                    && !arguments.contains("JPH::STLAllocator"))
                .then(|| Abi::new(cpp, name))
            })
            .unwrap_or_else(|| panic!("missing standard {kind} handle"))
    }

    pub(crate) fn streams(&mut self) {
        let input = Abi::new("std::istringstream", "InputStream");
        let output = Abi::new("std::ostringstream", "OutputStream");
        let reader = self.standard_stream_type("basic_istream");
        let writer = self.standard_stream_type("basic_ostream");
        let string = self.standard_stream_type("basic_string");
        self.cpp.push_str("\n#include <sstream>\n");

        for (stream, base, suffix) in [(&input, &reader, "istream"), (&output, &writer, "ostream")]
        {
            let name = &stream.rs;
            self.opaque(name);
            self.delete(stream);
            let cast = format!("{name}_as_{suffix}");
            self.docs.insert(cast.clone(), format!("Borrowed. Keep the {name} alive until every wrapper using this stream is dropped."));
            self.emit(&cast, &[stream.ptr(false)], &base.ptr(false), "return a0");
        }
        self.docs.insert(
            "InputStream_from_bytes".into(),
            "Copies the given byte range into the input stream.".into(),
        );
        self.emit(
            "InputStream_from_bytes",
            &[Abi::new("const unsigned char *", "*const u8"), Abi::size()],
            &input.owned(),
            "return own(new std::istringstream(std::string(reinterpret_cast<const char *>(a0), a1)))",
        );
        self.docs.insert(
            "OutputStream_new".into(),
            "Creates an empty output stream.".into(),
        );
        self.construct(&output);
        self.docs.insert(
            "OutputStream_str".into(),
            "Copies the current output into a binary-safe StdString.".into(),
        );
        self.emit(
            "OutputStream_str",
            &[output.ptr(true)],
            &string.owned(),
            "return own(new std::string(a0->str()))",
        );
        self.rust.push_str(r#"
impl Owned<InputStream> {
    /// The stream owns a copy of the input, including any embedded zeroes.
    pub fn from_bytes(bytes: &[u8]) -> Self {
        unsafe { InputStream_from_bytes(bytes.as_ptr(), bytes.len()) }
    }
}

impl Owned<OutputStream> {
    /// The snapshot stays valid after further writes or dropping the stream.
    pub fn snapshot(&self) -> Owned<StdString> {
        unsafe { OutputStream_str(self.as_ptr()) }
    }
}

impl Owned<StdString> {
    pub fn as_bytes(&self) -> &[u8] {
        unsafe { ::core::slice::from_raw_parts(StdString_data(self.as_ptr()).cast(), StdString_len(self.as_ptr())) }
    }
}
"#);

        if !self.types.contains_key("ObjectStreamIn") {
            return;
        }
        self.cpp.push_str(r#"
// ObjectStreamIn accepts subclasses. Deleting through a nonvirtual base requires
// an exact match on the root object, before Jolt allocates it.
template<class Reader>
class ExactRoot final : public Reader {
    const JPH::RTTI *expected;
    bool object_name = false;
    bool rejected = false;
public:
    ExactRoot(std::istream &input, const JPH::RTTI *type) : Reader(input), expected(type) {}

    bool ReadDataType(JPH::EOSDataType &type) override {
        if (rejected || !Reader::ReadDataType(type)) return false;
        object_name = expected && type == JPH::EOSDataType::Object;
        return true;
    }

    bool ReadName(JPH::String &name) override {
        if (!Reader::ReadName(name)) return false;
        if (object_name) {
            if (name != expected->GetName()) {
                rejected = true;
                return false;
            }
            expected = nullptr;
            object_name = false;
        }
        return true;
    }
};

struct ObjectReader : JPH::ObjectStreamIn {
    template<class T> static T *read(std::istream &input) {
        if constexpr (std::has_virtual_destructor_v<T>) {
            T *value = nullptr;
            return sReadObject(input, value) ? own(value) : nullptr;
        } else {
            EStreamType format;
            int version, revision;
            if (!GetInfo(input, format, version, revision) || version != sVersion || revision != sRevision)
                return nullptr;
            const auto *type = JPH_RTTI(T);
            void *value = format == EStreamType::Text
                ? ExactRoot<JPH::ObjectStreamTextIn>(input, type).Read(type)
                : ExactRoot<JPH::ObjectStreamBinaryIn>(input, type).Read(type);
            return value ? own(static_cast<T *>(value)) : nullptr;
        }
    }
};
"#);
        let format = Abi::class("JPH::ObjectStream::EStreamType");
        for (name, ty) in self.types.clone() {
            // Jolt's RTTI macros declare sCreateRTTI and the friends used by both templates.
            if !self.symbols.contains(&format!("{name}_sCreateRTTI"))
                || !self.deletable.contains(&name)
            {
                continue;
            }
            let cpp = &cpp_name(ty);
            let obj = Abi::new(cpp, &name);
            let read = format!("ObjectStreamIn_sReadObject_{name}");
            self.docs.insert(read.clone(), "Reads a registered object from trusted Jolt text or binary data. Nonvirtual roots require an exact type match. Returns None on failure.".into());
            self.emit(
                &read,
                &[reader.ptr(false)],
                &obj.owned_or_null(),
                &format!("return ObjectReader::read<{cpp}>(*a0)"),
            );
            self.emit(
                &format!("ObjectStreamOut_sWriteObject_{name}"),
                &[writer.ptr(false), format.clone(), obj.ptr(true)],
                &Abi::bool(),
                "return JPH::ObjectStreamOut::sWriteObject(*a0, a1, *a2)",
            );
        }
    }
}
