#include "api.hpp"
#include <cstdarg>
#include <cstdio>
#include <cstring>
#include <type_traits>
#include <utility>

static void jolt_trace(const char *format, ...) {
    va_list arguments;
    va_start(arguments, format);
    std::vfprintf(stderr, format, arguments);
    va_end(arguments);
    std::fputc('\n', stderr);
}

#ifdef JPH_ENABLE_ASSERTS
static bool jolt_assert_failed(const char *expression, const char *message, const char *file, JPH::uint line) {
    std::fprintf(stderr, "%s:%u: Jolt assertion failed: %s%s%s\n", file, line, expression,
                 message ? ": " : "", message ? message : "");
    std::fflush(stderr);
    return true;
}
#endif

static void install_handlers() {
    JPH::Trace = jolt_trace;
#ifdef JPH_ENABLE_ASSERTS
    JPH::AssertFailed = jolt_assert_failed;
#endif
}

template<typename T, typename = void> struct Intrusive : std::false_type {};
template<typename T> struct Intrusive<T, std::void_t<decltype(std::declval<T &>().AddRef()), decltype(std::declval<T &>().Release())>> : std::true_type {};

template<typename T> T *own(T *p) {
    if constexpr (Intrusive<T>::value)
        p->AddRef();
    return p;
}

template<typename T> void destroy(T *p) {
    if constexpr (Intrusive<T>::value)
        p->Release();
    else
        delete p;
}

template<class T, size_t N> using Lanes = T[N];

// Copies between a Jolt value and its plain form. The generator adds an overload for each struct.
template<class T, std::enable_if_t<!std::is_array_v<T>, int> = 0>
void convert(const T &from, T &to) { to = from; }
inline void convert(const JPH::BodyID &from, uint32_t &to) { to = from.GetIndexAndSequenceNumber(); }
inline void convert(const uint32_t &from, JPH::BodyID &to) { to = JPH::BodyID(from); }
inline void convert(const JPH::SubShapeID &from, uint32_t &to) { to = from.GetValue(); }
inline void convert(const uint32_t &from, JPH::SubShapeID &to) { to.SetValue(from); }
inline void convert(const JPH::Float2 &from, Lanes<float, 2> &to) { to[0] = from.x; to[1] = from.y; }
inline void convert(const Lanes<float, 2> &from, JPH::Float2 &to) { to = JPH::Float2(from[0], from[1]); }
inline void convert(const JPH::Float3 &from, Lanes<float, 3> &to) { to[0] = from.x; to[1] = from.y; to[2] = from.z; }
inline void convert(const Lanes<float, 3> &from, JPH::Float3 &to) { to = JPH::Float3(from[0], from[1], from[2]); }
inline void convert(const JPH::Float4 &from, Lanes<float, 4> &to) { to[0] = from.x; to[1] = from.y; to[2] = from.z; to[3] = from.w; }
inline void convert(const Lanes<float, 4> &from, JPH::Float4 &to) { to = JPH::Float4(from[0], from[1], from[2], from[3]); }
inline void convert(const JPH::Double3 &from, Lanes<double, 3> &to) { to[0] = from.x; to[1] = from.y; to[2] = from.z; }
inline void convert(const Lanes<double, 3> &from, JPH::Double3 &to) { to = JPH::Double3(from[0], from[1], from[2]); }
inline void convert(const JPH::Vec3 &from, Lanes<float, 3> &to) { to[0] = from.GetX(); to[1] = from.GetY(); to[2] = from.GetZ(); }
inline void convert(const Lanes<float, 3> &from, JPH::Vec3 &to) { to = JPH::Vec3(from[0], from[1], from[2]); }
inline void convert(const JPH::Vec4 &from, Lanes<float, 4> &to) { to[0] = from.GetX(); to[1] = from.GetY(); to[2] = from.GetZ(); to[3] = from.GetW(); }
inline void convert(const Lanes<float, 4> &from, JPH::Vec4 &to) { to = JPH::Vec4(from[0], from[1], from[2], from[3]); }
inline void convert(const JPH::Quat &from, Lanes<float, 4> &to) { convert(from.GetXYZW(), to); }
inline void convert(const Lanes<float, 4> &from, JPH::Quat &to) { to = JPH::Quat(from[0], from[1], from[2], from[3]); }
inline void convert(const JPH::DVec3 &from, Lanes<double, 3> &to) { to[0] = from.GetX(); to[1] = from.GetY(); to[2] = from.GetZ(); }
inline void convert(const Lanes<double, 3> &from, JPH::DVec3 &to) { to = JPH::DVec3(from[0], from[1], from[2]); }
template<JPH::uint N, size_t M> void convert(const JPH::Vector<N> &from, float (&to)[M]) {
    static_assert(N == M);
    for (JPH::uint i = 0; i < N; ++i)
        to[i] = from[i];
}
template<JPH::uint N, size_t M> void convert(const float (&from)[M], JPH::Vector<N> &to) {
    static_assert(N == M);
    for (JPH::uint i = 0; i < N; ++i)
        to[i] = from[i];
}
// Matrices are in column-major order.
inline void convert(const JPH::Mat44 &from, Lanes<float, 16> &to) {
    for (JPH::uint c = 0; c < 4; ++c)
        for (JPH::uint r = 0; r < 4; ++r)
            to[4 * c + r] = from(r, c);
}
inline void convert(const Lanes<float, 16> &from, JPH::Mat44 &to) {
    for (JPH::uint c = 0; c < 4; ++c)
        to.SetColumn4(c, JPH::Vec4(from[4 * c], from[4 * c + 1], from[4 * c + 2], from[4 * c + 3]));
}
inline void convert(const JPH::DMat44 &from, Lanes<double, 16> &to) {
    for (JPH::uint c = 0; c < 3; ++c)
        for (JPH::uint r = 0; r < 4; ++r)
            to[4 * c + r] = from.GetColumn4(c)[r];
    const JPH::DVec3 translation = from.GetTranslation();
    for (JPH::uint r = 0; r < 3; ++r)
        to[12 + r] = translation[r];
    to[15] = 1.0;
}
inline void convert(const Lanes<double, 16> &from, JPH::DMat44 &to) {
    for (JPH::uint c = 0; c < 3; ++c)
        to.SetColumn4(c, JPH::Vec4(float(from[4 * c]), float(from[4 * c + 1]), float(from[4 * c + 2]), float(from[4 * c + 3])));
    to.SetTranslation(JPH::DVec3(from[12], from[13], from[14]));
}
template<class T, class U, size_t N> void convert(const T (&from)[N], U (&to)[N]) {
    for (size_t i = 0; i < N; ++i)
        convert(from[i], to[i]);
}

template<class T, class P> T load(const P &plain) {
    T value{};
    convert(plain, value);
    return value;
}

template<class P, class T> P store(const T &value) {
    P plain;
    convert(value, plain);
    return plain;
}

// Stands in for a native reference argument and copies the value back after the call.
template<class T, class P> struct WriteBack {
    T value;
    P &plain;
    ~WriteBack() { convert(value, plain); }
    operator T &() { return value; }
};
template<class T, class P> WriteBack<T, P> in_out(P &plain) { return {load<T>(plain), plain}; }
// The function only writes this argument, so the plain value can be uninitialized.
template<class T, class P> WriteBack<T, P> out(P &plain) { return {T{}, plain}; }

#include <Jolt/Compute/CPU/ComputeBufferCPU.h>

// HairTeleport reads the entire transposed buffer. InitCompute writes only the
// actual vertices. Mark unused CPU lanes fixed so they do not affect the grid.
static void init_hair_cpu(JPH::HairSettings &settings, JPH::ComputeSystemCPU *cpu) {
    settings.InitCompute(cpu);
    auto data = [](const JPH::Ref<JPH::ComputeBuffer> &buffer) {
        return static_cast<JPH::ComputeBufferCPU *>(buffer.GetPtr())->GetData();
    };
    auto *fixed = static_cast<uint32_t *>(data(settings.mVerticesFixedCB));
    auto *positions = static_cast<JPH::Float3 *>(data(settings.mVerticesPositionCB));
    auto *bishop = static_cast<uint32_t *>(data(settings.mVerticesBishopCB));
    auto *omega = static_cast<uint32_t *>(data(settings.mVerticesOmega0CB));
    auto *length = static_cast<float *>(data(settings.mVerticesLengthCB));
    const size_t count = settings.mSimStrands.size();
    for (size_t s = 0; s < count; ++s) {
        const auto vertices = settings.mSimStrands[s].VertexCount();
        const size_t last = (vertices - 1) * count + s;
        for (size_t v = vertices; v < settings.mMaxVerticesPerStrand; ++v) {
            const size_t i = v * count + s;
            fixed[i / 32] |= uint32_t(1) << (i % 32);
            positions[i] = positions[last];
            bishop[i] = bishop[last];
            omega[i] = omega[last];
            length[i] = length[last];
        }
    }
}
