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
// The bytes of IDs and most math types are those of their plain form. Matrices are in column-major order.
template<class T, class P> inline constexpr bool same_bytes = std::is_class_v<T> && std::is_trivially_copyable_v<T>
    && std::is_arithmetic_v<std::remove_all_extents_t<P>> && sizeof(T) == sizeof(P);
template<class T, class P> std::enable_if_t<same_bytes<T, P>> convert(const T &from, P &to) { std::memcpy(&to, &from, sizeof(to)); }
template<class P, class T> std::enable_if_t<same_bytes<T, P>> convert(const P &from, T &to) { std::memcpy(static_cast<void *>(&to), &from, sizeof(to)); }
// The others have padding.
inline void convert(const JPH::Vec3 &from, Lanes<float, 3> &to) { to[0] = from.GetX(); to[1] = from.GetY(); to[2] = from.GetZ(); }
inline void convert(const Lanes<float, 3> &from, JPH::Vec3 &to) { to = JPH::Vec3(from[0], from[1], from[2]); }
inline void convert(const JPH::DVec3 &from, Lanes<double, 3> &to) { to[0] = from.GetX(); to[1] = from.GetY(); to[2] = from.GetZ(); }
inline void convert(const Lanes<double, 3> &from, JPH::DVec3 &to) { to = JPH::DVec3(from[0], from[1], from[2]); }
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

// Lends a native argument to a callback in its plain form.
template<class P> struct Lent {
    P plain;
    template<class T> explicit Lent(const T &value) { convert(value, plain); }
    operator const P *() const { return &plain; }
};
// The callback can change this argument.
template<class T, class P> struct LentBack {
    T &value;
    P plain;
    explicit LentBack(T &v) : value(v) { convert(value, plain); }
    ~LentBack() { convert(plain, value); }
    operator P *() { return &plain; }
};
