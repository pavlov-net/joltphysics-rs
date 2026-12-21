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
