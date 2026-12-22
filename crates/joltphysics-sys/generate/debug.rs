use super::{Abi, Generator};
use std::fmt::Write;

impl Generator<'_> {
    pub(crate) fn debug(&mut self) {
        self.cpp.push_str(r#"
#include <mutex>
namespace JoltCapture {
using namespace JPH;

struct Point { Real xyz[3]; };
struct Rgba { uint8_t rgba[4]; };
struct Line { Point from, to; Rgba color; };
struct Face { Point vertices[3]; Rgba color; bool cast_shadow, double_sided; };
struct Label { Point position; Rgba color; float height; size_t offset, length; };

static_assert(sizeof(Point) == sizeof(Real) * 3 && alignof(Point) == alignof(Real));
static_assert(sizeof(Rgba) == 4 && alignof(Rgba) == 1 && sizeof(bool) == 1);

struct Frame {
    Array<Line> lines;
    Array<Face> triangles;
    Array<Label> labels;
    String text;
    DebugRenderer::ECullMode cull = DebugRenderer::ECullMode::CullBackFace;
};

static Point point(RVec3Arg p) { return {{p.GetX(), p.GetY(), p.GetZ()}}; }
static Rgba rgba(ColorArg c) { return {{c.r, c.g, c.b, c.a}}; }

// Jolt also calls its global renderer from workers. Only the synchronous
// draw calls on this thread belong to the requested world.
static thread_local Frame *sink = nullptr;

class Renderer final : public DebugRendererSimple {
public:
    void DrawLine(RVec3Arg from, RVec3Arg to, ColorArg color) override {
        if (sink) sink->lines.push_back(Line{point(from), point(to), rgba(color)});
    }
    void DrawTriangle(RVec3Arg a, RVec3Arg b, RVec3Arg c, ColorArg color, ECastShadow shadows) override {
        if (!sink) return;
        const bool reverse = sink->cull == ECullMode::CullFrontFace;
        sink->triangles.push_back(Face{{point(a), point(reverse ? c : b), point(reverse ? b : c)},
                                       rgba(color), shadows == ECastShadow::On, sink->cull == ECullMode::Off});
    }
    void DrawGeometry(RMat44Arg model, const AABox &bounds, float scale, ColorArg color,
                      const GeometryRef &geometry, ECullMode cull, ECastShadow shadows, EDrawMode mode) override {
        if (!sink) return;
        // DebugRendererSimple expands the batch but discards its culling mode.
        auto previous = std::exchange(sink->cull, cull);
        DebugRendererSimple::DrawGeometry(model, bounds, scale, color, geometry, cull, shadows, mode);
        sink->cull = previous;
    }
    void DrawText3D(RVec3Arg pos, const string_view &text, ColorArg color, float height) override {
        if (sink) {
            sink->labels.push_back(Label{point(pos), rgba(color), height, sink->text.size(), text.size()});
            if (!text.empty()) sink->text.append(text.data(), text.size());
        }
    }
};

static Renderer &renderer() {
    static Renderer instance;
    return instance;
}

static void capture(Frame *out, PhysicsSystem *world, const BodyManager::DrawSettings *settings,
                    bool constraints, bool limits, bool axes, const BodyDrawFilter *bodies) {
    // NextFrame swaps shared geometry caches.
    static std::mutex mutex;
    std::lock_guard<std::mutex> lock(mutex);
    auto &r = renderer();
    out->lines.clear();
    out->triangles.clear();
    out->labels.clear();
    out->text.clear();
    sink = out;
    if (constraints) world->DrawConstraints(&r);
    if (limits) world->DrawConstraintLimits(&r);
    if (axes) world->DrawConstraintReferenceFrame(&r);
    world->DrawBodies(*settings, &r, bodies);
    sink = nullptr;
    r.NextFrame();
}
}
"#);
        let real = if self.double { "f64" } else { "f32" };
        self.opaque("DebugCapture");
        writeln!(self.rust, r#"
#[repr(C)] #[derive(Clone, Copy, Debug)]
pub struct DebugLine {{ pub from: [{real}; 3], pub to: [{real}; 3], pub color: [u8; 4] }}
/// Vertices wind counterclockwise when viewed from the front. Disable culling for double-sided faces.
#[repr(C)] #[derive(Clone, Copy, Debug)]
pub struct DebugTriangle {{ pub vertices: [[{real}; 3]; 3], pub color: [u8; 4], pub cast_shadow: bool, pub double_sided: bool }}
#[repr(C)] #[derive(Clone, Copy, Debug)]
pub struct DebugLabel {{ pub position: [{real}; 3], pub color: [u8; 4], pub height: f32, pub offset: usize, pub length: usize }}
"#).unwrap();

        let frame = Abi::new("JoltCapture::Frame", "DebugCapture");
        self.construct(&frame);
        self.delete(&frame);
        self.emit(
            "DebugCapture_initialize",
            &[],
            &Abi::void(),
            "(void)JoltCapture::renderer()",
        );
        self.docs.insert("DebugCapture_renderer".into(), "Borrows the process-wide DebugRendererSimple. Primitives are recorded only during capture.\n\n# Safety\nInitialize the global Jolt registry first. Never adopt, delete or replace this renderer. Exclude concurrent access, including debug draws and simulation calls.".into());
        self.emit(
            "DebugCapture_renderer",
            &[],
            &Abi::class("JPH::DebugRendererSimple").ptr(false),
            "return &JoltCapture::renderer()",
        );
        let mut arguments = vec![
            frame.ptr(false),
            Abi::class("JPH::PhysicsSystem").ptr(false),
            Abi::class("JPH::BodyManager::DrawSettings").ptr(true),
            Abi::bool(),
            Abi::bool(),
            Abi::bool(),
        ];
        self.emit(
            "DebugCapture_draw",
            &arguments,
            &Abi::void(),
            "JoltCapture::capture(a0, a1, a2, a3, a4, a5, nullptr)",
        );
        arguments.push(Abi::class("JPH::BodyDrawFilter").ptr(true));
        self.docs.insert("DebugCapture_draw_filtered".into(), "Draws the constraints, then the bodies that the filter accepts. Jolt asks about each body just before it draws it.".into());
        self.emit(
            "DebugCapture_draw_filtered",
            &arguments,
            &Abi::void(),
            "JoltCapture::capture(a0, a1, a2, a3, a4, a5, a6)",
        );
        for (name, element) in [
            ("lines", Abi::new("JoltCapture::Line", "DebugLine")),
            ("triangles", Abi::new("JoltCapture::Face", "DebugTriangle")),
            ("labels", Abi::new("JoltCapture::Label", "DebugLabel")),
            ("text", Abi::new("char", "::std::ffi::c_char")),
        ] {
            self.emit(
                &format!("DebugCapture_{name}_len"),
                &[frame.ptr(true)],
                &Abi::size(),
                &format!("return a0->{name}.size()"),
            );
            self.emit(
                &format!("DebugCapture_{name}_data"),
                &[frame.ptr(true)],
                &element.ptr(true),
                &format!("return a0->{name}.data()"),
            );
        }
    }
}
