use super::{Abi, Generator};
use std::fmt::Write;

impl Generator<'_> {
    pub(crate) fn queries(&mut self) {
        self.cpp.push_str(r#"
namespace JoltQuery {
using namespace JPH;

struct Settings {
    uint64_t broad_mask, object_mask;
    uint32_t excluded;
    float rotation[4], tolerance, separation;
    bool deepest, shrunken, back_faces;
};

struct PointHit { uint32_t body, sub_shape; };
struct RayHit {
    uint32_t body, sub_shape;
    Real position[3];
    float normal[3], fraction;
};
struct ShapeHit {
    uint32_t body, sub_shape, query_sub_shape;
    Float3 point_on_body, point_on_shape, penetration_axis;
    float penetration_depth, fraction;
    bool back_face;
};

enum class Action : uint8_t { Continue, Accept, Stop };
template<class Hit> struct Sink {
    Hit *closest;
    void *data;
    Action (*receive)(void *, const Hit *);
};

static Float3 xyz(Vec3Arg value) {
    return {value.GetX(), value.GetY(), value.GetZ()};
}
static ShapeHit contact(const CollideShapeResult &h, float fraction, bool back_face) {
    return {h.mBodyID2.GetIndexAndSequenceNumber(), h.mSubShapeID2.GetValue(), h.mSubShapeID1.GetValue(),
            xyz(h.mContactPointOn2), xyz(h.mContactPointOn1), xyz(h.mPenetrationAxis),
            h.mPenetrationDepth, fraction, back_face};
}

template<class Base, class Hit>
struct Collector final : Base {
    const Sink<Hit> &sink;
    const RRayCast *ray;
    bool found = false;

    explicit Collector(const Sink<Hit> &out, const RRayCast *r = nullptr) : sink(out), ray(r) {}

    RayHit pack(const RayCastResult &h) const {
        // The transformed shape in the context only lives through AddHit.
        RVec3 p = ray->GetPointOnRay(h.mFraction);
        Vec3 n = h.mFraction > 0 ? this->GetContext()->GetWorldSpaceSurfaceNormal(h.mSubShapeID2, p)
                                : Vec3::sZero();
        return {h.mBodyID.GetIndexAndSequenceNumber(), h.mSubShapeID2.GetValue(),
                {p.GetX(), p.GetY(), p.GetZ()}, {n.GetX(), n.GetY(), n.GetZ()}, h.mFraction};
    }
    static PointHit pack(const CollidePointResult &h) {
        return {h.mBodyID.GetIndexAndSequenceNumber(), h.mSubShapeID2.GetValue()};
    }
    static ShapeHit pack(const ShapeCastResult &h) { return contact(h, h.mFraction, h.mIsBackFaceHit); }
    static ShapeHit pack(const CollideShapeResult &h) { return contact(h, 0, false); }

    void AddHit(const typename Base::ResultType &h) override {
        // A leaf can deliver more hits after an early out.
        float key = h.GetEarlyOutFraction();
        if (this->ShouldEarlyOut() || key >= this->GetEarlyOutFraction())
            return;
        Hit hit = pack(h);
        if (sink.closest) {
            *sink.closest = hit;
            found = true;
            this->UpdateEarlyOutFraction(key);
        } else {
            Action action = sink.receive(sink.data, &hit);
            if (action == Action::Stop)
                this->ForceEarlyOut();
            else if (action == Action::Accept)
                this->UpdateEarlyOutFraction(key);
        }
    }
};

// Each call needs its own ShapeFilter because Jolt writes the current body ID.
struct Query final : BroadPhaseLayerFilter, ObjectLayerFilter, BodyFilter, ShapeFilter {
    const NarrowPhaseQuery &narrow;
    const Settings &settings;
    RVec3 origin;

    Query(const PhysicsSystem *system, const Settings *s, const Real *p)
        : narrow(system->GetNarrowPhaseQuery()), settings(*s), origin(p[0], p[1], p[2]) {}

    static bool included(uint64_t mask, uint32_t layer) {
        return layer >= 64 || (mask & (uint64_t(1) << layer)) == 0;
    }
    bool ShouldCollide(BroadPhaseLayer layer) const override {
        return included(settings.broad_mask, layer.GetValue());
    }
    bool ShouldCollide(ObjectLayer layer) const override {
        return included(settings.object_mask, layer);
    }
    bool ShouldCollide(const BodyID &id) const override {
        return id.GetIndexAndSequenceNumber() != settings.excluded;
    }
    using ShapeFilter::ShouldCollide;
    static bool needs_convex(const Shape *shape) {
        EShapeType t = shape->GetType();
        return t == EShapeType::Mesh || t == EShapeType::HeightField ||
               t == EShapeType::SoftBody || t == EShapeType::Plane;
    }
    bool ShouldCollide(const Shape *a, const SubShapeID &, const Shape *b, const SubShapeID &) const override {
        return !needs_convex(a) || !needs_convex(b);
    }

    EBackFaceMode back_faces() const {
        return settings.back_faces ? EBackFaceMode::CollideWithBackFaces : EBackFaceMode::IgnoreBackFaces;
    }
    RMat44 pose() const {
        const float *q = settings.rotation;
        return RMat44::sRotationTranslation(Quat(q[0], q[1], q[2], q[3]), origin);
    }

    bool cast_ray(const float *d, const Sink<RayHit> *out) const {
        RRayCast ray(origin, Vec3(d[0], d[1], d[2]));
        RayCastSettings s;
        s.SetBackFaceMode(back_faces());
        Collector<CastRayCollector, RayHit> collector(*out, &ray);
        narrow.CastRay(ray, s, collector, *this, *this, *this, *this);
        return collector.found;
    }
    void collide_point(const Sink<PointHit> *out) const {
        Collector<CollidePointCollector, PointHit> collector(*out);
        narrow.CollidePoint(origin, collector, *this, *this, *this, *this);
    }
    bool cast_shape(const Shape *shape, const float *d, const Sink<ShapeHit> *out) const {
        RShapeCast cast = RShapeCast::sFromWorldTransform(shape, Vec3::sOne(), pose(), Vec3(d[0], d[1], d[2]));
        ShapeCastSettings s;
        s.mReturnDeepestPoint = settings.deepest;
        s.mUseShrunkenShapeAndConvexRadius = settings.shrunken;
        s.SetBackFaceMode(back_faces());
        s.mCollisionTolerance = settings.tolerance;
        s.mActiveEdgeMovementDirection = cast.mDirection;
        Collector<CastShapeCollector, ShapeHit> collector(*out);
        narrow.CastShape(cast, s, origin, collector, *this, *this, *this, *this);
        return collector.found;
    }
    void collide_shape(const Shape *shape, const Sink<ShapeHit> *out) const {
        CollideShapeSettings s;
        s.mBackFaceMode = back_faces();
        s.mMaxSeparationDistance = settings.separation;
        s.mCollisionTolerance = settings.tolerance;
        Collector<CollideShapeCollector, ShapeHit> collector(*out);
        narrow.CollideShape(shape, Vec3::sOne(), pose().PreTranslated(shape->GetCenterOfMass()), s,
                            origin, collector, *this, *this, *this, *this);
    }
};
}
"#);
        let real = if self.double { "f64" } else { "f32" };
        writeln!(
            self.rust,
            r#"
#[repr(C)] #[derive(Clone, Copy)]
pub struct QuerySettings {{
    pub broad_mask: u64, pub object_mask: u64,
    /// Body index and sequence number, or `BodyID_cInvalidBodyID` to consider every body.
    pub excluded: u32,
    pub rotation: [f32; 4], pub tolerance: f32, pub separation: f32,
    pub deepest: bool, pub shrunken: bool, pub back_faces: bool,
}}
#[repr(C)] #[derive(Clone, Copy)]
pub struct QueryPointHit {{ pub body: u32, pub sub_shape: u32 }}
#[repr(C)] #[derive(Clone, Copy)]
pub struct QueryRayHit {{
    pub body: u32, pub sub_shape: u32, pub position: [{real}; 3],
    pub normal: [f32; 3], pub fraction: f32,
}}
#[repr(C)] #[derive(Clone, Copy)]
pub struct QueryShapeHit {{
    pub body: u32, pub sub_shape: u32, pub query_sub_shape: u32,
    pub point_on_body: [f32; 3], pub point_on_shape: [f32; 3], pub penetration_axis: [f32; 3],
    pub penetration_depth: f32, pub fraction: f32, pub back_face: bool,
}}
#[repr(u8)]
pub enum QueryAction {{ Continue, Accept, Stop }}
#[repr(C)]
pub struct QuerySink<T> {{
    pub closest: *mut T,
    pub data: *mut ::core::ffi::c_void,
    pub receive: Option<unsafe extern "C" fn(*mut ::core::ffi::c_void, *const T) -> QueryAction>,
}}
"#
        )
        .unwrap();

        for (method, hit, shape, cast) in [
            ("cast_ray", "RayHit", false, true),
            ("collide_point", "PointHit", false, false),
            ("cast_shape", "ShapeHit", true, true),
            ("collide_shape", "ShapeHit", true, false),
        ] {
            let mut args = vec![
                Abi::class("JPH::PhysicsSystem").ptr(true),
                Abi::new("JoltQuery::Settings", "QuerySettings").ptr(true),
                Abi::new("JPH::Real const *", format!("*const [{real}; 3]")),
            ];
            if shape {
                args.push(Abi::class("JPH::Shape").ptr(true));
            }
            if cast {
                args.push(Abi::new("float const *", "*const [f32; 3]"));
            }
            args.push(
                Abi::new(
                    format!("JoltQuery::Sink<JoltQuery::{hit}>"),
                    format!("QuerySink<Query{hit}>"),
                )
                .ptr(true),
            );
            let result = if cast { Abi::bool() } else { Abi::void() };
            let params = (3..args.len())
                .map(|i| format!("a{i}"))
                .collect::<Vec<_>>()
                .join(", ");
            let name = format!("Query_{method}");
            self.docs.insert(name.clone(), "Synchronous narrow-phase query. For a closest cast, set closest to writable storage and read it only on true. Otherwise set closest to null and provide receive. Continue visits all, Accept prunes farther hits, Stop ends traversal. Keep the arguments live, do not unwind or retain hits, and do not reenter the same broad phase.".into());
            self.emit(
                &name,
                &args,
                &result,
                &format!("return JoltQuery::Query(a0,a1,a2).{method}({params})"),
            );
        }
    }
}
