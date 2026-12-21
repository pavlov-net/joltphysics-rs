//! Narrow-phase collision queries.

use crate::{
    BodyId, Position, Real, Shape, Vector, World,
    math::{nonnegative, to_position, to_vector},
    sys::*,
    world::{checked_position, checked_rotation, checked_vector},
};
use std::{ffi::c_void, mem::MaybeUninit, ops::ControlFlow, ptr};

/// A body hit by a ray.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct RayHit {
    /// The body that was hit.
    pub body: BodyId,
    /// The part of the body's shape that was hit.
    pub sub_shape: u32,
    /// Fraction along the displacement.
    pub fraction: f32,
    /// World position of the hit.
    pub position: Position,
    /// Captured at the pose the ray tested. Zero-fraction hits can start inside
    /// a solid, so only positive fractions carry a surface normal.
    pub normal: Option<Vector>,
}

/// A body that contains a point.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct PointHit {
    /// The body that contains the point.
    pub body: BodyId,
    /// The part of the body's shape that contains the point.
    pub sub_shape: u32,
}

/// A contact with a swept or stationary shape. Points are relative to the supplied
/// starting position so that their precision is independent of the world origin.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct ShapeHit {
    /// The body that was hit.
    pub body: BodyId,
    /// The part of the body's shape that was hit.
    pub sub_shape: u32,
    /// The part of the query shape that made contact.
    pub query_sub_shape: u32,
    /// Fraction along the displacement, zero for an overlap or initial contact.
    pub fraction: f32,
    /// Contact point on the body.
    pub point_on_body: Vector,
    /// Contact point on the query shape.
    pub point_on_shape: Vector,
    /// Direction to move the body out of the query shape. Magnitude is unspecified.
    pub penetration_axis: Vector,
    /// Negative for separated shapes within the requested separation distance.
    pub penetration_depth: f32,
    /// Whether the query hit the back of a triangle.
    pub back_face: bool,
}

/// A reusable set of filters and narrow-phase settings. Queries borrow the world
/// for reading. Positions refer to the shape origin, including for offset shapes.
/// Invalid coordinates or rotations panic. Shape queries skip pairs where both
/// leaves are meshes, height fields, soft bodies or planes.
#[derive(Clone, Copy)]
#[must_use]
pub struct Query<'a> {
    world: &'a World,
    excluded: Option<&'a BodyId>,
    settings: QuerySettings,
}

impl World {
    pub(crate) fn assert_query_available(&self) {
        ACTIVE.with_borrow(|worlds| {
            assert!(
                !worlds.contains(&ptr::from_ref(self)),
                "cannot re-enter this world's broad phase from a query callback"
            );
        });
    }

    /// Starts a query against every body. Narrow it with the methods on [Query].
    pub fn query(&self) -> Query<'_> {
        Query {
            world: self,
            excluded: None,
            settings: QuerySettings {
                broad_mask: 0,
                object_mask: 0,
                // SAFETY: This reads a constant.
                excluded: unsafe { BodyID_cInvalidBodyID() },
                rotation: [0., 0., 0., 1.],
                deepest: true,
                shrunken: false,
                // SAFETY: As above.
                tolerance: unsafe { JPH_cDefaultCollisionTolerance() },
                separation: 0.,
                back_faces: false,
            },
        }
    }
}

// Jolt holds a non-recursive shared lock for the entire broad-phase walk.
// Track the current thread's callbacks so queries of other worlds stay independent.
thread_local! {
    static ACTIVE: std::cell::RefCell<Vec<*const World>> = const { std::cell::RefCell::new(Vec::new()) };
}

struct QueryCallback;

impl QueryCallback {
    fn enter(world: &World) -> Self {
        ACTIVE.with_borrow_mut(|worlds| worlds.push(ptr::from_ref(world)));
        Self
    }
}

impl Drop for QueryCallback {
    fn drop(&mut self) {
        ACTIVE.with_borrow_mut(|worlds| {
            worlds.pop();
        });
    }
}

// Only a successful closest query initializes the output slot.
unsafe fn closest<H>(run: impl FnOnce(&QuerySink<H>) -> bool) -> Option<H> {
    let mut hit = MaybeUninit::uninit();
    run(&QuerySink {
        closest: hit.as_mut_ptr(),
        data: ptr::null_mut(),
        receive: None,
    })
    // SAFETY: A successful closest query initialized the slot.
    .then(|| unsafe { hit.assume_init() })
}

struct Stream<F, B> {
    receive: F,
    result: std::thread::Result<ControlFlow<B>>,
}

unsafe extern "C" fn stream_hit<H, F, B>(data: *mut c_void, hit: *const H) -> QueryAction
where
    F: FnMut(&H) -> ControlFlow<B, QueryAction>,
{
    // AddHit is synchronous. Leave the panic payload in Rust until the broad phase unlocks.
    // SAFETY: `stream` passes a pointer to its own state, which nothing else uses during the query.
    let state = unsafe { &mut *data.cast::<Stream<F, B>>() };
    match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        // SAFETY: Jolt passes a live hit.
        (state.receive)(unsafe { &*hit })
    })) {
        Ok(ControlFlow::Continue(action)) => return action,
        Ok(ControlFlow::Break(value)) => state.result = Ok(ControlFlow::Break(value)),
        Err(payload) => state.result = Err(payload),
    }
    QueryAction::Stop
}

fn stream<H, F, B>(run: impl FnOnce(&QuerySink<H>), receive: F) -> ControlFlow<B>
where
    F: FnMut(&H) -> ControlFlow<B, QueryAction>,
{
    let mut state = Stream {
        receive,
        result: Ok(ControlFlow::Continue(())),
    };
    run(&QuerySink {
        closest: ptr::null_mut(),
        data: ptr::from_mut(&mut state).cast(),
        receive: Some(stream_hit::<H, F, B>),
    });
    match state.result {
        Ok(flow) => flow,
        Err(payload) => std::panic::resume_unwind(payload),
    }
}

// Handles are resolved from these compact hits once Jolt has released its locks.
fn gather<H: Copy>(run: impl FnOnce(&QuerySink<H>)) -> Vec<H> {
    let mut hits = Vec::new();
    let _: ControlFlow<()> = stream(run, |&hit| {
        hits.push(hit);
        ControlFlow::Continue(QueryAction::Continue)
    });
    hits
}

fn order(fraction: f32, depth: f32) -> f32 {
    if fraction > 0. { fraction } else { -depth }
}

impl<'a> Query<'a> {
    /// Ignores one body, replacing any body excluded earlier.
    pub fn exclude(mut self, body: &'a BodyId) -> Self {
        self.excluded = Some(body);
        self
    }

    /// Bit n skips broad phase layer n. Higher layer numbers pass through.
    pub fn skip_broad_phase_layers(mut self, mask: u64) -> Self {
        self.settings.broad_mask = mask;
        self
    }

    /// Bit n skips object layer n. Higher layer numbers pass through.
    pub fn skip_object_layers(mut self, mask: u64) -> Self {
        self.settings.object_mask = mask;
        self
    }

    /// Unit quaternion in XYZW order. Rotates a swept or overlapping shape around its origin.
    pub fn rotation(mut self, rotation: impl Into<[f32; 4]>) -> Self {
        self.settings.rotation = rotation.into();
        self
    }

    /// Calculate penetration depth and direction when a sweep starts in contact (default).
    /// Disabling this can give approximate depths, contact points and normals, so
    /// initial overlaps may no longer be ordered by their true depth.
    pub fn return_deepest_point(mut self, enabled: bool) -> Self {
        self.settings.deepest = enabled;
        self
    }

    /// Shrink by the convex radius and expand again during a sweep.
    pub fn use_shrunken_shape(mut self, enabled: bool) -> Self {
        self.settings.shrunken = enabled;
        self
    }

    /// The distance in meters below which shapes count as touching.
    pub fn collision_tolerance(&self) -> f32 {
        self.settings.tolerance
    }

    /// Sets the distance in meters below which shapes count as touching. Panics unless it is
    /// positive.
    pub fn with_collision_tolerance(mut self, meters: f32) -> Self {
        assert!(meters.is_finite() && meters > 0.);
        self.settings.tolerance = meters;
        self
    }

    /// Include near misses within this distance in overlap queries.
    pub fn max_separation_distance(mut self, meters: f32) -> Self {
        assert!(nonnegative(meters));
        self.settings.separation = meters;
        self
    }

    /// Includes hits on the back faces of triangles.
    pub fn collide_with_back_faces(mut self, enabled: bool) -> Self {
        self.settings.back_faces = enabled;
        self
    }

    fn settings(&self) -> QuerySettings {
        self.world.assert_query_available();
        let mut settings = self.settings;
        if let Some(body) = self.excluded {
            settings.excluded = self.world.bits(body);
        }
        settings
    }

    fn body(&self, bits: u32) -> BodyId {
        self.world
            .body_id_from_bits(bits)
            .expect("unregistered query hit")
    }

    fn ray_hit(&self, hit: &QueryRayHit) -> RayHit {
        RayHit {
            body: self.body(hit.body),
            sub_shape: hit.sub_shape,
            fraction: hit.fraction,
            position: to_position(hit.position),
            normal: (hit.fraction > 0.).then(|| to_vector(hit.normal)),
        }
    }

    unsafe fn ray(
        &self,
        origin: impl Into<[Real; 3]>,
        displacement: impl Into<[f32; 3]>,
        sink: &QuerySink<QueryRayHit>,
    ) -> bool {
        let origin = checked_position(origin).expect("invalid origin");
        let delta = checked_vector(displacement).expect("invalid displacement");
        // SAFETY: The world is live, and the arguments and sink outlive the call.
        unsafe {
            Query_cast_ray(
                self.world.as_raw(),
                &self.settings(),
                &raw const origin,
                &raw const delta,
                sink,
            )
        }
    }

    /// Finds the first hit from origin to origin + displacement.
    pub fn cast_ray(
        &self,
        origin: impl Into<[Real; 3]>,
        displacement: impl Into<[f32; 3]>,
    ) -> Option<RayHit> {
        // SAFETY: `ray` returns true only if it wrote a hit to the sink.
        unsafe { closest(|sink| self.ray(origin, displacement, sink)) }
            .map(|hit| self.ray_hit(&hit))
    }

    /// Returns hits in increasing fraction order.
    pub fn cast_ray_all<P: Into<[Real; 3]>, D: Into<[f32; 3]>>(
        &self,
        origin: P,
        displacement: D,
    ) -> impl ExactSizeIterator<Item = RayHit> + use<'a, P, D> {
        // SAFETY: `gather` supplies a sink that accepts ray hits.
        let mut hits = gather(|sink| unsafe {
            self.ray(origin, displacement, sink);
        });
        hits.sort_unstable_by(|a, b| a.fraction.total_cmp(&b.fraction));
        let query = *self;
        hits.into_iter().map(move |hit| query.ray_hit(&hit))
    }

    /// Meshes must form a closed surface for an inside test to be meaningful.
    pub fn collide_point<P: Into<[Real; 3]>>(
        &self,
        point: P,
    ) -> impl ExactSizeIterator<Item = PointHit> + use<'a, P> {
        let point = checked_position(point).expect("invalid point");
        // SAFETY: The world is live, and the arguments and sink outlive the call.
        let hits = gather(|sink| unsafe {
            Query_collide_point(
                self.world.as_raw(),
                &self.settings(),
                &raw const point,
                sink,
            );
        });
        let query = *self;
        hits.into_iter().map(move |hit| PointHit {
            body: query.body(hit.body),
            sub_shape: hit.sub_shape,
        })
    }

    // None requests a stationary overlap, distinct from a zero-length sweep.
    unsafe fn shapes(
        &self,
        shape: &Shape,
        start: [Real; 3],
        displacement: Option<[f32; 3]>,
        sink: &QuerySink<QueryShapeHit>,
    ) -> bool {
        let origin = checked_position(start).expect("invalid position");
        checked_rotation(self.settings.rotation).expect("invalid rotation");
        let settings = self.settings();
        // SAFETY: The world and shape are live, and the arguments and sink outlive the call.
        unsafe {
            if let Some(delta) = displacement {
                let delta = checked_vector(delta).expect("invalid displacement");
                Query_cast_shape(
                    self.world.as_raw(),
                    &raw const settings,
                    &raw const origin,
                    shape.as_raw(),
                    &raw const delta,
                    sink,
                )
            } else {
                Query_collide_shape(
                    self.world.as_raw(),
                    &raw const settings,
                    &raw const origin,
                    shape.as_raw(),
                    sink,
                );
                false
            }
        }
    }

    fn contact(&self, hit: &QueryShapeHit) -> ShapeHit {
        ShapeHit {
            body: self.body(hit.body),
            sub_shape: hit.sub_shape,
            query_sub_shape: hit.query_sub_shape,
            fraction: hit.fraction,
            back_face: hit.back_face,
            point_on_body: to_vector(hit.point_on_body),
            point_on_shape: to_vector(hit.point_on_shape),
            penetration_axis: to_vector(hit.penetration_axis),
            penetration_depth: hit.penetration_depth,
        }
    }

    /// Returns the earliest hit. Among initial contacts the deepest one wins.
    pub fn cast_shape(
        &self,
        shape: &Shape,
        start: impl Into<[Real; 3]>,
        displacement: impl Into<[f32; 3]>,
    ) -> Option<ShapeHit> {
        // SAFETY: `shapes` returns true only if it wrote a hit to the sink.
        unsafe { closest(|sink| self.shapes(shape, start.into(), Some(displacement.into()), sink)) }
            .map(|hit| self.contact(&hit))
    }

    /// Returns the closest accepted contact, preferring the deepest initial overlap.
    /// The predicate runs in traversal order. Accepting a hit prunes farther candidates.
    /// A panic resumes after Jolt releases its locks. Querying this world again on
    /// the callback thread panics. Use [Self::cast_shape_all] for nested queries.
    pub fn cast_shape_where(
        &self,
        shape: &Shape,
        start: impl Into<[Real; 3]>,
        displacement: impl Into<[f32; 3]>,
        mut accept: impl FnMut(&ShapeHit) -> bool,
    ) -> Option<ShapeHit> {
        let mut best = None;
        let _: ControlFlow<()> = stream(
            // SAFETY: `stream` supplies a sink that accepts shape hits.
            |sink| unsafe {
                self.shapes(shape, start.into(), Some(displacement.into()), sink);
            },
            |raw| {
                let hit = self.contact(raw);
                let _active = QueryCallback::enter(self.world);
                if accept(&hit) {
                    best = Some(hit);
                    ControlFlow::Continue(QueryAction::Accept)
                } else {
                    ControlFlow::Continue(QueryAction::Continue)
                }
            },
        );
        best
    }

    /// Visits contacts in traversal order without collecting or sorting. Return
    /// `ControlFlow::Break(value)` to stop or `ControlFlow::<()>::Continue(())` to continue.
    /// Panics resume after Jolt releases its locks. For nested queries on this
    /// world use [Self::collide_shape]. Re-entering this world's broad phase here panics.
    pub fn visit_overlaps<B>(
        &self,
        shape: &Shape,
        position: impl Into<[Real; 3]>,
        mut visit: impl FnMut(ShapeHit) -> ControlFlow<B>,
    ) -> ControlFlow<B> {
        stream(
            // SAFETY: `stream` supplies a sink that accepts shape hits.
            |sink| unsafe {
                self.shapes(shape, position.into(), None, sink);
            },
            |raw| {
                let _active = QueryCallback::enter(self.world);
                visit(self.contact(raw)).map_continue(|()| QueryAction::Continue)
            },
        )
    }

    fn contacts(
        &self,
        shape: &Shape,
        start: [Real; 3],
        displacement: Option<[f32; 3]>,
    ) -> impl ExactSizeIterator<Item = ShapeHit> + use<'a> {
        // SAFETY: `gather` supplies a sink that accepts shape hits.
        let mut hits = gather(|sink| unsafe {
            self.shapes(shape, start, displacement, sink);
        });
        let key = |h: &QueryShapeHit| order(h.fraction, h.penetration_depth);
        hits.sort_unstable_by(|a, b| key(a).total_cmp(&key(b)));
        let query = *self;
        hits.into_iter().map(move |hit| query.contact(&hit))
    }

    /// Sorted in Jolt's early-out order, with initial overlaps sorted deepest first.
    pub fn cast_shape_all<P: Into<[Real; 3]>, D: Into<[f32; 3]>>(
        &self,
        shape: &Shape,
        start: P,
        displacement: D,
    ) -> impl ExactSizeIterator<Item = ShapeHit> + use<'a, P, D> {
        self.contacts(shape, start.into(), Some(displacement.into()))
    }

    /// Returns nearby contacts in order of decreasing penetration.
    pub fn collide_shape<P: Into<[Real; 3]>>(
        &self,
        shape: &Shape,
        position: P,
    ) -> impl ExactSizeIterator<Item = ShapeHit> + use<'a, P> {
        self.contacts(shape, position.into(), None)
    }
}
