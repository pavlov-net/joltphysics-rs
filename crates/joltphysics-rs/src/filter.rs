//! A filter for the parts of colliding bodies.

use crate::{World, callbacks::Panics, shape, sys, world::Recheck};
use std::{ffi::c_void, ptr, sync::Arc};

/// One side of a pair that a shape filter decides on.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub struct ShapePart {
    /// Bits of the body's ID.
    pub body: u32,
    /// User data of the body.
    pub user_data: u64,
    /// The part of the body's compound shape. See [`World::part`].
    pub part: Option<u32>,
}

type Filter = Box<dyn Fn(ShapePart, ShapePart) -> bool + Send + Sync>;

pub(crate) struct ShapeFilter {
    // Drops before the state that its callback uses.
    _native: sys::Owned<sys::SimShapeFilter>,
    _state: Box<State>,
}

struct State {
    filter: Filter,
    panics: Arc<Panics>,
}

/// None for a compound as a whole, because Jolt asks again about each of its parts.
unsafe fn side(
    body: *const sys::Body,
    current: *const sys::Shape,
    sub_shape: u32,
) -> Option<ShapePart> {
    // SAFETY: Jolt passes a live body, a shape inside it and the ID of that shape.
    unsafe {
        let root = sys::Body_GetShape(body);
        let compound = shape::compound(root);
        if compound.is_some() && shape::unwrap(root).any(|s| ptr::eq(s, current)) {
            return None;
        }
        Some(ShapePart {
            body: sys::Body_GetID(body),
            user_data: sys::Body_GetUserData(body),
            part: compound.and_then(|compound| shape::part_of(compound, sub_shape)),
        })
    }
}

unsafe extern "C" fn should_collide(
    data: *mut c_void,
    body1: *const sys::Body,
    shape1: *const sys::Shape,
    sub_shape1: u32,
    body2: *const sys::Body,
    shape2: *const sys::Shape,
    sub_shape2: u32,
) -> bool {
    // SAFETY: The world keeps the state alive while the filter is installed, and Jolt passes live
    // arguments. The step holds an exclusive borrow of this world.
    unsafe {
        let state = &*data.cast::<State>();
        let (Some(first), Some(second)) = (
            side(body1, shape1, sub_shape1),
            side(body2, shape2, sub_shape2),
        ) else {
            return true;
        };
        state
            .panics
            .catch_contact(|| (state.filter)(first, second))
            .unwrap_or(true)
    }
}

impl World {
    /// Decides which parts of two bodies can collide during a step, after their layers and
    /// collision groups allow it. Return false to let the parts pass through each other. Pairs of
    /// parts that aren't close don't reach the filter, and others can reach it more than once.
    ///
    /// Jolt calls the filter from its worker threads while it has the bodies locked, so the filter
    /// must not use this world. Calls after a panic in any callback allow the collision, and the
    /// panic resumes at the end of the step. Queries and characters ignore the filter.
    pub fn set_shape_filter(
        &mut self,
        filter: impl Fn(ShapePart, ShapePart) -> bool + Send + Sync + 'static,
    ) {
        self.update_shape_filter(filter);
        self.shape_filter_changed();
    }

    /// As [`Self::set_shape_filter`], for a filter that decides the same as the last one about
    /// bodies that were already there, such as one that knows about new bodies. Jolt can then keep
    /// the contacts of pairs that have barely moved, instead of checking every pair again.
    pub fn update_shape_filter(
        &mut self,
        filter: impl Fn(ShapePart, ShapePart) -> bool + Send + Sync + 'static,
    ) {
        let state = Box::new(State {
            filter: Box::new(filter),
            panics: Arc::clone(&self.panics),
        });
        // SAFETY: The world owns the filter and its state, and the exclusive borrow excludes a
        // step while they change.
        unsafe {
            let native = sys::SimShapeFilter_from_callbacks(
                ptr::from_ref(&*state).cast_mut().cast(),
                &sys::SimShapeFilterCallbacks {
                    ShouldCollide: Some(should_collide),
                },
            );
            sys::PhysicsSystem_SetSimShapeFilter(self.as_raw(), native.as_ptr());
            self.shape_filter = Some(ShapeFilter {
                _native: native,
                _state: state,
            });
        }
    }

    /// Lets all parts collide again.
    pub fn clear_shape_filter(&mut self) {
        // SAFETY: The exclusive borrow excludes a step.
        unsafe { sys::PhysicsSystem_SetSimShapeFilter(self.as_raw(), ptr::null()) }
        self.shape_filter = None;
        self.shape_filter_changed();
    }

    /// Contacts that Jolt kept could have come from another filter.
    fn shape_filter_changed(&mut self) {
        self.filter_version += 1;
        self.recheck = Recheck::All;
    }
}
