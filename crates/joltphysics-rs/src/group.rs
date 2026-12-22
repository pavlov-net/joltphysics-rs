//! Finer control over which bodies collide than layers give.

use crate::{BodyId, Error, World, callbacks::release, sys, sys::*};
use std::{
    ffi::c_void,
    fmt, ptr,
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
};

/// Decides which members of a group collide with each other. Clones are the same filter.
/// Bodies in different groups always collide, if their layers do.
///
/// A scene that Jolt saves with `SaveBinaryState` keeps a filter of up to 65,536 members, as a
/// `GroupFilterTable`. Jolt's object streams leave it out.
#[derive(Clone)]
pub struct GroupFilter(Arc<Filter>);

struct Filter {
    native: Owned<sys::GroupFilter>,
    pairs: Arc<Pairs>,
}

// SAFETY: The native filter is immutable after construction and uses atomic reference counts.
unsafe impl Send for Filter {}
// SAFETY: As above.
unsafe impl Sync for Filter {}

/// The native filter holds this too, until Jolt has released it.
struct Pairs {
    members: u32,
    /// The listed pairs in the order of their keys, and whether each collides.
    listed: Vec<(u64, AtomicBool)>,
}

impl Pairs {
    /// The same for both orders.
    fn key(a: u32, b: u32) -> u64 {
        u64::from(a.min(b)) << 32 | u64::from(a.max(b))
    }

    fn find(&self, a: u32, b: u32) -> Option<&AtomicBool> {
        let key = Self::key(a, b);
        let index = self.listed.binary_search_by_key(&key, |(key, _)| *key);
        index.ok().map(|index| &self.listed[index].1)
    }
}

/// The answers of Jolt's own `GroupFilterTable`, which has a bit for every pair.
unsafe extern "C" fn can_collide(
    data: *mut c_void,
    first: *const sys::CollisionGroup,
    second: *const sys::CollisionGroup,
) -> bool {
    // SAFETY: Jolt passes live groups, and the native filter keeps the pairs alive.
    unsafe {
        if CollisionGroup_GetGroupID(first) != CollisionGroup_GetGroupID(second) {
            return true;
        }
        let filters = [first, second].map(|group| CollisionGroup_GetGroupFilter(group));
        let [a, b] = [first, second].map(|group| CollisionGroup_GetSubGroupID(group));
        if !ptr::eq(filters[0], filters[1]) || a == b {
            return false;
        }
        let pair = (*data.cast::<Pairs>()).find(a, b);
        pair.is_none_or(|collide| collide.load(Ordering::Relaxed))
    }
}

/// Saves a filter of Jolt's own, because Jolt couldn't load this one.
unsafe extern "C" fn save(data: *mut c_void, stream: *mut StreamOut) {
    // SAFETY: Jolt passes a live stream, and the native filter keeps the pairs alive.
    unsafe {
        let pairs = &*data.cast::<Pairs>();
        if pairs.members > 1 << 16 {
            // The table would be too large. Jolt reports an error when it loads an unknown type.
            let unknown = 0_u32;
            StreamOut_WriteBytes(stream, (&raw const unknown).cast(), 4);
            return;
        }
        let table = GroupFilterTable_new_u32(pairs.members);
        for (key, collides) in &pairs.listed {
            if !collides.load(Ordering::Relaxed) {
                GroupFilterTable_DisableCollision(table.as_ptr(), (key >> 32) as u32, *key as u32);
            }
        }
        GroupFilterTable_SaveBinaryState(table.as_ptr(), stream);
    }
}

impl fmt::Debug for GroupFilter {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("GroupFilter")
            .field("members", &self.0.pairs.members)
            .finish()
    }
}

impl GroupFilter {
    /// Creates a filter for this many kinds of member. The listed pairs don't collide. Neither do
    /// two members of the same kind.
    pub fn new(members: u32, disabled: &[(u32, u32)]) -> Result<Self, Error> {
        let invalid = |&(a, b): &(u32, u32)| a == b || a.max(b) >= members;
        if members == 0 || disabled.iter().any(invalid) {
            return Err(Error::InvalidValue);
        }
        let mut keys: Vec<_> = disabled.iter().map(|&(a, b)| Pairs::key(a, b)).collect();
        keys.sort_unstable();
        keys.dedup();
        let listed = keys.into_iter().map(|key| (key, AtomicBool::new(false)));
        let pairs = Arc::new(Pairs {
            members,
            listed: listed.collect(),
        });
        crate::initialize();
        // SAFETY: The callbacks only use the pairs, until Jolt releases the filter. Jolt copies the table.
        let native = unsafe {
            GroupFilter_from_callbacks(
                Arc::into_raw(Arc::clone(&pairs)).cast_mut().cast(),
                &GroupFilterCallbacks {
                    CanCollide: can_collide,
                    SaveBinaryState: Some(save),
                    RestoreBinaryState: None,
                    Drop: Some(release::<Pairs>),
                },
            )
        };
        Ok(Self(Arc::new(Filter { native, pairs })))
    }

    /// Lets a pair collide that [`Self::new`] listed, or keeps it apart again, such as when the
    /// joint between them breaks. All bodies with this filter follow in their next step. Returns
    /// [`Error::InvalidValue`] for a pair that wasn't listed.
    pub fn set_collides(&self, first: u32, second: u32, collides: bool) -> Result<(), Error> {
        let pair = self.0.pairs.find(first, second);
        pair.ok_or(Error::InvalidValue)?
            .store(collides, Ordering::Relaxed);
        Ok(())
    }
}

/// Makes a body part of a group.
#[derive(Debug, Clone)]
pub struct CollisionGroup {
    /// Decides which members collide. Bodies in the same group with different filters don't.
    pub filter: GroupFilter,
    /// Identifies the group. Must be less than 2<sup>31</sup>, because ragdolls use the rest.
    pub group: u32,
    /// Which kind of member this is, for the filter.
    pub member: u32,
}

/// Groups from here on belong to ragdolls.
pub(crate) const RAGDOLL_GROUPS: u32 = 1 << 31;

impl World {
    /// Puts a body in a collision group, or takes it out of one. This also applies to the parts of a
    /// ragdoll, which start in a group of their own.
    pub fn set_collision_group(
        &mut self,
        body: &BodyId,
        group: Option<&CollisionGroup>,
    ) -> Result<(), Error> {
        let id = self.id(body);
        // SAFETY: `id` checked the body. Jolt copies the group and retains the filter.
        unsafe {
            let native = match group {
                Some(CollisionGroup {
                    filter: GroupFilter(filter),
                    group,
                    member,
                }) => {
                    if *group >= RAGDOLL_GROUPS || *member >= filter.pairs.members {
                        return Err(Error::InvalidValue);
                    }
                    CollisionGroup_new_GroupFilter_u32_u32(filter.native.as_ptr(), *group, *member)
                }
                None => CollisionGroup_new(),
            };
            BodyInterface_SetCollisionGroup(self.bodies_mut(), id, native.as_ptr());
        }
        Ok(())
    }
}
