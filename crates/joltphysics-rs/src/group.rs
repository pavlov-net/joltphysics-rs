//! Finer control over which bodies collide than layers give.

use crate::{BodyId, Error, World, sys::*};
use std::{fmt, sync::Arc};

/// Decides which members of a group collide with each other, for up to 65,536 kinds of member.
/// Bodies in different groups always collide, if their layers do.
#[derive(Clone)]
pub struct GroupFilter(Arc<Table>);

struct Table {
    native: Owned<GroupFilterTable>,
    members: u32,
}

// SAFETY: The table is immutable after construction and uses atomic reference counts.
unsafe impl Send for Table {}
// SAFETY: As above.
unsafe impl Sync for Table {}

impl fmt::Debug for GroupFilter {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("GroupFilter")
            .field("members", &self.0.members)
            .finish()
    }
}

impl GroupFilter {
    /// Creates a filter for this many kinds of member. The listed pairs don't collide. Neither do
    /// two members of the same kind.
    pub fn new(members: u32, disabled: &[(u32, u32)]) -> Result<Self, Error> {
        let invalid = |&(a, b): &(u32, u32)| a == b || a.max(b) >= members;
        if !(1..=1 << 16).contains(&members) || disabled.iter().any(invalid) {
            return Err(Error::InvalidValue);
        }
        crate::initialize();
        // SAFETY: The members are inside the table, and nothing else refers to it yet.
        let native = unsafe {
            let native = GroupFilterTable_new_u32(members);
            for &(a, b) in disabled {
                GroupFilterTable_DisableCollision(native.as_ptr(), a, b);
            }
            native
        };
        Ok(Self(Arc::new(Table { native, members })))
    }
}

/// Makes a body part of a group.
#[derive(Debug, Clone)]
pub struct CollisionGroup {
    /// Decides which members collide. Only members that share a filter are compared.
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
                Some(group) => {
                    if group.group >= RAGDOLL_GROUPS || group.member >= group.filter.0.members {
                        return Err(Error::InvalidValue);
                    }
                    CollisionGroup_new_GroupFilter_u32_u32(
                        GroupFilterTable_as_GroupFilter(group.filter.0.native.as_ptr()),
                        group.group,
                        group.member,
                    )
                }
                None => CollisionGroup_new(),
            };
            BodyInterface_SetCollisionGroup(self.bodies_mut(), id, native.as_ptr());
        }
        Ok(())
    }
}
