//! Changes to Jolt's sources. The build compiles the changed copies.

use std::{
    fs,
    path::{Path, PathBuf},
};

/// Each source's name, and the text to replace in it.
const ADJUSTMENTS: &[(&str, &[(&str, &str)])] = &[
    // TryGetBody reads mBodies.size() with just a per-body lock. Populate the
    // free list up front so concurrent insertions never grow the array.
    (
        "BodyManager",
        &[
            (
                "mBodies.reserve(inMaxBodies);",
                r#"    mBodies.resize(inMaxBodies);
    for (uint32 index = inMaxBodies; index > 0; )
    {
        --index;
        mBodies[index] = reinterpret_cast<Body *>(mBodyIDFreeListStart);
        mBodyIDFreeListStart = (uintptr_t(index) << cFreedBodyIndexShift) | cIsFreedBody;
    }
"#,
            ),
            // A shape or sensor change queues an ID until the next active update.
            // Retire that entry before the slot and its sequence number can be reused.
            (
                "mBodies[idx] = (Body *)mBodyIDFreeListStart;",
                r#"if (body->IsCollisionCacheInvalid())
    {
        lock_guard lock(mBodiesCacheInvalidMutex);
        auto it = std::find(mBodiesCacheInvalid.begin(), mBodiesCacheInvalid.end(), inBodyID);
        JPH_ASSERT(it != mBodiesCacheInvalid.end());
        *it = mBodiesCacheInvalid.back();
        mBodiesCacheInvalid.pop_back();
        body->ValidateContactCacheInternal();
    }
    mBodies[idx] = (Body *)mBodyIDFreeListStart;"#,
            ),
            // These two thread-local overrides are private to BodyManager.cpp.
            (
                "static thread_local bool sOverrideAllowDeactivation = false;",
                r#"static thread_local bool sOverrideAllowDeactivation = false;

    extern "C" void jph_swap_contact_access(BodyAccess::EAccess *position, BodyAccess::EAccess *velocity, bool *activate, bool *deactivate) noexcept
    {
        std::swap(*position, BodyAccess::sPositionAccess());
        std::swap(*velocity, BodyAccess::sVelocityAccess());
        std::swap(*activate, sOverrideAllowActivation);
        std::swap(*deactivate, sOverrideAllowDeactivation);
    }"#,
            ),
        ],
    ),
    // Capacity errors have a public return value. Deliver it even in assertion builds.
    (
        "PhysicsSystem",
        &[(
            r#"JPH_ASSERT(errors == EPhysicsUpdateError::None, "An error occurred during the physics update, see EPhysicsUpdateError for more information");"#,
            "",
        )],
    ),
    // Meshes, planes, height fields and soft bodies that move can meet each other. Let them pass
    // through, as they do without assertions.
    (
        "CollisionDispatch",
        &[(r#"JPH_ASSERT(false, "Unsupported shape pair");"#, "")],
    ),
    // Jolt gives a body whose moments of inertia are near zero those of a sphere with a radius of one
    // meter. A marble has such moments, so keep all that have a finite inverse.
    (
        "MotionProperties",
        &[("!diagonal.IsNearZero()", "diagonal.ReduceMin() >= FLT_MIN")],
    ),
    // Each layer needs a root even when empty. Old and new trees can coexist,
    // and removals leave nodes until maintenance. Only the page table is eager.
    (
        "BroadPhaseQuadTree",
        &[(
            "mAllocator.Init(2 * num_leaves_plus_internal_nodes, 256);",
            "mAllocator.Init(2 * num_leaves_plus_internal_nodes + 2 * (mMaxBodies + mNumLayers), 256);",
        )],
    ),
    // Midpoint splits can peel off just two bodies per level. Grow the same
    // local stacks Jolt uses for queries before taking references into them.
    (
        "QuadTree",
        &[
            (
                "StackEntry stack[cStackSize / 4];",
                r#"Array<StackEntry, STLLocalAllocator<StackEntry, cStackSize / 4>> stack;
    stack.resize(cStackSize / 4);"#,
            ),
            (
                "StackEntry &cur_stack = stack[top];",
                r#"if (top + 1 == int(stack.size()))
            stack.resize(2 * stack.size());
        StackEntry &cur_stack = stack[top];"#,
            ),
            (
                "JPH_ASSERT(top < cStackSize / 4);",
                "JPH_ASSERT(top < int(stack.size()));",
            ),
            (
                "NodeID node_stack[cStackSize];",
                r#"Array<NodeID, STLLocalAllocator<NodeID, cStackSize>> node_stack;
    node_stack.resize(cStackSize);"#,
            ),
            (
                "JPH_ASSERT(top < cStackSize);",
                "if (top == int(node_stack.size())) node_stack.resize(2 * node_stack.size());",
            ),
        ],
    ),
    // A failed attribute read destroys its object. Stop before resolving queued
    // links into that object. Unknown classes are skipped without setting rtti.
    (
        "ObjectStreamIn",
        &[
            ("const RTTI *rtti;", "const RTTI *rtti = nullptr;"),
            (
                "void *object = ReadObject(rtti);",
                r#"void *object = ReadObject(rtti);
            if (!object && rtti)
            {
                continue_reading = false;
                break;
            }"#,
            ),
        ],
    ),
    // LFHMAllocator checks for exhaustion before reserving a block with fetch_add.
    // Leave room for all workers to pass the check without wrapping the 32-bit offset.
    (
        "ContactConstraintManager",
        &[(
            "inCachedManifoldsSize, uint64(~uint(0))",
            "inCachedManifoldsSize, uint64(~uint(0)) - uint64(cAllocatorBlockSize) * PhysicsUpdateContext::cMaxConcurrency",
        )],
    ),
    // Compound queries can queue four children per node. Saved trees bypass the
    // builder, so grow both traversal stacks even when loading an existing tree.
    (
        "StaticCompoundShape",
        &[
            (
                "JPH_NAMESPACE_BEGIN",
                r#"#include <Jolt/Core/STLLocalAllocator.h>

JPH_NAMESPACE_BEGIN

template <class T, int N>
struct CompoundTraversalStack : Array<T, STLLocalAllocator<T, N>>
{
    CompoundTraversalStack() { this->resize(N); }

    T *FourAt(int top)
    {
        if (size_t(top) + 4 > this->size())
            this->resize(2 * this->size());
        return this->data() + top;
    }
};"#,
            ),
            (
                "uint32 node_stack[cStackSize];",
                "CompoundTraversalStack<uint32, cStackSize> node_stack;",
            ),
            (
                "JPH_ASSERT(top + 4 < cStackSize);",
                "uint32 *children = node_stack.FourAt(top);",
            ),
            (
                "properties.StoreInt4(&node_stack[top]);",
                "properties.StoreInt4(children);",
            ),
            (
                "float\t\t\t\tmDistanceStack[cStackSize];",
                "CompoundTraversalStack<float, cStackSize> mDistanceStack;",
            ),
            (
                "&mDistanceStack[inStackTop]",
                "mDistanceStack.FourAt(inStackTop)",
            ),
        ],
    ),
];

/// Replaces the sources with their changed copies.
pub(crate) fn adjust(sources: &mut [PathBuf], out: &Path) {
    for (name, replacements) in ADJUSTMENTS {
        let mut matches = sources
            .iter_mut()
            .filter(|path| path.file_stem().is_some_and(|stem| stem == *name));
        let (Some(path), None) = (matches.next(), matches.next()) else {
            panic!("Expected one Jolt source named {name}.cpp");
        };
        let mut text = fs::read_to_string(&*path).unwrap();
        for (before, after) in *replacements {
            // A new Jolt version may no longer need the change, or need another one.
            assert!(
                text.contains(before),
                "Review {name}.cpp against the selected Jolt version: {before}"
            );
            text = text.replace(before, after);
        }
        *path = out.join(name).with_extension("cpp");
        fs::write(path, text).unwrap();
    }
}
