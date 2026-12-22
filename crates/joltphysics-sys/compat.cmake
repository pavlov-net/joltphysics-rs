# Keep changes to the pinned native implementation in the build directory.
# Refuse a changed upstream implementation until the assumptions below are checked.
function(jolt_adjust_source name)
    get_target_property(sources Jolt SOURCES)
    set(matches "${sources}")
    list(FILTER matches INCLUDE REGEX "/${name}\\.cpp$")
    list(LENGTH matches count)
    if(NOT count EQUAL 1)
        message(FATAL_ERROR "Expected one Jolt source named ${name}.cpp")
    endif()
    set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${matches}")
    file(READ "${matches}" adjusted)
    set(i 1)
    while(i LESS ARGC)
        set(before "${ARGV${i}}")
        math(EXPR i "${i} + 1")
        set(after "${ARGV${i}}")
        math(EXPR i "${i} + 1")
        string(FIND "${adjusted}" "${before}" found)
        if(found EQUAL -1 OR i GREATER ARGC)
            message(FATAL_ERROR "Review ${name}.cpp against the selected Jolt version: ${before}")
        endif()
        string(REPLACE "${before}" "${after}" adjusted "${adjusted}")
    endwhile()
    set(path "${CMAKE_CURRENT_BINARY_DIR}/${name}.cpp")
    file(GENERATE OUTPUT "${path}" CONTENT "${adjusted}")
    list(REMOVE_ITEM sources "${matches}")
    set_property(TARGET Jolt PROPERTY SOURCES "${sources};${path}")
endfunction()

# TryGetBody reads mBodies.size() with just a per-body lock. Populate the
# free list up front so concurrent insertions never grow the array.
jolt_adjust_source(BodyManager "mBodies.reserve(inMaxBodies);" [=[
    mBodies.resize(inMaxBodies);
    for (uint32 index = inMaxBodies; index > 0; )
    {
        --index;
        mBodies[index] = reinterpret_cast<Body *>(mBodyIDFreeListStart);
        mBodyIDFreeListStart = (uintptr_t(index) << cFreedBodyIndexShift) | cIsFreedBody;
    }
]=]
    # A shape or sensor change queues an ID until the next active update.
    # Retire that entry before the slot and its sequence number can be reused.
    "mBodies[idx] = (Body *)mBodyIDFreeListStart;"
    [=[if (body->IsCollisionCacheInvalid())
    {
        lock_guard lock(mBodiesCacheInvalidMutex);
        auto it = std::find(mBodiesCacheInvalid.begin(), mBodiesCacheInvalid.end(), inBodyID);
        JPH_ASSERT(it != mBodiesCacheInvalid.end());
        *it = mBodiesCacheInvalid.back();
        mBodiesCacheInvalid.pop_back();
        body->ValidateContactCacheInternal();
    }
    mBodies[idx] = (Body *)mBodyIDFreeListStart;]=]
    # These two thread-local overrides are private to BodyManager.cpp.
    "static thread_local bool sOverrideAllowDeactivation = false;"
    [=[static thread_local bool sOverrideAllowDeactivation = false;

    extern "C" void jph_swap_contact_access(BodyAccess::EAccess *position, BodyAccess::EAccess *velocity, bool *activate, bool *deactivate) noexcept
    {
        std::swap(*position, BodyAccess::sPositionAccess());
        std::swap(*velocity, BodyAccess::sVelocityAccess());
        std::swap(*activate, sOverrideAllowActivation);
        std::swap(*deactivate, sOverrideAllowDeactivation);
    }]=])

# Capacity errors have a public return value. Deliver it even in assertion builds.
jolt_adjust_source(PhysicsSystem
    [=[JPH_ASSERT(errors == EPhysicsUpdateError::None, "An error occurred during the physics update, see EPhysicsUpdateError for more information");]=]
    "")

# Meshes, planes, height fields and soft bodies that move can meet each other. Let them pass
# through, as they do without assertions.
jolt_adjust_source(CollisionDispatch
    [=[JPH_ASSERT(false, "Unsupported shape pair");]=]
    "")

# Jolt gives a body whose moments of inertia are near zero those of a sphere with a radius of one
# meter. A marble has such moments, so keep all that have a finite inverse.
jolt_adjust_source(MotionProperties
    "!diagonal.IsNearZero()"
    "diagonal.ReduceMin() >= FLT_MIN")

# Each layer needs a root even when empty. Old and new trees can coexist,
# and removals leave nodes until maintenance. Only the page table is eager.
jolt_adjust_source(BroadPhaseQuadTree
    "mAllocator.Init(2 * num_leaves_plus_internal_nodes, 256);"
    "mAllocator.Init(2 * num_leaves_plus_internal_nodes + 2 * (mMaxBodies + mNumLayers), 256);")

# Midpoint splits can peel off just two bodies per level. Grow the same
# local stacks Jolt uses for queries before taking references into them.
jolt_adjust_source(QuadTree
    "StackEntry stack[cStackSize / 4];"
    [=[Array<StackEntry, STLLocalAllocator<StackEntry, cStackSize / 4>> stack;
    stack.resize(cStackSize / 4);]=]
    "StackEntry &cur_stack = stack[top];"
    [=[if (top + 1 == int(stack.size()))
            stack.resize(2 * stack.size());
        StackEntry &cur_stack = stack[top];]=]
    "JPH_ASSERT(top < cStackSize / 4);"
    "JPH_ASSERT(top < int(stack.size()));"
    "NodeID node_stack[cStackSize];"
    [=[Array<NodeID, STLLocalAllocator<NodeID, cStackSize>> node_stack;
    node_stack.resize(cStackSize);]=]
    "JPH_ASSERT(top < cStackSize);"
    "if (top == int(node_stack.size())) node_stack.resize(2 * node_stack.size());")

# A failed attribute read destroys its object. Stop before resolving queued
# links into that object. Unknown classes are skipped without setting rtti.
jolt_adjust_source(ObjectStreamIn
    "const RTTI *rtti;"
    "const RTTI *rtti = nullptr;"
    "void *object = ReadObject(rtti);"
    [=[void *object = ReadObject(rtti);
            if (!object && rtti)
            {
                continue_reading = false;
                break;
            }]=])

# LFHMAllocator checks for exhaustion before reserving a block with fetch_add.
# Leave room for all workers to pass the check without wrapping the 32-bit offset.
jolt_adjust_source(ContactConstraintManager
    "inCachedManifoldsSize, uint64(~uint(0))"
    "inCachedManifoldsSize, uint64(~uint(0)) - uint64(cAllocatorBlockSize) * PhysicsUpdateContext::cMaxConcurrency")

include(compound.cmake)
