# Compound queries can queue four children per node. Saved trees bypass the
# builder, so grow both traversal stacks even when loading an existing tree.
jolt_adjust_source(StaticCompoundShape
    "JPH_NAMESPACE_BEGIN"
    [=[#include <Jolt/Core/STLLocalAllocator.h>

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
};]=]
    "uint32 node_stack[cStackSize];"
    "CompoundTraversalStack<uint32, cStackSize> node_stack;"
    "JPH_ASSERT(top + 4 < cStackSize);"
    "uint32 *children = node_stack.FourAt(top);"
    "properties.StoreInt4(&node_stack[top]);"
    "properties.StoreInt4(children);"
    "float\t\t\t\tmDistanceStack[cStackSize];"
    "CompoundTraversalStack<float, cStackSize> mDistanceStack;"
    "&mDistanceStack[inStackTop]"
    "mDistanceStack.FourAt(inStackTop)")
