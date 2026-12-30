// vulkan.cpp - the functions of Vulkan's library that llama.cpp calls by name (vulkan.h); it asks these for all others.
#include "gpu/vulkan.h"

#include <dlfcn.h>
#include <vulkan/vulkan_core.h>

namespace {

void* library() {
    static void* const handle = dlopen("libvulkan.so.1", RTLD_NOW | RTLD_LOCAL);
    return handle;
}

template <class Function>
Function* find(const char* name) {
    void* const l = library();
    return l ? reinterpret_cast<Function*>(dlsym(l, name)) : nullptr;
}

}  // namespace

bool qwen4_amd::gpu::has_vulkan() { return library() != nullptr; }

VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL vkGetInstanceProcAddr(VkInstance instance, const char* name) {
    static auto* const f = find<decltype(vkGetInstanceProcAddr)>("vkGetInstanceProcAddr");
    return f ? f(instance, name) : nullptr;
}
VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL vkGetDeviceProcAddr(VkDevice device, const char* name) {
    static auto* const f = find<decltype(vkGetDeviceProcAddr)>("vkGetDeviceProcAddr");
    return f ? f(device, name) : nullptr;
}
// Nobody gets this far without the library: these two need what only it can have made.
VKAPI_ATTR void VKAPI_CALL vkGetPhysicalDeviceFeatures2(VkPhysicalDevice device, VkPhysicalDeviceFeatures2* features) {
    static auto* const f = find<decltype(vkGetPhysicalDeviceFeatures2)>("vkGetPhysicalDeviceFeatures2");
    f(device, features);
}
VKAPI_ATTR void VKAPI_CALL vkCmdCopyBuffer(VkCommandBuffer commands, VkBuffer from, VkBuffer to, uint32_t count, const VkBufferCopy* regions) {
    static auto* const f = find<decltype(vkCmdCopyBuffer)>("vkCmdCopyBuffer");
    f(commands, from, to, count, regions);
}
