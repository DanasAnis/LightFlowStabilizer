#include "GpuWarperVulkan.h"

#include <opencv2/core.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <vector>

#if defined(__linux__) && defined(LFSTAB_HAS_VULKAN)
#define VK_NO_PROTOTYPES 1
#include <dlfcn.h>
#include <vulkan/vulkan.h>
#include "warp_frame_spv.h"
#endif

namespace lfstab {

#if defined(__linux__) && defined(LFSTAB_HAS_VULKAN)

struct GpuWarperVulkan::Impl {
    std::mutex mtx;
    bool initAttempted{false};
    bool ready{false};
    std::string gpuName;

    void* vkLib{nullptr};

    // Dynamically resolved Vulkan function pointers
    PFN_vkGetInstanceProcAddr               vkGetInstanceProcAddr{nullptr};
    PFN_vkCreateInstance                    vkCreateInstance{nullptr};
    PFN_vkDestroyInstance                   vkDestroyInstance{nullptr};
    PFN_vkEnumeratePhysicalDevices          vkEnumeratePhysicalDevices{nullptr};
    PFN_vkGetPhysicalDeviceProperties       vkGetPhysicalDeviceProperties{nullptr};
    PFN_vkGetPhysicalDeviceQueueFamilyProperties vkGetPhysicalDeviceQueueFamilyProperties{nullptr};
    PFN_vkGetPhysicalDeviceMemoryProperties vkGetPhysicalDeviceMemoryProperties{nullptr};
    PFN_vkCreateDevice                      vkCreateDevice{nullptr};
    PFN_vkDestroyDevice                     vkDestroyDevice{nullptr};
    PFN_vkGetDeviceQueue                    vkGetDeviceQueue{nullptr};
    PFN_vkDeviceWaitIdle                    vkDeviceWaitIdle{nullptr};
    PFN_vkQueueSubmit                       vkQueueSubmit{nullptr};
    PFN_vkCreateFence                       vkCreateFence{nullptr};
    PFN_vkDestroyFence                      vkDestroyFence{nullptr};
    PFN_vkWaitForFences                     vkWaitForFences{nullptr};
    PFN_vkResetFences                       vkResetFences{nullptr};
    PFN_vkCreateCommandPool                 vkCreateCommandPool{nullptr};
    PFN_vkDestroyCommandPool                vkDestroyCommandPool{nullptr};
    PFN_vkAllocateCommandBuffers            vkAllocateCommandBuffers{nullptr};
    PFN_vkFreeCommandBuffers                vkFreeCommandBuffers{nullptr};
    PFN_vkBeginCommandBuffer                vkBeginCommandBuffer{nullptr};
    PFN_vkEndCommandBuffer                  vkEndCommandBuffer{nullptr};
    PFN_vkResetCommandBuffer                vkResetCommandBuffer{nullptr};
    PFN_vkCreateBuffer                      vkCreateBuffer{nullptr};
    PFN_vkDestroyBuffer                     vkDestroyBuffer{nullptr};
    PFN_vkGetBufferMemoryRequirements       vkGetBufferMemoryRequirements{nullptr};
    PFN_vkAllocateMemory                    vkAllocateMemory{nullptr};
    PFN_vkFreeMemory                        vkFreeMemory{nullptr};
    PFN_vkBindBufferMemory                  vkBindBufferMemory{nullptr};
    PFN_vkMapMemory                         vkMapMemory{nullptr};
    PFN_vkUnmapMemory                       vkUnmapMemory{nullptr};
    PFN_vkFlushMappedMemoryRanges           vkFlushMappedMemoryRanges{nullptr};
    PFN_vkInvalidateMappedMemoryRanges      vkInvalidateMappedMemoryRanges{nullptr};
    PFN_vkCreateDescriptorSetLayout         vkCreateDescriptorSetLayout{nullptr};
    PFN_vkDestroyDescriptorSetLayout        vkDestroyDescriptorSetLayout{nullptr};
    PFN_vkCreatePipelineLayout              vkCreatePipelineLayout{nullptr};
    PFN_vkDestroyPipelineLayout             vkDestroyPipelineLayout{nullptr};
    PFN_vkCreateShaderModule                vkCreateShaderModule{nullptr};
    PFN_vkDestroyShaderModule               vkDestroyShaderModule{nullptr};
    PFN_vkCreateComputePipelines            vkCreateComputePipelines{nullptr};
    PFN_vkDestroyPipeline                   vkDestroyPipeline{nullptr};
    PFN_vkCreateDescriptorPool              vkCreateDescriptorPool{nullptr};
    PFN_vkDestroyDescriptorPool             vkDestroyDescriptorPool{nullptr};
    PFN_vkAllocateDescriptorSets            vkAllocateDescriptorSets{nullptr};
    PFN_vkUpdateDescriptorSets              vkUpdateDescriptorSets{nullptr};
    PFN_vkCmdBindPipeline                   vkCmdBindPipeline{nullptr};
    PFN_vkCmdBindDescriptorSets             vkCmdBindDescriptorSets{nullptr};
    PFN_vkCmdPushConstants                  vkCmdPushConstants{nullptr};
    PFN_vkCmdDispatch                       vkCmdDispatch{nullptr};
    PFN_vkCmdCopyBuffer                     vkCmdCopyBuffer{nullptr};
    PFN_vkCmdPipelineBarrier                vkCmdPipelineBarrier{nullptr};

    VkInstance              instance{VK_NULL_HANDLE};
    VkPhysicalDevice        physDev{VK_NULL_HANDLE};
    VkDevice                device{VK_NULL_HANDLE};
    VkQueue                 queue{VK_NULL_HANDLE};
    uint32_t                queueFamily{0};
    VkCommandPool           cmdPool{VK_NULL_HANDLE};
    VkCommandBuffer         cmdBuf{VK_NULL_HANDLE};
    VkFence                 fence{VK_NULL_HANDLE};
    VkDescriptorSetLayout   descLayout{VK_NULL_HANDLE};
    VkPipelineLayout        pipeLayout{VK_NULL_HANDLE};
    VkShaderModule          shaderMod{VK_NULL_HANDLE};
    VkPipeline              pipeline{VK_NULL_HANDLE};
    VkDescriptorPool        descPool{VK_NULL_HANDLE};
    VkDescriptorSet         descSet{VK_NULL_HANDLE};
    VkPhysicalDeviceMemoryProperties memProps{};
    VkDeviceSize            nonCoherentAtomSize{64};

    struct BufferAlloc {
        VkBuffer       buf{VK_NULL_HANDLE};
        VkDeviceMemory mem{VK_NULL_HANDLE};
        void*          mapped{nullptr};
        VkDeviceSize   capacity{0};
        VkDeviceSize   allocSize{0};
        bool           coherent{true};
    };

    BufferAlloc srcStaging;
    BufferAlloc dstStaging;
    BufferAlloc srcDevice;
    BufferAlloc dstDevice;
    bool useDirectHostBuffers{false}; // True on unified memory iGPU with DEVICE_LOCAL|HOST_VISIBLE|HOST_CACHED

    struct PushConstants {
        int32_t srcW;
        int32_t srcH;
        int32_t dstW;
        int32_t dstH;
        int32_t bitDepth;
        int32_t quality;
        int32_t edgeFill;
        int32_t clampNegRgb;
        float   splitWipe;
        float   h00, h01, h02;
        float   h10, h11, h12;
        float   h20, h21, h22;
    };

    ~Impl() { cleanup(); }

    template <typename Fn>
    bool loadInstFn(const char* name, Fn& fn) {
        fn = reinterpret_cast<Fn>(vkGetInstanceProcAddr(instance, name));
        return fn != nullptr;
    }

    uint32_t findMemoryType(uint32_t typeBits, VkMemoryPropertyFlags required,
                            VkMemoryPropertyFlags preferred, bool* outCoherent = nullptr) const {
        uint32_t fallback = UINT32_MAX;
        for (uint32_t i = 0; i < memProps.memoryTypeCount; ++i) {
            if (!(typeBits & (1u << i))) continue;
            VkMemoryPropertyFlags flags = memProps.memoryTypes[i].propertyFlags;
            if ((flags & required) == required) {
                if ((flags & preferred) == preferred) {
                    if (outCoherent) *outCoherent = (flags & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT) != 0;
                    return i;
                }
                if (fallback == UINT32_MAX) {
                    fallback = i;
                }
            }
        }
        if (fallback != UINT32_MAX && outCoherent) {
            *outCoherent = (memProps.memoryTypes[fallback].propertyFlags & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT) != 0;
        }
        return fallback;
    }

    void destroyBuffer(BufferAlloc& b) {
        if (device == VK_NULL_HANDLE) return;
        if (b.mapped && b.mem != VK_NULL_HANDLE) {
            vkUnmapMemory(device, b.mem);
            b.mapped = nullptr;
        }
        if (b.buf != VK_NULL_HANDLE) {
            vkDestroyBuffer(device, b.buf, nullptr);
            b.buf = VK_NULL_HANDLE;
        }
        if (b.mem != VK_NULL_HANDLE) {
            vkFreeMemory(device, b.mem, nullptr);
            b.mem = VK_NULL_HANDLE;
        }
        b.capacity = 0;
        b.allocSize = 0;
    }

    bool ensureBuffer(BufferAlloc& b, VkDeviceSize needed, VkBufferUsageFlags usage,
                      VkMemoryPropertyFlags reqMem, VkMemoryPropertyFlags prefMem, bool mapHost) {
        if (b.buf != VK_NULL_HANDLE && b.capacity >= needed && (!mapHost || b.mapped != nullptr)) {
            return true;
        }
        destroyBuffer(b);

        VkBufferCreateInfo bi{};
        bi.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
        bi.size = needed;
        bi.usage = usage;
        bi.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        if (vkCreateBuffer(device, &bi, nullptr, &b.buf) != VK_SUCCESS) return false;

        VkMemoryRequirements reqs{};
        vkGetBufferMemoryRequirements(device, b.buf, &reqs);

        bool coherent = true;
        uint32_t memIdx = findMemoryType(reqs.memoryTypeBits, reqMem, prefMem, &coherent);
        if (memIdx == UINT32_MAX) {
            destroyBuffer(b);
            return false;
        }

        VkMemoryAllocateInfo ai{};
        ai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
        ai.allocationSize = reqs.size;
        ai.memoryTypeIndex = memIdx;
        if (vkAllocateMemory(device, &ai, nullptr, &b.mem) != VK_SUCCESS) {
            destroyBuffer(b);
            return false;
        }
        if (vkBindBufferMemory(device, b.buf, b.mem, 0) != VK_SUCCESS) {
            destroyBuffer(b);
            return false;
        }
        if (mapHost) {
            if (vkMapMemory(device, b.mem, 0, reqs.size, 0, &b.mapped) != VK_SUCCESS) {
                destroyBuffer(b);
                return false;
            }
        }
        b.capacity = needed;
        b.allocSize = reqs.size;
        b.coherent = coherent;
        return true;
    }

    bool initLocked() {
        if (initAttempted) return ready;
        initAttempted = true;

        vkLib = dlopen("libvulkan.so.1", RTLD_NOW | RTLD_LOCAL);
        if (!vkLib) vkLib = dlopen("libvulkan.so", RTLD_NOW | RTLD_LOCAL);
        if (!vkLib) return false;

        vkGetInstanceProcAddr = reinterpret_cast<PFN_vkGetInstanceProcAddr>(
            dlsym(vkLib, "vkGetInstanceProcAddr"));
        if (!vkGetInstanceProcAddr) return false;

        vkCreateInstance = reinterpret_cast<PFN_vkCreateInstance>(
            vkGetInstanceProcAddr(nullptr, "vkCreateInstance"));
        if (!vkCreateInstance) return false;

        VkApplicationInfo appInfo{};
        appInfo.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
        appInfo.pApplicationName = "LightFlowStabilizer";
        appInfo.applicationVersion = VK_MAKE_VERSION(1, 1, 0);
        appInfo.pEngineName = "LightFlow";
        appInfo.engineVersion = VK_MAKE_VERSION(1, 0, 0);
        appInfo.apiVersion = VK_API_VERSION_1_1;

        VkInstanceCreateInfo ici{};
        ici.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
        ici.pApplicationInfo = &appInfo;

        if (vkCreateInstance(&ici, nullptr, &instance) != VK_SUCCESS) {
            cleanup();
            return false;
        }

        bool fnsOk =
            loadInstFn("vkDestroyInstance", vkDestroyInstance) &&
            loadInstFn("vkEnumeratePhysicalDevices", vkEnumeratePhysicalDevices) &&
            loadInstFn("vkGetPhysicalDeviceProperties", vkGetPhysicalDeviceProperties) &&
            loadInstFn("vkGetPhysicalDeviceQueueFamilyProperties", vkGetPhysicalDeviceQueueFamilyProperties) &&
            loadInstFn("vkGetPhysicalDeviceMemoryProperties", vkGetPhysicalDeviceMemoryProperties) &&
            loadInstFn("vkCreateDevice", vkCreateDevice) &&
            loadInstFn("vkDestroyDevice", vkDestroyDevice) &&
            loadInstFn("vkGetDeviceQueue", vkGetDeviceQueue) &&
            loadInstFn("vkDeviceWaitIdle", vkDeviceWaitIdle) &&
            loadInstFn("vkQueueSubmit", vkQueueSubmit) &&
            loadInstFn("vkCreateFence", vkCreateFence) &&
            loadInstFn("vkDestroyFence", vkDestroyFence) &&
            loadInstFn("vkWaitForFences", vkWaitForFences) &&
            loadInstFn("vkResetFences", vkResetFences) &&
            loadInstFn("vkCreateCommandPool", vkCreateCommandPool) &&
            loadInstFn("vkDestroyCommandPool", vkDestroyCommandPool) &&
            loadInstFn("vkAllocateCommandBuffers", vkAllocateCommandBuffers) &&
            loadInstFn("vkFreeCommandBuffers", vkFreeCommandBuffers) &&
            loadInstFn("vkBeginCommandBuffer", vkBeginCommandBuffer) &&
            loadInstFn("vkEndCommandBuffer", vkEndCommandBuffer) &&
            loadInstFn("vkResetCommandBuffer", vkResetCommandBuffer) &&
            loadInstFn("vkCreateBuffer", vkCreateBuffer) &&
            loadInstFn("vkDestroyBuffer", vkDestroyBuffer) &&
            loadInstFn("vkGetBufferMemoryRequirements", vkGetBufferMemoryRequirements) &&
            loadInstFn("vkAllocateMemory", vkAllocateMemory) &&
            loadInstFn("vkFreeMemory", vkFreeMemory) &&
            loadInstFn("vkBindBufferMemory", vkBindBufferMemory) &&
            loadInstFn("vkMapMemory", vkMapMemory) &&
            loadInstFn("vkUnmapMemory", vkUnmapMemory) &&
            loadInstFn("vkFlushMappedMemoryRanges", vkFlushMappedMemoryRanges) &&
            loadInstFn("vkInvalidateMappedMemoryRanges", vkInvalidateMappedMemoryRanges) &&
            loadInstFn("vkCreateDescriptorSetLayout", vkCreateDescriptorSetLayout) &&
            loadInstFn("vkDestroyDescriptorSetLayout", vkDestroyDescriptorSetLayout) &&
            loadInstFn("vkCreatePipelineLayout", vkCreatePipelineLayout) &&
            loadInstFn("vkDestroyPipelineLayout", vkDestroyPipelineLayout) &&
            loadInstFn("vkCreateShaderModule", vkCreateShaderModule) &&
            loadInstFn("vkDestroyShaderModule", vkDestroyShaderModule) &&
            loadInstFn("vkCreateComputePipelines", vkCreateComputePipelines) &&
            loadInstFn("vkDestroyPipeline", vkDestroyPipeline) &&
            loadInstFn("vkCreateDescriptorPool", vkCreateDescriptorPool) &&
            loadInstFn("vkDestroyDescriptorPool", vkDestroyDescriptorPool) &&
            loadInstFn("vkAllocateDescriptorSets", vkAllocateDescriptorSets) &&
            loadInstFn("vkUpdateDescriptorSets", vkUpdateDescriptorSets) &&
            loadInstFn("vkCmdBindPipeline", vkCmdBindPipeline) &&
            loadInstFn("vkCmdBindDescriptorSets", vkCmdBindDescriptorSets) &&
            loadInstFn("vkCmdPushConstants", vkCmdPushConstants) &&
            loadInstFn("vkCmdDispatch", vkCmdDispatch) &&
            loadInstFn("vkCmdCopyBuffer", vkCmdCopyBuffer) &&
            loadInstFn("vkCmdPipelineBarrier", vkCmdPipelineBarrier);

        if (!fnsOk) {
            cleanup();
            return false;
        }

        uint32_t gpuCount = 0;
        vkEnumeratePhysicalDevices(instance, &gpuCount, nullptr);
        if (gpuCount == 0) {
            cleanup();
            return false;
        }
        std::vector<VkPhysicalDevice> gpus(gpuCount);
        vkEnumeratePhysicalDevices(instance, &gpuCount, gpus.data());

        // Cross-vendor GPU selection: Discrete GPU (NVIDIA/AMD/Intel Arc) > Integrated GPU (AMD/Intel)
        // Explicitly skip software CPU renderers (llvmpipe)!
        int bestScore = -1;
        VkPhysicalDevice bestGpu = VK_NULL_HANDLE;
        uint32_t bestQueue = 0;
        std::string bestName;
        VkDeviceSize bestAtom = 64;

        for (VkPhysicalDevice gpu : gpus) {
            VkPhysicalDeviceProperties props{};
            vkGetPhysicalDeviceProperties(gpu, &props);
            if (props.deviceType == VK_PHYSICAL_DEVICE_TYPE_CPU) {
                continue; // Never pick llvmpipe
            }

            uint32_t qCount = 0;
            vkGetPhysicalDeviceQueueFamilyProperties(gpu, &qCount, nullptr);
            std::vector<VkQueueFamilyProperties> qProps(qCount);
            vkGetPhysicalDeviceQueueFamilyProperties(gpu, &qCount, qProps.data());

            uint32_t computeQ = UINT32_MAX;
            for (uint32_t i = 0; i < qCount; ++i) {
                if (qProps[i].queueFlags & VK_QUEUE_COMPUTE_BIT) {
                    computeQ = i;
                    // Prefer dedicated compute queue if available
                    if (!(qProps[i].queueFlags & VK_QUEUE_GRAPHICS_BIT)) break;
                }
            }
            if (computeQ == UINT32_MAX) continue;

            int score = 0;
            if (props.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) score = 1000;
            else if (props.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU) score = 500;
            else if (props.deviceType == VK_PHYSICAL_DEVICE_TYPE_VIRTUAL_GPU) score = 200;
            else score = 100;

            if (score > bestScore) {
                bestScore = score;
                bestGpu = gpu;
                bestQueue = computeQ;
                bestName = props.deviceName;
                bestAtom = std::max<VkDeviceSize>(1, props.limits.nonCoherentAtomSize);
            }
        }

        if (bestGpu == VK_NULL_HANDLE) {
            cleanup();
            return false;
        }

        physDev = bestGpu;
        queueFamily = bestQueue;
        gpuName = bestName;
        nonCoherentAtomSize = bestAtom;
        vkGetPhysicalDeviceMemoryProperties(physDev, &memProps);

        // Check if unified memory GPU exposes a DEVICE_LOCAL + HOST_VISIBLE + HOST_CACHED heap
        // (avoids redundant copy buffers on AMD/Intel integrated GPUs!)
        VkPhysicalDeviceProperties chosenProps{};
        vkGetPhysicalDeviceProperties(physDev, &chosenProps);
        if (chosenProps.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU) {
            for (uint32_t i = 0; i < memProps.memoryTypeCount; ++i) {
                VkMemoryPropertyFlags f = memProps.memoryTypes[i].propertyFlags;
                if ((f & (VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT |
                          VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                          VK_MEMORY_PROPERTY_HOST_CACHED_BIT)) ==
                    (VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT |
                     VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                     VK_MEMORY_PROPERTY_HOST_CACHED_BIT)) {
                    useDirectHostBuffers = true;
                    break;
                }
            }
        }

        float prio = 1.0f;
        VkDeviceQueueCreateInfo qci{};
        qci.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
        qci.queueFamilyIndex = queueFamily;
        qci.queueCount = 1;
        qci.pQueuePriorities = &prio;

        VkDeviceCreateInfo dci{};
        dci.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
        dci.queueCreateInfoCount = 1;
        dci.pQueueCreateInfos = &qci;

        if (vkCreateDevice(physDev, &dci, nullptr, &device) != VK_SUCCESS) {
            cleanup();
            return false;
        }
        vkGetDeviceQueue(device, queueFamily, 0, &queue);

        VkCommandPoolCreateInfo cpci{};
        cpci.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
        cpci.queueFamilyIndex = queueFamily;
        cpci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
        if (vkCreateCommandPool(device, &cpci, nullptr, &cmdPool) != VK_SUCCESS) {
            cleanup();
            return false;
        }

        VkCommandBufferAllocateInfo cbai{};
        cbai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
        cbai.commandPool = cmdPool;
        cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        cbai.commandBufferCount = 1;
        if (vkAllocateCommandBuffers(device, &cbai, &cmdBuf) != VK_SUCCESS) {
            cleanup();
            return false;
        }

        VkFenceCreateInfo fci{};
        fci.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
        if (vkCreateFence(device, &fci, nullptr, &fence) != VK_SUCCESS) {
            cleanup();
            return false;
        }

        VkDescriptorSetLayoutBinding bindings[2]{};
        bindings[0].binding = 0;
        bindings[0].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        bindings[0].descriptorCount = 1;
        bindings[0].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        bindings[1].binding = 1;
        bindings[1].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        bindings[1].descriptorCount = 1;
        bindings[1].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;

        VkDescriptorSetLayoutCreateInfo dslci{};
        dslci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
        dslci.bindingCount = 2;
        dslci.pBindings = bindings;
        if (vkCreateDescriptorSetLayout(device, &dslci, nullptr, &descLayout) != VK_SUCCESS) {
            cleanup();
            return false;
        }

        VkPushConstantRange pcr{};
        pcr.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        pcr.offset = 0;
        pcr.size = sizeof(PushConstants);

        VkPipelineLayoutCreateInfo plci{};
        plci.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
        plci.setLayoutCount = 1;
        plci.pSetLayouts = &descLayout;
        plci.pushConstantRangeCount = 1;
        plci.pPushConstantRanges = &pcr;
        if (vkCreatePipelineLayout(device, &plci, nullptr, &pipeLayout) != VK_SUCCESS) {
            cleanup();
            return false;
        }

        VkShaderModuleCreateInfo smci{};
        smci.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
        smci.codeSize = sizeof(kWarpFrameSpv);
        smci.pCode = kWarpFrameSpv;
        if (vkCreateShaderModule(device, &smci, nullptr, &shaderMod) != VK_SUCCESS) {
            cleanup();
            return false;
        }

        VkComputePipelineCreateInfo pipeCi{};
        pipeCi.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
        pipeCi.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        pipeCi.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
        pipeCi.stage.module = shaderMod;
        pipeCi.stage.pName = "main";
        pipeCi.layout = pipeLayout;
        if (vkCreateComputePipelines(device, VK_NULL_HANDLE, 1, &pipeCi, nullptr, &pipeline) != VK_SUCCESS) {
            cleanup();
            return false;
        }

        VkDescriptorPoolSize poolSize{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 2};
        VkDescriptorPoolCreateInfo dpci{};
        dpci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
        dpci.maxSets = 1;
        dpci.poolSizeCount = 1;
        dpci.pPoolSizes = &poolSize;
        if (vkCreateDescriptorPool(device, &dpci, nullptr, &descPool) != VK_SUCCESS) {
            cleanup();
            return false;
        }

        VkDescriptorSetAllocateInfo dsai{};
        dsai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
        dsai.descriptorPool = descPool;
        dsai.descriptorSetCount = 1;
        dsai.pSetLayouts = &descLayout;
        if (vkAllocateDescriptorSets(device, &dsai, &descSet) != VK_SUCCESS) {
            cleanup();
            return false;
        }

        ready = true;
        return true;
    }

    bool warpLocked(const cv::Mat& srcMat, cv::Mat& dstMat, int bitDepth,
                    const cv::Matx33d& invH_px, const WarpRenderOptions& opts, bool clampNegRgb) {
        if (!initLocked()) return false;

        const int srcW = srcMat.cols;
        const int srcH = srcMat.rows;
        const int dstW = dstMat.cols;
        const int dstH = dstMat.rows;
        if (srcW <= 0 || srcH <= 0 || dstW <= 0 || dstH <= 0) return false;

        const size_t pixBytes = (bitDepth == 32) ? 16 : (bitDepth == 16 ? 8 : 4);
        const size_t srcRowBytes = static_cast<size_t>(srcW) * pixBytes;
        const size_t dstRowBytes = static_cast<size_t>(dstW) * pixBytes;
        const VkDeviceSize srcBytes = static_cast<VkDeviceSize>(srcH) * srcRowBytes;
        const VkDeviceSize dstBytes = static_cast<VkDeviceSize>(dstH) * dstRowBytes;

        const VkDeviceSize prevSrcCap = srcStaging.capacity;
        const VkDeviceSize prevDstCap = dstStaging.capacity;

        if (useDirectHostBuffers) {
            const VkMemoryPropertyFlags req = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT;
            const VkMemoryPropertyFlags pref = req | VK_MEMORY_PROPERTY_HOST_CACHED_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
            if (!ensureBuffer(srcStaging, srcBytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, req, pref, true) ||
                !ensureBuffer(dstStaging, dstBytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, req, pref, true)) {
                return false;
            }
        } else {
            if (!ensureBuffer(srcStaging, srcBytes, VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                              VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT,
                              VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, true) ||
                !ensureBuffer(dstStaging, dstBytes, VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                              VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT,
                              VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_CACHED_BIT, true) ||
                !ensureBuffer(srcDevice, srcBytes,
                              VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                              VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, false) ||
                !ensureBuffer(dstDevice, dstBytes,
                              VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                              VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, false)) {
                return false;
            }
        }
        const bool buffersReallocated = (srcStaging.capacity != prevSrcCap || dstStaging.capacity != prevDstCap);

        // Parallel copy src -> staging
        uint8_t* dstMappedSrc = static_cast<uint8_t*>(srcStaging.mapped);
        if (srcMat.isContinuous() && srcMat.step[0] == srcRowBytes) {
            const int chunks = std::min(16, std::max(1, srcH / 64));
            cv::parallel_for_(cv::Range(0, chunks), [&](const cv::Range& r) {
                for (int c = r.start; c < r.end; ++c) {
                    const int y0 = (c * srcH) / chunks;
                    const int y1 = ((c + 1) * srcH) / chunks;
                    const size_t off = static_cast<size_t>(y0) * srcRowBytes;
                    const size_t len = static_cast<size_t>(y1 - y0) * srcRowBytes;
                    std::memcpy(dstMappedSrc + off, srcMat.data + off, len);
                }
            });
        } else {
            cv::parallel_for_(cv::Range(0, srcH), [&](const cv::Range& r) {
                for (int y = r.start; y < r.end; ++y) {
                    std::memcpy(dstMappedSrc + static_cast<size_t>(y) * srcRowBytes, srcMat.ptr<uint8_t>(y), srcRowBytes);
                }
            });
        }

        if (!srcStaging.coherent) {
            VkMappedMemoryRange mr{};
            mr.sType = VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE;
            mr.memory = srcStaging.mem;
            mr.offset = 0;
            mr.size = VK_WHOLE_SIZE;
            vkFlushMappedMemoryRanges(device, 1, &mr);
        }

        // Bind compute buffers
        VkBuffer computeSrc = useDirectHostBuffers ? srcStaging.buf : srcDevice.buf;
        VkBuffer computeDst = useDirectHostBuffers ? dstStaging.buf : dstDevice.buf;
        if (buffersReallocated || prevSrcCap == 0) {
            VkDescriptorBufferInfo sInfo{computeSrc, 0, VK_WHOLE_SIZE};
            VkDescriptorBufferInfo dInfo{computeDst, 0, VK_WHOLE_SIZE};
            VkWriteDescriptorSet writes[2]{};
            writes[0].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            writes[0].dstSet = descSet;
            writes[0].dstBinding = 0;
            writes[0].descriptorCount = 1;
            writes[0].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            writes[0].pBufferInfo = &sInfo;
            writes[1].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            writes[1].dstSet = descSet;
            writes[1].dstBinding = 1;
            writes[1].descriptorCount = 1;
            writes[1].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            writes[1].pBufferInfo = &dInfo;
            vkUpdateDescriptorSets(device, 2, writes, 0, nullptr);
        }

        PushConstants pc{};
        pc.srcW = srcW;
        pc.srcH = srcH;
        pc.dstW = dstW;
        pc.dstH = dstH;
        pc.bitDepth = bitDepth;
        pc.quality = static_cast<int32_t>(opts.quality);
        pc.edgeFill = static_cast<int32_t>(opts.edgeFill);
        pc.clampNegRgb = clampNegRgb ? 1 : 0;
        pc.splitWipe = static_cast<float>(opts.splitWipe);
        pc.h00 = static_cast<float>(invH_px(0, 0)); pc.h01 = static_cast<float>(invH_px(0, 1)); pc.h02 = static_cast<float>(invH_px(0, 2));
        pc.h10 = static_cast<float>(invH_px(1, 0)); pc.h11 = static_cast<float>(invH_px(1, 1)); pc.h12 = static_cast<float>(invH_px(1, 2));
        pc.h20 = static_cast<float>(invH_px(2, 0)); pc.h21 = static_cast<float>(invH_px(2, 1)); pc.h22 = static_cast<float>(invH_px(2, 2));

        vkResetFences(device, 1, &fence);
        vkResetCommandBuffer(cmdBuf, 0);

        VkCommandBufferBeginInfo cbi{};
        cbi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        cbi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        if (vkBeginCommandBuffer(cmdBuf, &cbi) != VK_SUCCESS) return false;

        if (!useDirectHostBuffers) {
            VkBufferCopy copyUp{0, 0, srcBytes};
            vkCmdCopyBuffer(cmdBuf, srcStaging.buf, srcDevice.buf, 1, &copyUp);

            VkBufferMemoryBarrier bUp{};
            bUp.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
            bUp.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
            bUp.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
            bUp.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            bUp.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            bUp.buffer = srcDevice.buf;
            bUp.offset = 0;
            bUp.size = srcBytes;
            vkCmdPipelineBarrier(cmdBuf, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                 0, 0, nullptr, 1, &bUp, 0, nullptr);
        }

        vkCmdBindPipeline(cmdBuf, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
        vkCmdBindDescriptorSets(cmdBuf, VK_PIPELINE_BIND_POINT_COMPUTE, pipeLayout, 0, 1, &descSet, 0, nullptr);
        vkCmdPushConstants(cmdBuf, pipeLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
        vkCmdDispatch(cmdBuf, (static_cast<uint32_t>(dstW) + 15u) / 16u, (static_cast<uint32_t>(dstH) + 15u) / 16u, 1u);

        if (!useDirectHostBuffers) {
            VkBufferMemoryBarrier bDown{};
            bDown.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
            bDown.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
            bDown.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
            bDown.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            bDown.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            bDown.buffer = dstDevice.buf;
            bDown.offset = 0;
            bDown.size = dstBytes;
            vkCmdPipelineBarrier(cmdBuf, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                 0, 0, nullptr, 1, &bDown, 0, nullptr);

            VkBufferCopy copyDown{0, 0, dstBytes};
            vkCmdCopyBuffer(cmdBuf, dstDevice.buf, dstStaging.buf, 1, &copyDown);
        }

        if (vkEndCommandBuffer(cmdBuf) != VK_SUCCESS) return false;

        VkSubmitInfo si{};
        si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        si.commandBufferCount = 1;
        si.pCommandBuffers = &cmdBuf;
        if (vkQueueSubmit(queue, 1, &si, fence) != VK_SUCCESS) return false;
        if (vkWaitForFences(device, 1, &fence, VK_TRUE, 5000000000ULL) != VK_SUCCESS) return false;

        if (!dstStaging.coherent) {
            VkMappedMemoryRange mr{};
            mr.sType = VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE;
            mr.memory = dstStaging.mem;
            mr.offset = 0;
            mr.size = VK_WHOLE_SIZE;
            vkInvalidateMappedMemoryRanges(device, 1, &mr);
        }

        // Parallel readback staging -> dstMat
        const uint8_t* srcMappedDst = static_cast<const uint8_t*>(dstStaging.mapped);
        if (dstMat.isContinuous() && dstMat.step[0] == dstRowBytes) {
            const int chunks = std::min(16, std::max(1, dstH / 64));
            cv::parallel_for_(cv::Range(0, chunks), [&](const cv::Range& r) {
                for (int c = r.start; c < r.end; ++c) {
                    const int y0 = (c * dstH) / chunks;
                    const int y1 = ((c + 1) * dstH) / chunks;
                    const size_t off = static_cast<size_t>(y0) * dstRowBytes;
                    const size_t len = static_cast<size_t>(y1 - y0) * dstRowBytes;
                    std::memcpy(dstMat.data + off, srcMappedDst + off, len);
                }
            });
        } else {
            cv::parallel_for_(cv::Range(0, dstH), [&](const cv::Range& r) {
                for (int y = r.start; y < r.end; ++y) {
                    std::memcpy(dstMat.ptr<uint8_t>(y), srcMappedDst + static_cast<size_t>(y) * dstRowBytes, dstRowBytes);
                }
            });
        }

        return true;
    }

    void cleanup() {
        ready = false;
        if (device != VK_NULL_HANDLE) {
            vkDeviceWaitIdle(device);
            destroyBuffer(srcStaging);
            destroyBuffer(dstStaging);
            destroyBuffer(srcDevice);
            destroyBuffer(dstDevice);
            if (descPool != VK_NULL_HANDLE)   vkDestroyDescriptorPool(device, descPool, nullptr);
            if (pipeline != VK_NULL_HANDLE)   vkDestroyPipeline(device, pipeline, nullptr);
            if (shaderMod != VK_NULL_HANDLE)  vkDestroyShaderModule(device, shaderMod, nullptr);
            if (pipeLayout != VK_NULL_HANDLE) vkDestroyPipelineLayout(device, pipeLayout, nullptr);
            if (descLayout != VK_NULL_HANDLE) vkDestroyDescriptorSetLayout(device, descLayout, nullptr);
            if (fence != VK_NULL_HANDLE)      vkDestroyFence(device, fence, nullptr);
            if (cmdBuf != VK_NULL_HANDLE && cmdPool != VK_NULL_HANDLE) {
                vkFreeCommandBuffers(device, cmdPool, 1, &cmdBuf);
            }
            if (cmdPool != VK_NULL_HANDLE)    vkDestroyCommandPool(device, cmdPool, nullptr);
            vkDestroyDevice(device, nullptr);
        }
        if (instance != VK_NULL_HANDLE) {
            vkDestroyInstance(instance, nullptr);
        }
        instance = VK_NULL_HANDLE;
        physDev = VK_NULL_HANDLE;
        device = VK_NULL_HANDLE;
        queue = VK_NULL_HANDLE;
        cmdPool = VK_NULL_HANDLE;
        cmdBuf = VK_NULL_HANDLE;
        fence = VK_NULL_HANDLE;
        descLayout = VK_NULL_HANDLE;
        pipeLayout = VK_NULL_HANDLE;
        shaderMod = VK_NULL_HANDLE;
        pipeline = VK_NULL_HANDLE;
        descPool = VK_NULL_HANDLE;
        descSet = VK_NULL_HANDLE;
        // Intentionally do NOT dlclose(vkLib): another plugin (e.g. WebGPU/Dawn) or the NLE host
        // may share the Vulkan ICD in the same process.
    }
};

#else

struct GpuWarperVulkan::Impl {
    std::mutex mtx;
    std::string gpuName;
    bool ready{false};
    bool initLocked() { return false; }
    bool warpLocked(const cv::Mat&, cv::Mat&, int, const cv::Matx33d&, const WarpRenderOptions&, bool) { return false; }
};

#endif

GpuWarperVulkan::GpuWarperVulkan() : impl_(std::make_unique<Impl>()) {}
GpuWarperVulkan::~GpuWarperVulkan() = default;

bool GpuWarperVulkan::init() {
    std::lock_guard<std::mutex> lk(impl_->mtx);
    return impl_->initLocked();
}

bool GpuWarperVulkan::warpFrame(const cv::Mat& srcMat,
                                cv::Mat& dstMat,
                                int bitDepth,
                                const cv::Matx33d& invH_px,
                                const WarpRenderOptions& opts,
                                bool clampNegRgb) {
    std::lock_guard<std::mutex> lk(impl_->mtx);
    return impl_->warpLocked(srcMat, dstMat, bitDepth, invH_px, opts, clampNegRgb);
}

std::string GpuWarperVulkan::deviceName() const {
    std::lock_guard<std::mutex> lk(impl_->mtx);
    return impl_->gpuName;
}

bool GpuWarperVulkan::isAvailable() const {
    std::lock_guard<std::mutex> lk(impl_->mtx);
    return impl_->ready;
}

GpuWarperVulkan& sharedVulkanWarper() {
    // Intentionally immortal singleton: avoids Vulkan/NVIDIA driver teardown deadlocks/crashes
    // when coexisting with WebGPU/Dawn or OpenGL plugins during NLE host shutdown/unload.
    static GpuWarperVulkan* instance = new GpuWarperVulkan();
    return *instance;
}

} // namespace lfstab
