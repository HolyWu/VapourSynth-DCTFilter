#include <array>
#include <charconv>
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <VSVulkan4.h>

#include "dctfilter.h"

using namespace std::string_literals;

namespace {

constexpr int groupSize = 64;
constexpr int errorSize = 1024;

// An invocation filters one block. A partial block at the right or bottom edge repeats the plane's last column or row, as the CPU path does.
constexpr std::string_view shaderBody = R"glsl(
layout(local_size_x = GROUP_SIZE) in;

#if BYTES == 1
#define PACK_T uvec2
#elif BYTES == 2
#define PACK_T uvec4
#else
#define PACK_T vec4
#endif

layout(set = 0, binding = 0, std430) readonly buffer Src { PACK_T src[]; };
layout(set = 0, binding = 1, std430) writeonly buffer Dst { PACK_T dst[]; };

layout(push_constant, std430) uniform Push {
    int width;
    int height;
    uint stride;
} pc;

// Strides are multiples of 32 bytes, so a block row is vector aligned and fits in the row even when the block is partial.
void loadRow(uint index, out S1 samples[8]) {
#if BYTES == 1
    const uvec2 words = src[index / 8];
    [[unroll]] for (int i = 0; i < 8; i++)
        samples[i] = S1(bitfieldExtract(words[i / 4], 8 * (i % 4), 8));
#elif BYTES == 2
    const uvec4 words = src[index / 8];
    [[unroll]] for (int i = 0; i < 4; i++) {
#ifdef FLOAT_SAMPLES
        const V2 pair = UNPACK2(words[i]);
#else
        const V2 pair = V2(words[i] & 0xFFFFu, words[i] >> 16);
#endif
        samples[2 * i] = pair.x;
        samples[2 * i + 1] = pair.y;
    }
#else
    const vec4 low = src[index / 4];
    const vec4 high = src[index / 4 + 1];
    [[unroll]] for (int i = 0; i < 4; i++) {
        samples[i] = low[i];
        samples[i + 4] = high[i];
    }
#endif
}

#ifndef FLOAT_SAMPLES
uint quantize(S1 value) {
    return uint(clamp(int(value + 0.5), 0, PEAK));
}
#endif

void storeRow(uint index, V2 pairs[4]) {
#if BYTES == 1
    uvec2 words;
    [[unroll]] for (int i = 0; i < 2; i++)
        words[i] = quantize(pairs[2 * i].x) | quantize(pairs[2 * i].y) << 8 | quantize(pairs[2 * i + 1].x) << 16 | quantize(pairs[2 * i + 1].y) << 24;
    dst[index / 8] = words;
#elif BYTES == 2
    uvec4 words;
    [[unroll]] for (int i = 0; i < 4; i++) {
#ifdef FLOAT_SAMPLES
        words[i] = PACK2(pairs[i]);
#else
        words[i] = quantize(pairs[i].x) | quantize(pairs[i].y) << 16;
#endif
    }
    dst[index / 8] = words;
#else
    dst[index / 4] = vec4(pairs[0], pairs[1]);
    dst[index / 4 + 1] = vec4(pairs[2], pairs[3]);
#endif
}

void main() {
    const int x = int(gl_GlobalInvocationID.x) * 8;
    const int y = int(gl_WorkGroupID.y) * 8;
    if (x >= pc.width)
        return;
    const int columns = min(pc.width - x, 8);

    // The kernel is symmetric: multiplying by it from the right filters the rows, from the left the columns. A V2 holds two adjacent columns.
    V2 rowsFiltered[8][4];
    [[unroll]] for (int row = 0; row < 8; row++) {
        S1 samples[8];
        loadRow(min(y + row, pc.height - 1) * pc.stride + x, samples);
        if (columns < 8) {
            [[unroll]] for (int i = 1; i < 8; i++)
                samples[i] = i < columns ? samples[i] : samples[i - 1];
        }

        V2 sum[4] = V2[4](V2(0), V2(0), V2(0), V2(0));
        [[unroll]] for (int k = 0; k < 8; k++) {
            [[unroll]] for (int pair = 0; pair < 4; pair++)
                sum[pair] += samples[k] * V2(kernel[k * 8 + 2 * pair], kernel[k * 8 + 2 * pair + 1]);
        }
        rowsFiltered[row] = sum;
    }

    [[unroll]] for (int row = 0; row < 8; row++) {
        V2 sum[4] = V2[4](V2(0), V2(0), V2(0), V2(0));
        [[unroll]] for (int k = 0; k < 8; k++) {
            [[unroll]] for (int pair = 0; pair < 4; pair++)
                sum[pair] += kernel[row * 8 + k] * rowsFiltered[k][pair];
        }

        // A partial block also fills the row's padding.
        if (y + row < pc.height)
            storeRow((y + row) * pc.stride + x, sum);
    }
}
)glsl";

struct Push {
    std::int32_t width;
    std::int32_t height;
    std::uint32_t stride;
};

struct ShaderFree {
    const VSVULKANAPI* vkapi{};

    void operator()(VSGPUShader* shader) const noexcept { vkapi->freeGPUShader(shader); }
};

struct VulkanData {
    NodePtr node;
    std::vector<int> planes;
    const VSVULKANAPI* vkapi{};
    const VSVulkanFunctions* vk{};
    VkDevice device{};
    VkDescriptorSetLayout setLayout{};
    VkPipelineLayout pipelineLayout{};
    VkPipeline pipeline{};
    VkDeviceSize maxStorageBufferRange{};
    VSGPUExecPool* pool{};

    VulkanData() = default;
    VulkanData(const VulkanData&) = delete;
    VulkanData(VulkanData&&) = delete;
    VulkanData& operator=(const VulkanData&) = delete;
    VulkanData& operator=(VulkanData&&) = delete;

    ~VulkanData() {
        // Unless the pool drains, a dispatch may still use the pipeline, and freeing the pool could let the device go before it: leak both instead.
        std::array<char, errorSize> error{};
        if (pool && !vsGPUDrainSafeToDestroy(vkapi->gpuExecPoolWaitIdle(pool, error.data(), errorSize)))
            return;
        if (vk) {
            vk->vkDestroyPipeline(device, pipeline, nullptr);
            vk->vkDestroyPipelineLayout(device, pipelineLayout, nullptr);
            vk->vkDestroyDescriptorSetLayout(device, setLayout, nullptr);
        }
        if (pool)
            vkapi->freeGPUExecPool(pool);
    }
};

// The shortest decimal that reads back as the same float.
std::string glslFloat(float value) {
    std::array<char, 32> buffer{};
    const auto result = std::to_chars(buffer.data(), buffer.data() + buffer.size(), value);
    return {buffer.data(), result.ptr};
}

std::string shaderSource(const VSVideoFormat& format, const Block& kernel, bool halfMath) {
    std::string source = "#version 460\n#extension GL_EXT_control_flow_attributes : require\n";
    if (halfMath)
        source += "#extension GL_EXT_shader_explicit_arithmetic_types_float16 : require\n";

    source += "#define GROUP_SIZE " + std::to_string(groupSize) + "\n";
    source += "#define BYTES " + std::to_string(format.bytesPerSample) + "\n";

    if (format.sampleType == stInteger)
        source += "#define PEAK " + std::to_string((1 << format.bitsPerSample) - 1) + "\n";
    else
        source += "#define FLOAT_SAMPLES\n";
    source += halfMath ? "#define S1 float16_t\n#define V2 f16vec2\n#define UNPACK2 unpackFloat2x16\n#define PACK2 packFloat2x16\n"
                       : "#define S1 float\n#define V2 vec2\n#define UNPACK2 unpackHalf2x16\n#define PACK2 packHalf2x16\n";

    source += "const S1 kernel[] = S1[](";
    for (std::size_t i = 0; i < kernel.size(); i++)
        source += (i ? ", S1(" : "S1(") + glslFloat(kernel[i]) + ")";
    source += ");\n";

    source += shaderBody;
    return source;
}

bool supportsHalfMath(const VSVulkanFunctions& vk, VkPhysicalDevice physicalDevice) noexcept {
    VkPhysicalDeviceVulkan12Features features12{.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES};
    VkPhysicalDeviceFeatures2 features{.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, .pNext = &features12};
    vk.vkGetPhysicalDeviceFeatures2(physicalDevice, &features);
    return features12.shaderFloat16 == VK_TRUE;
}

constexpr std::uint32_t blocks(int samples) noexcept {
    return static_cast<std::uint32_t>((std::int64_t{samples} + blockSize - 1) / blockSize);
}

// A workgroup spans groupSize blocks of one block row.
constexpr std::uint32_t horizontalGroups(int planeWidth) noexcept {
    return (blocks(planeWidth) + groupSize - 1) / groupSize;
}

void recordPlane(const VulkanData& d, VkCommandBuffer cmd, const VSFrame* src, const VSFrame* dst, int plane, const VSAPI* vsapi) {
    VSVulkanPlaneInfo srcPlane{};
    VSVulkanPlaneInfo dstPlane{};
    d.vkapi->getGPUPlane(src, plane, &srcPlane);
    d.vkapi->getGPUPlane(dst, plane, &dstPlane);

    const std::array buffers{VkDescriptorBufferInfo{.buffer = srcPlane.buffer, .range = VK_WHOLE_SIZE},
                             VkDescriptorBufferInfo{.buffer = dstPlane.buffer, .range = VK_WHOLE_SIZE}};
    const auto write = [&buffers](std::uint32_t binding) {
        return VkWriteDescriptorSet{.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                                    .dstBinding = binding,
                                    .descriptorCount = 1,
                                    .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                                    .pBufferInfo = &buffers.at(binding)};
    };
    const std::array writes{write(0), write(1)};
    d.vk->vkCmdPushDescriptorSet(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, d.pipelineLayout, 0, static_cast<std::uint32_t>(writes.size()), writes.data());

    const Push push{.width = vsapi->getFrameWidth(src, plane),
                    .height = vsapi->getFrameHeight(src, plane),
                    .stride = static_cast<std::uint32_t>(vsapi->getStride(src, plane) / vsapi->getVideoFrameFormat(src)->bytesPerSample)};
    const VkPushConstantsInfo pushInfo{.sType = VK_STRUCTURE_TYPE_PUSH_CONSTANTS_INFO,
                                       .layout = d.pipelineLayout,
                                       .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
                                       .size = sizeof(push),
                                       .pValues = &push};
    d.vk->vkCmdPushConstants2(cmd, &pushInfo);

    d.vk->vkCmdDispatch(cmd, horizontalGroups(push.width), blocks(push.height), 1);
}

const VSFrame* VS_CC vulkanGetFrame(int n, int activationReason, void* instanceData, void**, VSFrameContext* frameCtx, VSCore* core,
                                    const VSAPI* vsapi) noexcept {
    const auto* d = static_cast<const VulkanData*>(instanceData);

    switch (activationReason) {
    case arInitial:
        vsapi->requestFrameFilter(n, d->node.get(), frameCtx);
        break;
    case arAllFramesReady: {
        const FramePtr src{vsapi->getFrameFilter(n, d->node.get(), frameCtx), VSFree{vsapi}};
        // Planes are bound whole.
        for (const int plane : d->planes) {
            const auto bytes = static_cast<VkDeviceSize>(vsapi->getStride(src.get(), plane)) * vsapi->getFrameHeight(src.get(), plane);
            if (bytes > d->maxStorageBufferRange) {
                vsapi->setFilterError("DCTFilter: a plane exceeds the device's maxStorageBufferRange", frameCtx);
                return nullptr;
            }
        }

        const VSVideoFormat* format = vsapi->getVideoFrameFormat(src.get());
        const int width = vsapi->getFrameWidth(src.get(), 0);
        const int height = vsapi->getFrameHeight(src.get(), 0);

        // Unfiltered planes are shared. newVideoFrame2 takes the residency from them, so a frame of only new planes needs newGPUVideoFrame.
        std::array planeSrc{src.get(), src.get(), src.get()};
        for (const int plane : d->planes)
            planeSrc.at(plane) = nullptr;
        constexpr std::array planeIndices{0, 1, 2};
        std::unique_ptr<VSFrame, VSFree> dst{std::ssize(d->planes) == format->numPlanes
                                                 ? d->vkapi->newGPUVideoFrame(format, width, height, src.get(), core)
                                                 : vsapi->newVideoFrame2(format, width, height, planeSrc.data(), planeIndices.data(), src.get(), core),
                                             VSFree{vsapi}};

        std::array<char, errorSize> error{};
        VSGPUExecContext* ctx = d->vkapi->gpuExecAcquire(d->pool, error.data(), errorSize);
        if (!ctx) {
            vsapi->setFilterError(("DCTFilter: "s + error.data()).c_str(), frameCtx);
            return nullptr;
        }

        d->vkapi->gpuExecReadsFrame(ctx, src.get());
        VkCommandBuffer cmd = d->vkapi->gpuExecCommandBuffer(ctx);
        d->vk->vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, d->pipeline);
        for (const int plane : d->planes) {
            d->vkapi->gpuExecWritesPlane(ctx, dst.get(), plane);
            recordPlane(*d, cmd, src.get(), dst.get(), plane, vsapi);
        }

        if (d->vkapi->gpuExecSubmit(ctx, nullptr, error.data(), errorSize)) {
            vsapi->setFilterError(("DCTFilter: "s + error.data()).c_str(), frameCtx);
            return nullptr;
        }

        return dst.release();
    }
    default:
        break;
    }

    return nullptr;
}

void VS_CC vulkanFree(void* instanceData, VSCore*, const VSAPI*) noexcept {
    delete static_cast<VulkanData*>(instanceData);
}

} // namespace

void createVulkanFilter(NodePtr node, const std::array<bool, 3>& process, const Block& kernel, VSMap* out, VSCore* core, const VSAPI* vsapi) {
    const VSVideoInfo* vi = vsapi->getVideoInfo(node.get());

    auto d = std::make_unique<VulkanData>();
    d->node = std::move(node);
    for (int plane = 0; plane < vi->format.numPlanes; plane++) {
        if (process.at(plane))
            d->planes.push_back(plane);
    }
    d->vkapi = vsapi->getVulkanAPI();

    std::array<char, errorSize> error{};
    VSVulkanCoreHandles handles{};
    if (d->vkapi->getVulkanHandles(core, &handles, error.data(), errorSize))
        throw std::runtime_error{error.data()};
    d->device = handles.device;
    d->vk = d->vkapi->getVulkanFunctions(core, error.data(), errorSize);
    if (!d->vk)
        throw std::runtime_error{error.data()};
    const VSVulkanFunctions& vk = *d->vk;

    VkPhysicalDeviceProperties2 properties{.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2};
    vk.vkGetPhysicalDeviceProperties2(handles.physicalDevice, &properties);
    const VkPhysicalDeviceLimits& limits = properties.properties.limits;
    d->maxStorageBufferRange = limits.maxStorageBufferRange;
    for (const int plane : d->planes) {
        if (horizontalGroups(vi->width >> (plane ? vi->format.subSamplingW : 0)) > limits.maxComputeWorkGroupCount[0])
            throw std::runtime_error{"the clip is too wide for the device's maxComputeWorkGroupCount"};
        if (blocks(vi->height >> (plane ? vi->format.subSamplingH : 0)) > limits.maxComputeWorkGroupCount[1])
            throw std::runtime_error{"the clip is too tall for the device's maxComputeWorkGroupCount"};
    }

    constexpr auto binding = [](std::uint32_t index) {
        return VkDescriptorSetLayoutBinding{
            .binding = index, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT};
    };
    const std::array bindings{binding(0), binding(1)};
    const VkDescriptorSetLayoutCreateInfo setInfo{.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
                                                  .flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT,
                                                  .bindingCount = static_cast<std::uint32_t>(bindings.size()),
                                                  .pBindings = bindings.data()};
    VkDescriptorSetLayout setLayout{};
    if (vk.vkCreateDescriptorSetLayout(d->device, &setInfo, nullptr, &setLayout) != VK_SUCCESS)
        throw std::runtime_error{"failed to create the descriptor set layout"};
    d->setLayout = setLayout;

    const VkPushConstantRange pushRange{.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT, .size = sizeof(Push)};
    const VkPipelineLayoutCreateInfo layoutInfo{.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
                                                .setLayoutCount = 1,
                                                .pSetLayouts = &d->setLayout,
                                                .pushConstantRangeCount = 1,
                                                .pPushConstantRanges = &pushRange};
    VkPipelineLayout pipelineLayout{};
    if (vk.vkCreatePipelineLayout(d->device, &layoutInfo, nullptr, &pipelineLayout) != VK_SUCCESS)
        throw std::runtime_error{"failed to create the pipeline layout"};
    d->pipelineLayout = pipelineLayout;

    const bool halfMath = vi->format.sampleType == stFloat && vi->format.bytesPerSample == 2 && supportsHalfMath(vk, handles.physicalDevice);
    const std::string source = shaderSource(vi->format, kernel, halfMath);
    const std::unique_ptr<VSGPUShader, ShaderFree> shader{d->vkapi->compileGPUShader(core, slGLSL, source.c_str(), error.data(), errorSize),
                                                          ShaderFree{d->vkapi}};
    if (!shader)
        throw std::runtime_error{error.data()};
    std::size_t codeSize{};
    const std::uint32_t* code = d->vkapi->getGPUShaderCode(shader.get(), &codeSize);

    const VkShaderModuleCreateInfo moduleInfo{.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, .codeSize = codeSize, .pCode = code};
    const VkComputePipelineCreateInfo pipelineInfo{.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
                                                   .stage = {.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
                                                             .pNext = &moduleInfo,
                                                             .stage = VK_SHADER_STAGE_COMPUTE_BIT,
                                                             .pName = "main"},
                                                   .layout = d->pipelineLayout};
    if (vk.vkCreateComputePipelines(d->device, VK_NULL_HANDLE, 1, &pipelineInfo, nullptr, &d->pipeline) != VK_SUCCESS)
        throw std::runtime_error{"failed to create the compute pipeline"};

    d->pool = d->vkapi->createGPUExecPool(core, vqCompute, error.data(), errorSize);
    if (!d->pool)
        throw std::runtime_error{error.data()};

    const std::array deps{VSFilterDependency{d->node.get(), rpStrictSpatial}};
    vsapi->createVideoFilterEx(
        out, "DCTFilter", vi, vulkanGetFrame, vulkanFree, fmParallel, ffGPUOutput, deps.data(), static_cast<int>(deps.size()), d.release(), core);
}
