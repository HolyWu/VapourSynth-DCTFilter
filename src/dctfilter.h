#ifndef DCTFILTER_DCTFILTER_H
#define DCTFILTER_DCTFILTER_H

#include <array>
#include <memory>

#include <VapourSynth4.h>

constexpr int blockSize = 8;
constexpr int blockArea = blockSize * blockSize;

using Block = std::array<float, blockArea>;

struct VSFree {
    const VSAPI* vsapi{};

    void operator()(VSNode* node) const noexcept { vsapi->freeNode(node); }
    void operator()(const VSFrame* frame) const noexcept { vsapi->freeFrame(frame); }
};

using NodePtr = std::unique_ptr<VSNode, VSFree>;
using FramePtr = std::unique_ptr<const VSFrame, VSFree>;

void createVulkanFilter(NodePtr node, const std::array<bool, 3>& process, const Block& kernel, VSMap* out, VSCore* core, const VSAPI* vsapi);

#endif // DCTFILTER_DCTFILTER_H
