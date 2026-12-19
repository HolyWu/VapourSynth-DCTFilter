/*
    MIT License

    Copyright (c) 2017 HolyWu

    Permission is hereby granted, free of charge, to any person obtaining a copy
    of this software and associated documentation files (the "Software"), to deal
    in the Software without restriction, including without limitation the rights
    to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
    copies of the Software, and to permit persons to whom the Software is
    furnished to do so, subject to the following conditions:

    The above copyright notice and this permission notice shall be included in all
    copies or substantial portions of the Software.

    THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
    IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
    FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
    AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
    LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
    OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
    SOFTWARE.
*/

#include <algorithm>
#include <array>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <memory>
#include <numbers>
#include <span>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include <VapourSynth4.h>
#include <VSHelper4.h>

#include "dctfilter.h"

using namespace std::string_literals;

namespace {

template<typename T>
concept Sample = std::same_as<T, std::uint8_t> || std::same_as<T, std::uint16_t> || std::same_as<T, float>;

template<typename T> requires Sample<std::remove_const_t<T>>
struct PlaneView {
    std::span<T> samples;
    std::ptrdiff_t stride{};

    std::span<T, blockSize> row(int x, int y) const noexcept {
        return samples.subspan(static_cast<std::size_t>(y * stride + x)).template first<blockSize>();
    }

    std::span<T> row(int x, int y, int count) const noexcept {
        return samples.subspan(static_cast<std::size_t>(y * stride + x), static_cast<std::size_t>(count));
    }
};

// Views the bytes of a plane as samples of T, which is const for a read-only plane.
template<typename T, typename Byte> requires Sample<std::remove_const_t<T>> && std::same_as<std::remove_const_t<Byte>, std::uint8_t>
PlaneView<T> viewPlane(Byte* data, std::ptrdiff_t byteStride, int height) noexcept {
    const std::ptrdiff_t stride = byteStride / std::ptrdiff_t{sizeof(T)};
    return {.samples = {reinterpret_cast<T*>(data), static_cast<std::size_t>(stride * height)}, .stride = stride};
}

struct DCTFilterData {
    NodePtr node;
    const VSVideoInfo* vi{};
    std::vector<int> planes;
    Block kernel{};
    int peak{};
};

// Keep this shape: returning the product or storing the sums element-wise made GCC or Clang vectorize it far worse.
void multiply(const Block& a, const Block& b, Block& product) noexcept {
    for (int row = 0; row < blockSize; row++) {
        std::array<float, blockSize> sum{};
        for (int k = 0; k < blockSize; k++) {
            const float scale = a[row * blockSize + k];
            for (int col = 0; col < blockSize; col++)
                sum[col] += scale * b[k * blockSize + col];
        }
        std::ranges::copy(sum, product.begin() + row * blockSize);
    }
}

template<Sample T>
void filterPlane(const PlaneView<const T>& src, const PlaneView<T>& dst, int width, int height, const DCTFilterData& d) noexcept {
    const int peak = d.peak; // A local copy can't be aliased by sample stores.
    const auto fromPlane = [](T sample) { return static_cast<float>(sample); };
    const auto toPlane = [=](float value) -> T {
        if constexpr (std::integral<T>)
            return static_cast<T>(std::clamp(static_cast<int>(value + 0.5f), 0, peak));
        else
            return value;
    };
    Block block{};
    Block rowsFiltered{};
    const PlaneView<float> blockRows{.samples = block, .stride = blockSize};

    for (int y = 0; y < height; y += blockSize) {
        const int rows = std::min(blockSize, height - y);

        for (int x = 0; x < width; x += blockSize) {
            const int cols = std::min(blockSize, width - x);
            // Whole blocks keep their fixed-size rows, which vectorize far better.
            const bool whole = rows == blockSize && cols == blockSize;

            if (whole) {
                for (int row = 0; row < blockSize; row++)
                    std::ranges::transform(src.row(x, y + row), blockRows.row(0, row).begin(), fromPlane);
            } else {
                // A partial block at the right or bottom edge repeats the plane's last column or row.
                for (int row = 0; row < blockSize; row++) {
                    const auto blockRow = blockRows.row(0, row);
                    std::ranges::transform(src.row(x, y + std::min(row, rows - 1), cols), blockRow.begin(), fromPlane);
                    std::ranges::fill(blockRow.subspan(static_cast<std::size_t>(cols)), blockRow[cols - 1]);
                }
            }

            // The kernel is symmetric: multiplying by it from the right filters the rows, from the left the columns.
            multiply(block, d.kernel, rowsFiltered);
            multiply(d.kernel, rowsFiltered, block);

            if (whole) {
                for (int row = 0; row < blockSize; row++)
                    std::ranges::transform(blockRows.row(0, row), dst.row(x, y + row).begin(), toPlane);
            } else {
                for (int row = 0; row < rows; row++)
                    std::ranges::transform(blockRows.row(0, row, cols), dst.row(x, y + row, cols).begin(), toPlane);
            }
        }
    }
}

template<Sample T>
void filter(const VSFrame* src, VSFrame* dst, const DCTFilterData& d, const VSAPI* vsapi) noexcept {
    for (const int plane : d.planes) {
        const int height = vsapi->getFrameHeight(src, plane);
        filterPlane(viewPlane<const T>(vsapi->getReadPtr(src, plane), vsapi->getStride(src, plane), height),
                    viewPlane<T>(vsapi->getWritePtr(dst, plane), vsapi->getStride(dst, plane), height),
                    vsapi->getFrameWidth(src, plane),
                    height,
                    d);
    }
}

template<Sample T>
const VSFrame* VS_CC dctFilterGetFrame(int n, int activationReason, void* instanceData, void**, VSFrameContext* frameCtx, VSCore* core,
                                       const VSAPI* vsapi) noexcept {
    const auto* d = static_cast<const DCTFilterData*>(instanceData);

    switch (activationReason) {
    case arInitial:
        vsapi->requestFrameFilter(n, d->node.get(), frameCtx);
        break;
    case arAllFramesReady: {
        const FramePtr src{vsapi->getFrameFilter(n, d->node.get(), frameCtx), VSFree{vsapi}};
        std::array planeSrc{src.get(), src.get(), src.get()};
        for (const int plane : d->planes)
            planeSrc.at(plane) = nullptr;
        constexpr std::array planeIndices{0, 1, 2};
        VSFrame* dst = vsapi->newVideoFrame2(&d->vi->format, d->vi->width, d->vi->height, planeSrc.data(), planeIndices.data(), src.get(), core);

        filter<T>(src.get(), dst, *d, vsapi);

        return dst;
    }
    default:
        break;
    }

    return nullptr;
}

void VS_CC dctFilterFree(void* instanceData, VSCore*, const VSAPI*) noexcept {
    // Takes back the ownership handed to createVideoFilter.
    const std::unique_ptr<DCTFilterData> d{static_cast<DCTFilterData*>(instanceData)};
}

std::vector<int> selectPlanes(const VSMap* in, int numPlanes, const VSAPI* vsapi) {
    const int numPlaneArgs = vsapi->mapNumElements(in, "planes");

    std::array<bool, 3> process{};
    process.fill(numPlaneArgs <= 0);

    for (int i = 0; i < numPlaneArgs; i++) {
        const int plane = vsapi->mapGetIntSaturated(in, "planes", i, nullptr);

        if (plane < 0 || plane >= numPlanes)
            throw std::runtime_error{"plane index out of range"};

        if (process.at(plane))
            throw std::runtime_error{"plane specified twice"};

        process.at(plane) = true;
    }

    std::vector<int> planes;
    for (int plane = 0; plane < numPlanes; plane++) {
        if (process.at(plane))
            planes.push_back(plane);
    }
    return planes;
}

// Along each dimension, the DCT, the scaling by factors and the IDCT collapse into one symmetric matrix:
// the sum of each orthonormal DCT-II basis vector's outer product with itself, weighted by its factor.
Block makeKernel(const VSMap* in, const VSAPI* vsapi) {
    if (vsapi->mapNumElements(in, "factors") != blockSize)
        throw std::runtime_error{"number of elements in factors must be 8"};

    const std::span<const double, blockSize> factors{vsapi->mapGetFloatArray(in, "factors", nullptr), blockSize};

    if (std::ranges::any_of(factors, [](double factor) { return !(factor >= 0.0 && factor <= 1.0); }))
        throw std::runtime_error{"factor must be a floating-point number in [0.0, 1.0]"};

    const auto basis = [](int frequency, int sample) {
        return std::sqrt((frequency == 0 ? 1.0 : 2.0) / blockSize) * std::cos(std::numbers::pi * (sample + 0.5) * frequency / blockSize);
    };

    Block kernel{};
    for (int row = 0; row < blockSize; row++) {
        for (int col = 0; col < blockSize; col++) {
            double sum = 0.0;
            for (int frequency = 0; frequency < blockSize; frequency++)
                sum += factors[frequency] * basis(frequency, row) * basis(frequency, col);
            kernel[row * blockSize + col] = static_cast<float>(sum);
        }
    }

    return kernel;
}

void VS_CC dctFilterCreate(const VSMap* in, VSMap* out, void*, VSCore* core, const VSAPI* vsapi) noexcept {
    try {
        NodePtr node{vsapi->mapGetNode(in, "clip", 0, nullptr), VSFree{vsapi}};
        const VSVideoInfo* vi = vsapi->getVideoInfo(node.get());
        const bool gpu = vsapi->getNodeResidency(node.get()) == nrGPU;

        if (!vsh::isConstantVideoFormat(vi) ||
            (vi->format.sampleType == stInteger && vi->format.bitsPerSample > 16) ||
            (vi->format.sampleType == stFloat && vi->format.bitsPerSample != 32 && !gpu))
            throw std::runtime_error{gpu ? "only 8-16 bit integer and 16/32 bit float with constant format and dimensions supported"
                                         : "only 8-16 bit integer and 32 bit float with constant format and dimensions supported"};

        std::vector<int> planes = selectPlanes(in, vi->format.numPlanes, vsapi);
        const Block kernel = makeKernel(in, vsapi);

        if (gpu) {
            createVulkanFilter(std::move(node), std::move(planes), kernel, out, core, vsapi);
            return;
        }

        const int peak = vi->format.sampleType == stInteger ? (1 << vi->format.bitsPerSample) - 1 : 0;
        auto d = std::make_unique<DCTFilterData>(DCTFilterData{.node = std::move(node), .vi = vi, .planes = std::move(planes), .kernel = kernel, .peak = peak});

        const VSFilterGetFrame getFrame = vi->format.bytesPerSample == 1   ? dctFilterGetFrame<std::uint8_t>
                                          : vi->format.bytesPerSample == 2 ? dctFilterGetFrame<std::uint16_t>
                                                                           : dctFilterGetFrame<float>;

        const VSFilterDependency dependency{d->node.get(), rpStrictSpatial};
        vsapi->createVideoFilter(out, "DCTFilter", vi, getFrame, dctFilterFree, fmParallel, &dependency, 1, d.release(), core);
    } catch (const std::exception& error) {
        vsapi->mapSetError(out, ("DCTFilter: "s + error.what()).c_str());
    }
}

} // namespace

VS_EXTERNAL_API(void) VapourSynthPluginInit2(VSPlugin* plugin, const VSPLUGINAPI* vspapi) noexcept {
    vspapi->configPlugin("com.holywu.dctfilter",
                         "dctf",
                         "DCT/IDCT Frequency Suppressor",
                         VS_MAKE_VERSION(DCTFILTER_VERSION_MAJOR, DCTFILTER_VERSION_MINOR),
                         VAPOURSYNTH_API_VERSION,
                         0,
                         plugin);

    vspapi->registerFunction("DCTFilter", "clip:vnode:all;factors:float[];planes:int[]:opt;", "clip:vnode:all;", dctFilterCreate, nullptr, plugin);
}
