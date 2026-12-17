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
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <functional>
#include <memory>
#include <mutex>
#include <span>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>

#include <VapourSynth4.h>
#include <VSHelper4.h>

#include <fftw3.h>

using namespace std::string_literals;

namespace {

constexpr int blockSize = 8;
constexpr int blockArea = blockSize * blockSize;

// Whole 16x16 luma blocks keep 2x subsampled chroma in whole blocks.
constexpr int padMultiple = 2 * blockSize;

// Undoes the gain of FFTW's unnormalized DCT-II/DCT-III round trip, 2 * blockSize per dimension.
constexpr float normalization = 1.0f / (2 * blockSize * 2 * blockSize);

// New-array execution needs the SIMD alignment of the arrays the plan was made with.
constexpr std::size_t blockAlignment = 64;

using Block = std::array<float, blockArea>;

template<typename T>
concept Sample = std::same_as<T, std::uint8_t> || std::same_as<T, std::uint16_t> || std::same_as<T, float>;

struct VSFree {
    const VSAPI* vsapi{};

    void operator()(VSNode* node) const noexcept { vsapi->freeNode(node); }
    void operator()(VSMap* map) const noexcept { vsapi->freeMap(map); }
    void operator()(const VSFrame* frame) const noexcept { vsapi->freeFrame(frame); }
};

using NodePtr = std::unique_ptr<VSNode, VSFree>;
using MapPtr = std::unique_ptr<VSMap, VSFree>;
using FramePtr = std::unique_ptr<const VSFrame, VSFree>;

// FFTW's planner isn't thread-safe.
std::mutex& plannerMutex() noexcept {
    static std::mutex mutex;
    return mutex;
}

struct PlanFree {
    void operator()(fftwf_plan plan) const noexcept {
        const std::scoped_lock lock{plannerMutex()};
        fftwf_destroy_plan(plan);
    }
};

using PlanPtr = std::unique_ptr<std::remove_pointer_t<fftwf_plan>, PlanFree>;

PlanPtr makePlan(fftwf_r2r_kind kind) {
    alignas(blockAlignment) Block scratch{};
    const std::scoped_lock lock{plannerMutex()};
    return PlanPtr{fftwf_plan_r2r_2d(blockSize, blockSize, scratch.data(), scratch.data(), kind, kind, FFTW_PATIENT)};
}

template<typename T> requires Sample<std::remove_const_t<T>>
struct PlaneView {
    std::span<T> samples;
    std::ptrdiff_t stride{};

    std::span<T, blockSize> row(int x, int y) const noexcept {
        return samples.subspan(static_cast<std::size_t>(y * stride + x)).template first<blockSize>();
    }
};

// Views the bytes of a plane as samples of T, which is const for a read-only plane.
template<typename T, typename Byte> requires Sample<std::remove_const_t<T>> && std::same_as<std::remove_const_t<Byte>, std::uint8_t>
PlaneView<T> viewPlane(Byte* data, std::ptrdiff_t byteStride, int height) noexcept {
    const std::ptrdiff_t stride = byteStride / std::ptrdiff_t{sizeof(T)};
    return {.samples = {reinterpret_cast<T*>(data), static_cast<std::size_t>(stride * height)}, .stride = stride};
}

template<Sample T>
T toSample(float value, int peak) noexcept {
    if constexpr (std::integral<T>)
        return static_cast<T>(std::clamp(static_cast<int>(value + 0.5f), 0, peak));
    else
        return value;
}

struct DCTFilterData;

using Filter = void(const VSFrame* src, VSFrame* dst, const DCTFilterData& d, const VSAPI* vsapi) noexcept;

struct DCTFilterData {
    NodePtr node;
    const VSVideoInfo* vi{};
    std::array<bool, 3> process{};
    Block factors{};
    PlanPtr dct;
    PlanPtr idct;
    int peak{};
    Filter* filter{};
};

template<Sample T>
void filterPlane(const PlaneView<const T>& src, const PlaneView<T>& dst, int width, int height, const DCTFilterData& d) noexcept {
    const int peak = d.peak; // A local copy can't be aliased by sample stores.
    alignas(blockAlignment) Block block{};
    const PlaneView<float> blockRows{.samples = block, .stride = blockSize};

    for (int y = 0; y < height; y += blockSize) {
        for (int x = 0; x < width; x += blockSize) {
            for (int row = 0; row < blockSize; row++)
                std::ranges::transform(src.row(x, y + row), blockRows.row(0, row).begin(), [](T sample) { return sample * normalization; });

            fftwf_execute_r2r(d.dct.get(), block.data(), block.data());
            // GCC doesn't vectorize the two-range std::ranges::transform here.
            std::transform(block.begin(), block.end(), d.factors.begin(), block.begin(), std::multiplies{});
            fftwf_execute_r2r(d.idct.get(), block.data(), block.data());

            for (int row = 0; row < blockSize; row++)
                std::ranges::transform(blockRows.row(0, row), dst.row(x, y + row).begin(), [peak](float value) { return toSample<T>(value, peak); });
        }
    }
}

template<Sample T>
void filter(const VSFrame* src, VSFrame* dst, const DCTFilterData& d, const VSAPI* vsapi) noexcept {
    for (int plane = 0; plane < d.vi->format.numPlanes; plane++) {
        if (d.process.at(plane)) {
            const int height = vsapi->getFrameHeight(src, plane);
            filterPlane(viewPlane<const T>(vsapi->getReadPtr(src, plane), vsapi->getStride(src, plane), height),
                        viewPlane<T>(vsapi->getWritePtr(dst, plane), vsapi->getStride(dst, plane), height),
                        vsapi->getFrameWidth(src, plane),
                        height,
                        d);
        }
    }
}

NodePtr invoke(VSCore* core, const VSAPI* vsapi, const char* pluginID, const char* function, const VSMap* args) {
    const MapPtr ret{vsapi->invoke(vsapi->getPluginByID(pluginID, core), function, args), VSFree{vsapi}};
    if (const char* error = vsapi->mapGetError(ret.get()))
        throw std::runtime_error{error};
    return NodePtr{vsapi->mapGetNode(ret.get(), "clip", 0, nullptr), VSFree{vsapi}};
}

const VSFrame* VS_CC dctFilterGetFrame(int n, int activationReason, void* instanceData, void**, VSFrameContext* frameCtx, VSCore* core,
                                       const VSAPI* vsapi) noexcept {
    const auto* d = static_cast<const DCTFilterData*>(instanceData);

    switch (activationReason) {
    case arInitial:
        vsapi->requestFrameFilter(n, d->node.get(), frameCtx);
        break;
    case arAllFramesReady: {
        const FramePtr src{vsapi->getFrameFilter(n, d->node.get(), frameCtx), VSFree{vsapi}};
        std::array planeSrc{d->process.at(0) ? nullptr : src.get(), d->process.at(1) ? nullptr : src.get(), d->process.at(2) ? nullptr : src.get()};
        constexpr std::array planes{0, 1, 2};
        VSFrame* dst = vsapi->newVideoFrame2(&d->vi->format, d->vi->width, d->vi->height, planeSrc.data(), planes.data(), src.get(), core);

        d->filter(src.get(), dst, *d, vsapi);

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

std::array<bool, 3> selectPlanes(const VSMap* in, int numPlanes, const VSAPI* vsapi) {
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

    return process;
}

// The scale of each DCT coefficient: the product of its row and column factors.
Block makeFactors(const VSMap* in, const VSAPI* vsapi) {
    if (vsapi->mapNumElements(in, "factors") != blockSize)
        throw std::runtime_error{"number of elements in factors must be 8"};

    const std::span<const double, blockSize> factors{vsapi->mapGetFloatArray(in, "factors", nullptr), blockSize};

    if (std::ranges::any_of(factors, [](double factor) { return factor < 0.0 || factor > 1.0; }))
        throw std::runtime_error{"factor must be a floating-point number in [0.0, 1.0]"};

    Block products{};
    auto out = products.begin();
    for (const double row : factors)
        out = std::ranges::transform(factors, out, [row](double column) { return static_cast<float>(row * column); }).out;

    return products;
}

NodePtr pad(NodePtr node, int width, int height, VSCore* core, const VSAPI* vsapi) {
    const MapPtr args{vsapi->createMap(), VSFree{vsapi}};
    vsapi->mapConsumeNode(args.get(), "clip", node.release(), maReplace);
    vsapi->mapSetInt(args.get(), "width", width, maReplace);
    vsapi->mapSetInt(args.get(), "height", height, maReplace);
    vsapi->mapSetFloat(args.get(), "src_width", width, maReplace);
    vsapi->mapSetFloat(args.get(), "src_height", height, maReplace);
    return invoke(core, vsapi, VSH_RESIZE_PLUGIN_ID, "Point", args.get());
}

void unpad(VSMap* out, int padWidth, int padHeight, VSCore* core, const VSAPI* vsapi) {
    const MapPtr args{vsapi->createMap(), VSFree{vsapi}};
    vsapi->mapConsumeNode(args.get(), "clip", vsapi->mapGetNode(out, "clip", 0, nullptr), maReplace);
    vsapi->clearMap(out);
    vsapi->mapSetInt(args.get(), "right", padWidth, maReplace);
    vsapi->mapSetInt(args.get(), "bottom", padHeight, maReplace);
    vsapi->mapConsumeNode(out, "clip", invoke(core, vsapi, VSH_STD_PLUGIN_ID, "Crop", args.get()).release(), maReplace);
}

void VS_CC dctFilterCreate(const VSMap* in, VSMap* out, void*, VSCore* core, const VSAPI* vsapi) noexcept {
    try {
        auto d = std::make_unique<DCTFilterData>();

        d->node = NodePtr{vsapi->mapGetNode(in, "clip", 0, nullptr), VSFree{vsapi}};
        const VSVideoInfo* vi = vsapi->getVideoInfo(d->node.get());

        if (!vsh::isConstantVideoFormat(vi) ||
            (vi->format.sampleType == stInteger && vi->format.bitsPerSample > 16) ||
            (vi->format.sampleType == stFloat && vi->format.bitsPerSample != 32))
            throw std::runtime_error{"only 8-16 bit integer and 32 bit float with constant format and dimensions supported"};

        d->process = selectPlanes(in, vi->format.numPlanes, vsapi);
        d->factors = makeFactors(in, vsapi);
        d->dct = makePlan(FFTW_REDFT10);
        d->idct = makePlan(FFTW_REDFT01);

        if (vi->format.sampleType == stInteger)
            d->peak = (1 << vi->format.bitsPerSample) - 1;

        switch (vi->format.bytesPerSample) {
        case 1:
            d->filter = filter<std::uint8_t>;
            break;
        case 2:
            d->filter = filter<std::uint16_t>;
            break;
        default:
            d->filter = filter<float>;
            break;
        }

        const int padWidth = (padMultiple - vi->width % padMultiple) % padMultiple;
        const int padHeight = (padMultiple - vi->height % padMultiple) % padMultiple;
        const bool padded = padWidth || padHeight;

        if (padded) {
            d->node = pad(std::move(d->node), vi->width + padWidth, vi->height + padHeight, core, vsapi);
            vi = vsapi->getVideoInfo(d->node.get());
        }

        d->vi = vi;

        const VSFilterDependency dependency{d->node.get(), rpStrictSpatial};
        vsapi->createVideoFilter(out, "DCTFilter", vi, dctFilterGetFrame, dctFilterFree, fmParallel, &dependency, 1, d.release(), core);

        if (padded)
            unpad(out, padWidth, padHeight, core, vsapi);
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

    vspapi->registerFunction("DCTFilter", "clip:vnode;factors:float[];planes:int[]:opt;", "clip:vnode;", dctFilterCreate, nullptr, plugin);
}
