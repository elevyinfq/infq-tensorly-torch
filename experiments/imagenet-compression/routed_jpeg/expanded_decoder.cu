#include <cuda_runtime.h>
#include <nvjpeg.h>

#include <atomic>
#include <cstddef>
#include <memory>
#include <stdexcept>
#include <string>

namespace {
constexpr int crop = 224;
constexpr int short_edge = 256;
constexpr int max_dimension = 4096;
constexpr int channels = 3;
constexpr int threads = 256;
thread_local std::string error;

struct DecodeError : std::runtime_error {
    DecodeError(nvjpegStatus_t code, const char* operation)
        : std::runtime_error(std::string(operation) + ": nvJPEG status " + std::to_string(code)), status(code) {}
    nvjpegStatus_t status;
};

bool unsupported(nvjpegStatus_t status) {
    return status == NVJPEG_STATUS_JPEG_NOT_SUPPORTED || status == NVJPEG_STATUS_IMPLEMENTATION_NOT_SUPPORTED;
}

struct CudaError : std::runtime_error {
    CudaError(cudaError_t code, const char* operation)
        : std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(code)), status(code) {}
    cudaError_t status;
};
void check(cudaError_t status, const char* operation) {
    if (status != cudaSuccess) throw CudaError(status, operation);
}

void check(nvjpegStatus_t status, const char* operation) {
    if (status != NVJPEG_STATUS_SUCCESS) throw DecodeError(status, operation);
}

__global__ void horizontal(const unsigned char* image, unsigned char* tmp, int width, int height,
                           int resized_width, int left) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= crop * height * channels) return;
    int c = i % channels, x = (i / channels) % crop, y = i / channels / crop;
    float scale = float(width) / resized_width;
    float center = (x + left + 0.5f) * scale - 0.5f;
    float support = fmaxf(scale, 1.f);
    int first = max(0, int(floorf(center - support)) + 1);
    int last = min(width - 1, int(ceilf(center + support)) - 1);
    float sum = 0, total = 0;
    for (int xx = first; xx <= last; ++xx) {
        float weight = fmaxf(0.f, 1.f - fabsf((xx - center) / support));
        sum += weight * image[(y * width + xx) * channels + c];
        total += weight;
    }
    tmp[i] = static_cast<unsigned char>(min(255, max(0, int(floorf(sum / total + 0.5f)))));
}

__global__ void vertical(const unsigned char* tmp, unsigned char* output, int height, int resized_height, int top) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= crop * crop * channels) return;
    int c = i % channels, x = (i / channels) % crop, y = i / channels / crop;
    float scale = float(height) / resized_height;
    float center = (y + top + 0.5f) * scale - 0.5f;
    float support = fmaxf(scale, 1.f);
    int first = max(0, int(floorf(center - support)) + 1);
    int last = min(height - 1, int(ceilf(center + support)) - 1);
    float sum = 0, total = 0;
    for (int yy = first; yy <= last; ++yy) {
        float weight = fmaxf(0.f, 1.f - fabsf((yy - center) / support));
        sum += weight * tmp[(yy * crop + x) * channels + c];
        total += weight;
    }
    output[i] = static_cast<unsigned char>(min(255, max(0, int(floorf(sum / total + 0.5f)))));
}

int rounded_half(int value) {
    int half = value / 2;
    return half + (value % 2 && half % 2);
}

#ifdef JPEG_ENABLE_TEST_HOOKS
std::atomic<int> live_resources{0};
thread_local int fail_step = 0;
thread_local int acquisitions = 0;
thread_local int decode_injection = 0;
thread_local int drain_calls = 0;
thread_local bool simulate_no_hardware = false;
void acquired() {
    ++live_resources;
    if (++acquisitions == fail_step) throw CudaError(cudaErrorMemoryAllocation, "injected allocation failure");
}
void released() { --live_resources; }
#else
void acquired() {}
void released() {}
#endif

// Initialized after construction so a thrown initialization still destroys acquired resources.
struct Scratch {
    unsigned char *image{}, *tmp{};
    void initialize() {
        check(cudaMalloc(&image, max_dimension * max_dimension * channels), "allocate shared image"); acquired();
        check(cudaMalloc(&tmp, max_dimension * crop * channels), "allocate shared resized rows"); acquired();
    }
    ~Scratch() {
        if (tmp) { cudaFree(tmp); released(); }
        if (image) { cudaFree(image); released(); }
    }
};

cudaError_t drain(cudaStream_t stream) {
#ifdef JPEG_ENABLE_TEST_HOOKS
    ++drain_calls;
#endif
    auto status = stream ? cudaStreamSynchronize(stream) : cudaSuccess;
#ifdef JPEG_ENABLE_TEST_HOOKS
    if (status == cudaSuccess && (decode_injection == 2 || decode_injection == 4)) return cudaErrorUnknown;
#endif
    return status;
}

class Decoder {
public:
    void initialize(Scratch& shared, bool interpolation) {
        scratch = &shared;
        interpolated = interpolation;
        auto flags = interpolation ? NVJPEG_FLAGS_UPSAMPLING_WITH_INTERPOLATION : 0u;
        check(nvjpegCreateEx(NVJPEG_BACKEND_DEFAULT, nullptr, nullptr, flags, &handle), "create nvJPEG"); acquired();
        unsigned engines = 0, cores = 0;
        auto status = nvjpegGetHardwareDecoderInfo(handle, &engines, &cores);
        if (unsupported(status) || status == NVJPEG_STATUS_ARCH_MISMATCH) return;
        check(status, "query hardware JPEG engines");
        if (!engines) return;
#ifdef JPEG_ENABLE_TEST_HOOKS
        if (simulate_no_hardware) return;
#endif
        check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "create CUDA stream"); acquired();
        check(nvjpegDecoderCreate(handle, NVJPEG_BACKEND_HARDWARE, &decoder), "create hardware decoder"); acquired();
        check(nvjpegDecoderStateCreate(handle, decoder, &state), "create decoder state"); acquired();
        check(nvjpegBufferPinnedCreate(handle, nullptr, &pinned), "create pinned buffer"); acquired();
        check(nvjpegBufferDeviceCreate(handle, nullptr, &device_buffer), "create device buffer"); acquired();
        check(nvjpegStateAttachPinnedBuffer(state, pinned), "attach pinned buffer");
        check(nvjpegStateAttachDeviceBuffer(state, device_buffer), "attach device buffer");
        check(nvjpegJpegStreamCreate(handle, &jpeg_stream), "create JPEG stream"); acquired();
        check(nvjpegDecodeParamsCreate(handle, &params), "create decode parameters"); acquired();
        check(nvjpegDecodeParamsSetOutputFormat(params, NVJPEG_OUTPUT_RGBI), "set interleaved RGB");
    }
    ~Decoder() {
        if (stream) cudaStreamSynchronize(stream);
        if (state) { nvjpegJpegStateDestroy(state); released(); }
        if (pinned) { nvjpegBufferPinnedDestroy(pinned); released(); }
        if (device_buffer) { nvjpegBufferDeviceDestroy(device_buffer); released(); }
        if (params) { nvjpegDecodeParamsDestroy(params); released(); }
        if (jpeg_stream) { nvjpegJpegStreamDestroy(jpeg_stream); released(); }
        if (decoder) { nvjpegDecoderDestroy(decoder); released(); }
        if (handle) { nvjpegDestroy(handle); released(); }
        if (stream) { cudaStreamDestroy(stream); released(); }
    }
    bool supports(const unsigned char* data, std::size_t size) const {
        if (!decoder) return false;
        auto status = nvjpegJpegStreamParse(handle, data, size, 0, 0, jpeg_stream);
        if (unsupported(status)) return false;
        check(status, "parse JPEG for support probe");
        int rejected = 1;
        status = nvjpegDecoderJpegSupported(decoder, jpeg_stream, params, &rejected);
        if (unsupported(status)) return false;
        check(status, "probe hardware JPEG support");
        return rejected == 0;
    }
    void decode(const unsigned char* data, std::size_t size, unsigned char* target) const {
        if (!decoder || !target) throw std::invalid_argument("Missing hardware decoder or output");
        int components = 0, widths[4]{}, heights[4]{};
        nvjpegChromaSubsampling_t sampling{};
        check(nvjpegGetImageInfo(handle, data, size, &components, &sampling, widths, heights), "read JPEG image info");
        int width = widths[0], height = heights[0];
        bool allowed = interpolated ? (sampling == NVJPEG_CSS_420 || sampling == NVJPEG_CSS_422)
                                    : sampling == NVJPEG_CSS_444;
        if (components != channels || !allowed || width < 1 || height < 1 || width > max_dimension || height > max_dimension)
            throw std::invalid_argument("JPEG does not fit the hardware route");
        int resized_width = width < height ? short_edge : width * short_edge / height;
        int resized_height = height < width ? short_edge : height * short_edge / width;
        nvjpegImage_t destination{};
        destination.channel[0] = scratch->image;
        destination.pitch[0] = std::size_t(width) * channels;
        check(nvjpegJpegStreamParse(handle, data, size, 0, 0, jpeg_stream), "parse JPEG bitstream");
        check(nvjpegDecodeJpegHost(handle, decoder, state, params, jpeg_stream), "prepare JPEG on host");
        check(nvjpegDecodeJpegTransferToDevice(handle, decoder, state, jpeg_stream, stream), "transfer JPEG to device");
#ifdef JPEG_ENABLE_TEST_HOOKS
        if (decode_injection == 1 || decode_injection == 2) throw DecodeError(NVJPEG_STATUS_JPEG_NOT_SUPPORTED, "injected post-transfer failure");
        if (decode_injection == 3 || decode_injection == 4) throw DecodeError(NVJPEG_STATUS_EXECUTION_FAILED, "injected fatal after transfer");
        if (decode_injection == 6) throw std::runtime_error("injected generic after transfer");
#endif
        check(nvjpegDecodeJpegDevice(handle, decoder, state, &destination, stream), "decode JPEG on device");
        int pixels = crop * height * channels;
        horizontal<<<(pixels + threads - 1) / threads, threads, 0, stream>>>(scratch->image, scratch->tmp, width, height, resized_width, rounded_half(resized_width - crop));
        check(cudaGetLastError(), "resize JPEG rows");
        pixels = crop * crop * channels;
        vertical<<<(pixels + threads - 1) / threads, threads, 0, stream>>>(scratch->tmp, target, height, resized_height, rounded_half(resized_height - crop));
        check(cudaGetLastError(), "resize JPEG columns");
#ifdef JPEG_ENABLE_TEST_HOOKS
        if (decode_injection == 5) {
            check(cudaStreamSynchronize(stream), "test actual stream completion");
            throw CudaError(cudaErrorUnknown, "injected completion wait failure");
        }
#endif
        check(cudaStreamSynchronize(stream), "complete JPEG decode and crop");
    }
    cudaStream_t stream{};
private:
    Scratch* scratch{};
    bool interpolated{};
    nvjpegHandle_t handle{};
    nvjpegJpegDecoder_t decoder{};
    nvjpegJpegState_t state{};
    nvjpegJpegStream_t jpeg_stream{};
    nvjpegDecodeParams_t params{};
    nvjpegBufferPinned_t pinned{};
    nvjpegBufferDevice_t device_buffer{};
};

struct Pair {
    // Reverse destruction order: decoders finish and release before shared scratch.
    Scratch scratch;
    Decoder plain, interpolated;
    bool poisoned = false;
    void initialize() { scratch.initialize(); plain.initialize(scratch, false); interpolated.initialize(scratch, true); }
    void finish() {
        if (plain.stream) check(cudaStreamSynchronize(plain.stream), "finish default decoder stream");
        if (interpolated.stream) check(cudaStreamSynchronize(interpolated.stream), "finish interpolated decoder stream");
    }
    Decoder& select(int sampling) {
        if (sampling == 0) return plain;
        if (sampling == 1 || sampling == 2) return interpolated;
        throw std::invalid_argument("Unsupported sampling selection");
    }
};
}

extern "C" {
const char* jpeg_expanded_error() { return error.c_str(); }
void* jpeg_expanded_create(int* status) {
    if (!status) return nullptr;
    *status = 0;
    try {
        auto pair = std::make_unique<Pair>();
        pair->initialize();
        return pair.release();
    } catch (const DecodeError& failure) {
        error = failure.what();
        *status = failure.status == NVJPEG_STATUS_ALLOCATOR_FAILURE ? 1 : -1;
        return nullptr;
    } catch (const CudaError& failure) {
        error = failure.what();
        if (failure.status == cudaErrorMemoryAllocation) *status = 1;
        else *status = -1;
        return nullptr;
    } catch (const std::exception& failure) { error = failure.what(); *status = -1; return nullptr; }
}
int jpeg_expanded_destroy(void* handle) {
    auto* pair = static_cast<Pair*>(handle);
    if (!pair) return 0;
    try { pair->finish(); }
    catch (const std::exception& failure) { error = failure.what(); delete pair; return -1; }
    delete pair;
    return 0;
}
int jpeg_expanded_supported(void* handle, int sampling, const unsigned char* data, std::size_t size) {
    if (!handle || static_cast<Pair*>(handle)->poisoned) { error = "Missing or poisoned decoder"; return -1; }
    try { return static_cast<Pair*>(handle)->select(sampling).supports(data, size); }
    catch (const std::exception& failure) { error = failure.what(); return -1; }
}
int jpeg_expanded_run_into(void* handle, int sampling, const unsigned char* data, std::size_t size, unsigned char* target) {
    auto* pair = static_cast<Pair*>(handle);
    if (!pair || pair->poisoned) { error = "Missing or poisoned decoder"; return -1; }
    Decoder* decoder = nullptr;
    try {
        decoder = &pair->select(sampling);
        decoder->decode(data, size, target);
        return 0;
    } catch (const DecodeError& failure) {
        error = failure.what();
        auto status = drain(decoder ? decoder->stream : nullptr);
        if (status != cudaSuccess) {
            pair->poisoned = true;
            error += std::string("; decoder drain failed: ") + cudaGetErrorString(status);
            return -1;
        }
        if (unsupported(failure.status)) return -2;
        pair->poisoned = true;  // A fatal nvJPEG error may leave decoder state unusable.
        return -1;
    } catch (const CudaError& failure) {
        error = failure.what();
        pair->poisoned = true;  // A CUDA failure, including the completion wait, forbids reuse.
        auto status = drain(decoder ? decoder->stream : nullptr);
        if (status != cudaSuccess) error += std::string("; decoder drain failed: ") + cudaGetErrorString(status);
        return -1;
    } catch (const std::exception& failure) {
        error = failure.what();
        pair->poisoned = true;  // Do not reuse decoder state after an unexpected failure.
        auto status = drain(decoder ? decoder->stream : nullptr);
        if (status != cudaSuccess) {
            pair->poisoned = true;
            error += std::string("; decoder drain failed: ") + cudaGetErrorString(status);
        }
        return -1;
    }
}
#ifdef JPEG_ENABLE_TEST_HOOKS
void* jpeg_expanded_create_for_test(int step, int* status) {
    fail_step = step; acquisitions = 0;
    auto* result = jpeg_expanded_create(status);
    fail_step = 0;
    return result;
}
int jpeg_expanded_test_live_resources() { return live_resources.load(); }
void jpeg_expanded_test_set_decode_injection(int value) { decode_injection = value; drain_calls = 0; }
int jpeg_expanded_test_drain_calls() { return drain_calls; }
void* jpeg_expanded_create_no_hardware_for_test(int* status) {
    simulate_no_hardware = true;
    auto* result = jpeg_expanded_create(status);
    simulate_no_hardware = false;
    return result;
}
#endif
}
