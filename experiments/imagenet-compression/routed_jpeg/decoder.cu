#include <cuda_runtime.h>
#include <nvjpeg.h>

#include <cstddef>
#include <memory>
#include <stdexcept>
#include <string>

namespace {
constexpr int crop = 224;
constexpr int short_edge = 256;
constexpr int max_dimension = 2048;
constexpr int channels = 3;
constexpr int threads = 256;
thread_local std::string error;
#ifdef JPEG_ENABLE_TEST_HOOKS
thread_local int decode_injection = 0;
thread_local int drain_calls = 0;
#endif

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

cudaError_t drain(cudaStream_t stream) {
#ifdef JPEG_ENABLE_TEST_HOOKS
    ++drain_calls;
#endif
    auto status = stream ? cudaStreamSynchronize(stream) : cudaSuccess;
#ifdef JPEG_ENABLE_TEST_HOOKS
    if (status == cudaSuccess && decode_injection == 4) return cudaErrorUnknown;
#endif
    return status;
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

class Decoder {
public:
    void initialize() {
        check(nvjpegCreateSimple(&handle), "create nvJPEG");
        unsigned engines = 0, cores = 0;
        auto status = nvjpegGetHardwareDecoderInfo(handle, &engines, &cores);
        if (unsupported(status) || status == NVJPEG_STATUS_ARCH_MISMATCH) return;
        check(status, "query hardware JPEG engines");
        if (!engines) return;

        check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "create CUDA stream");
        check(nvjpegDecoderCreate(handle, NVJPEG_BACKEND_HARDWARE, &decoder), "create hardware decoder");
        check(nvjpegDecoderStateCreate(handle, decoder, &state), "create decoder state");
        check(nvjpegBufferPinnedCreate(handle, nullptr, &pinned), "create pinned buffer");
        check(nvjpegBufferDeviceCreate(handle, nullptr, &device_buffer), "create device buffer");
        check(nvjpegStateAttachPinnedBuffer(state, pinned), "attach pinned buffer");
        check(nvjpegStateAttachDeviceBuffer(state, device_buffer), "attach device buffer");
        check(nvjpegJpegStreamCreate(handle, &jpeg_stream), "create JPEG stream");
        check(nvjpegDecodeParamsCreate(handle, &params), "create decode parameters");
        check(nvjpegDecodeParamsSetOutputFormat(params, NVJPEG_OUTPUT_RGBI), "set interleaved RGB");
        check(cudaMalloc(&image, max_dimension * max_dimension * channels), "allocate decoded image");
        check(cudaMalloc(&tmp, max_dimension * crop * channels), "allocate resized rows");
    }

    ~Decoder() {
        if (stream) cudaStreamSynchronize(stream);
        if (tmp) cudaFree(tmp);
        if (image) cudaFree(image);
        if (state) nvjpegJpegStateDestroy(state);
        if (pinned) nvjpegBufferPinnedDestroy(pinned);
        if (device_buffer) nvjpegBufferDeviceDestroy(device_buffer);
        if (params) nvjpegDecodeParamsDestroy(params);
        if (jpeg_stream) nvjpegJpegStreamDestroy(jpeg_stream);
        if (decoder) nvjpegDecoderDestroy(decoder);
        if (handle) nvjpegDestroy(handle);
        if (stream) cudaStreamDestroy(stream);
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
        if (components != channels || sampling != NVJPEG_CSS_444
                || width < 1 || height < 1 || width > max_dimension || height > max_dimension) {
            throw std::invalid_argument("JPEG does not fit the hardware route");
        }
        int resized_width = width < height ? short_edge : width * short_edge / height;
        int resized_height = height < width ? short_edge : height * short_edge / width;
        nvjpegImage_t destination{};
        destination.channel[0] = image;
        destination.pitch[0] = std::size_t(width) * channels;
        check(nvjpegJpegStreamParse(handle, data, size, 0, 0, jpeg_stream), "parse JPEG bitstream");
        check(nvjpegDecodeJpegHost(handle, decoder, state, params, jpeg_stream), "prepare JPEG on host");
        check(nvjpegDecodeJpegTransferToDevice(handle, decoder, state, jpeg_stream, stream), "transfer JPEG to device");
#ifdef JPEG_ENABLE_TEST_HOOKS
        if (decode_injection == 1) throw DecodeError(NVJPEG_STATUS_JPEG_NOT_SUPPORTED, "injected unsupported after transfer");
        if (decode_injection == 3 || decode_injection == 4) throw DecodeError(NVJPEG_STATUS_EXECUTION_FAILED, "injected fatal after transfer");
        if (decode_injection == 6) throw std::runtime_error("injected generic after transfer");
#endif
        check(nvjpegDecodeJpegDevice(handle, decoder, state, &destination, stream), "decode JPEG on device");
        int pixels = crop * height * channels;
        horizontal<<<(pixels + threads - 1) / threads, threads, 0, stream>>>(
            image, tmp, width, height, resized_width, rounded_half(resized_width - crop));
        check(cudaGetLastError(), "resize JPEG rows");
        pixels = crop * crop * channels;
        vertical<<<(pixels + threads - 1) / threads, threads, 0, stream>>>(
            tmp, target, height, resized_height, rounded_half(resized_height - crop));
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
    bool poisoned = false;

private:
    nvjpegHandle_t handle{};
    nvjpegJpegDecoder_t decoder{};
    nvjpegJpegState_t state{};
    nvjpegJpegStream_t jpeg_stream{};
    nvjpegDecodeParams_t params{};
    nvjpegBufferPinned_t pinned{};
    nvjpegBufferDevice_t device_buffer{};
    unsigned char *image{}, *tmp{};
};
}

extern "C" {
const char* jpeg_error() { return error.c_str(); }

void* jpeg_create() {
    try {
        auto decoder = std::make_unique<Decoder>();
        decoder->initialize();
        return decoder.release();
    } catch (const std::exception& failure) { error = failure.what(); return nullptr; }
}

void jpeg_destroy(void* handle) { delete static_cast<Decoder*>(handle); }

int jpeg_supported(void* handle, const unsigned char* data, std::size_t size) {
    auto* decoder = static_cast<Decoder*>(handle);
    if (!decoder || decoder->poisoned) { error = "Missing or poisoned decoder"; return -1; }
    try { return decoder->supports(data, size); }
    catch (const std::exception& failure) { error = failure.what(); return -1; }
}

int jpeg_run_into(void* handle, const unsigned char* data, std::size_t size, unsigned char* target) {
    auto* decoder = static_cast<Decoder*>(handle);
    if (!decoder || decoder->poisoned) { error = "Missing or poisoned decoder"; return -1; }
    try {
        decoder->decode(data, size, target);
        return 0;
    } catch (const DecodeError& failure) {
        error = failure.what();
        auto status = drain(decoder->stream);
        if (status != cudaSuccess) {
            decoder->poisoned = true;
            error += std::string("; decoder drain failed: ") + cudaGetErrorString(status);
            return -1;
        }
        if (unsupported(failure.status)) return -2;
        decoder->poisoned = true;  // A fatal nvJPEG error may leave decoder state unusable.
        return -1;
    } catch (const CudaError& failure) {
        error = failure.what();
        decoder->poisoned = true;  // A CUDA failure, including the completion wait, forbids reuse.
        auto status = drain(decoder->stream);
        if (status != cudaSuccess) error += std::string("; decoder drain failed: ") + cudaGetErrorString(status);
        return -1;
    } catch (const std::exception& failure) {
        error = failure.what();
        decoder->poisoned = true;  // Do not reuse decoder state after an unexpected failure.
        auto status = drain(decoder->stream);
        if (status != cudaSuccess) {
            decoder->poisoned = true;
            error += std::string("; decoder drain failed: ") + cudaGetErrorString(status);
        }
        return -1;
    }
}
#ifdef JPEG_ENABLE_TEST_HOOKS
void jpeg_test_set_decode_injection(int value) { decode_injection = value; drain_calls = 0; }
int jpeg_test_drain_calls() { return drain_calls; }
#endif
}
