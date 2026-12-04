#include <cstddef>

extern "C" void normalize_rgb(const unsigned char* __restrict rgb, float* __restrict nchw) {
    constexpr std::size_t pixels = 224 * 224;
    for (std::size_t i = 0; i < pixels; ++i) {
        nchw[i] = (static_cast<float>(rgb[3 * i]) / 255.0f - 0.485f) / 0.229f;
        nchw[pixels + i] = (static_cast<float>(rgb[3 * i + 1]) / 255.0f - 0.456f) / 0.224f;
        nchw[2 * pixels + i] = (static_cast<float>(rgb[3 * i + 2]) / 255.0f - 0.406f) / 0.225f;
    }
}
