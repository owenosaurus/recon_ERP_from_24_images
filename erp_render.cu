#include <cuda_runtime.h>
#include <cstdint>
#include "xla/ffi/api/ffi.h"

namespace ffi = xla::ffi;

__device__ float bilinear(const float* image, int h, int w, float gx, float gy) {
    const float x = fminf(fmaxf((gx + 1.f) * (w * .5f) - .5f, 0.f), w - 1.f);
    const float y = fminf(fmaxf((gy + 1.f) * (h * .5f) - .5f, 0.f), h - 1.f);
    const int left = static_cast<int>(x), top = static_cast<int>(y);
    const int right = min(left + 1, w - 1), bottom = min(top + 1, h - 1);
    const float u = x - left, v = y - top;
    const float north = image[top * w + left] * (1.f - u) + image[top * w + right] * u;
    const float south = image[bottom * w + left] * (1.f - u) + image[bottom * w + right] * u;
    return north * (1.f - v) + south * v;
}

__global__ void erp_render(const float* images, const float* rotations, const float* hfov,
                           const float* gains, const int32_t* active, int views, int h, int w,
                           int out_h, int out_w, uint8_t* png, float* rgb, bool* coverage) {
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    const int pixels = out_h * out_w;
    if (index >= pixels) return;

    constexpr float pi = 3.14159265358979323846f;
    const int y = index / out_w, x = index % out_w;
    const float lat = (static_cast<float>(out_h - 2 * y - 1) / out_h) * (pi * .5f);
    const float lon = (static_cast<float>(2 * x + 1 - out_w) / out_w) * pi;
    float sin_lat, cos_lat, sin_lon, cos_lon;
    sincosf(lat, &sin_lat, &cos_lat);
    sincosf(lon, &sin_lon, &cos_lon);
    const float dx = cos_lat * sin_lon, dy = sin_lat, dz = cos_lat * cos_lon;
    const float aspect = static_cast<float>(w) / h;
    const float t = tanf((*hfov * (pi / 180.f)) * .5f);
    const int count = active ? *active : views;
    const int area = h * w;
    float accum[3] = {}, denominator = 0.f;

    for (int start = 0; start < count; start += 4) {
        float batch[3] = {}, batch_weight = 0.f;
        for (int view = start; view < min(start + 4, count); ++view) {
            const float* rot = rotations + 9 * view;
            const float z = (dx * rot[2] + dy * rot[5]) + dz * rot[8];
            if (z <= 0.f) continue;
            const float depth = fmaxf(z, .001f);
            const float gx = (((dx * rot[0] + dy * rot[3]) + dz * rot[6]) / depth) / t;
            const float gy = ((((dx * rot[1] + dy * rot[4]) + dz * rot[7]) / depth) / t) * -aspect;
            const float edge = fmaxf(fabsf(gx), fabsf(gy));
            if (edge >= 1.f) continue;
            const float falloff = 1.f - edge;
            const float weight = (falloff * falloff) * (z * z);
            for (int c = 0; c < 3; ++c) {
                const float* plane = images + (3 * view + c) * area;
                batch[c] += (bilinear(plane, h, w, gx, gy) * gains[3 * view + c]) * weight;
            }
            batch_weight += weight;
        }
        for (int c = 0; c < 3; ++c) accum[c] += batch[c];
        denominator += batch_weight;
    }

    const float divisor = denominator > 0.f ? fmaxf(denominator, 1e-12f) : 1.f;
    for (int c = 0; c < 3; ++c) {
        const float value = fminf(fmaxf(accum[c] / divisor, 0.f), 1.f);
        if (png) {
            png[3 * index + c] = static_cast<uint8_t>(value * 255.f + .5f);
        } else {
            rgb[c * pixels + index] = value;
        }
    }
    if (coverage) coverage[index] = denominator > 0.f;
}

using Images = ffi::BufferR4<ffi::F32>;
using Rotations = ffi::BufferR3<ffi::F32>;
using Scalar = ffi::BufferR0<ffi::F32>;
using Gains = ffi::BufferR2<ffi::F32>;

ffi::Error launch(cudaStream_t stream, Images images, Rotations rotations, Scalar hfov, Gains gains,
                  const int32_t* count, int h, int w, uint8_t* png, float* rgb, bool* coverage) {
    constexpr int threads = 128;
    const auto shape = images.dimensions();
    erp_render<<<(h * w + threads - 1) / threads, threads, 0, stream>>>(
        images.typed_data(), rotations.typed_data(), hfov.typed_data(), gains.typed_data(),
        count, shape[0], shape[2], shape[3], h, w, png, rgb, coverage);
    const cudaError_t error = cudaGetLastError();
    return error == cudaSuccess ? ffi::Error::Success() : ffi::Error::Internal(cudaGetErrorString(error));
}

ffi::Error render_png(cudaStream_t stream, Images images, Rotations rotations, Scalar hfov, Gains gains,
                      ffi::ResultBufferR3<ffi::U8> png) {
    const auto shape = png->dimensions();
    return launch(stream, images, rotations, hfov, gains, nullptr, shape[0], shape[1],
                  png->typed_data(), nullptr, nullptr);
}

ffi::Error render_reference(cudaStream_t stream, Images images, Rotations rotations, Scalar hfov, Gains gains,
                            ffi::BufferR0<ffi::S32> count, ffi::ResultBufferR3<ffi::F32> rgb,
                            ffi::ResultBufferR2<ffi::PRED> coverage) {
    const auto shape = coverage->dimensions();
    return launch(stream, images, rotations, hfov, gains, count.typed_data(), shape[0], shape[1],
                  nullptr, rgb->typed_data(), coverage->typed_data());
}

XLA_FFI_DEFINE_HANDLER_SYMBOL(OnDeviceErpPng, render_png, ffi::Ffi::Bind()
    .Ctx<ffi::PlatformStream<cudaStream_t>>().Arg<Images>().Arg<Rotations>().Arg<Scalar>()
    .Arg<Gains>().Ret<ffi::BufferR3<ffi::U8>>());

XLA_FFI_DEFINE_HANDLER_SYMBOL(OnDeviceErpReference, render_reference, ffi::Ffi::Bind()
    .Ctx<ffi::PlatformStream<cudaStream_t>>().Arg<Images>().Arg<Rotations>().Arg<Scalar>()
    .Arg<Gains>().Arg<ffi::BufferR0<ffi::S32>>().Ret<ffi::BufferR3<ffi::F32>>()
    .Ret<ffi::BufferR2<ffi::PRED>>());
