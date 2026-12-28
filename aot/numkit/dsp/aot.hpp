#pragma once
// modules/dsp/aot/numkit/dsp/aot.hpp
// Zero-Engine PureKeel AOT wrappers over keel::fft and stem::signal for `dsp`.

#include <keel/fft.h>
#include <stem/signal.h>
#include <numkit/codegen/rt_keel.hpp>

namespace numkit::dsp::aot {

template <typename T>
using Tensor = numkit::codegen::rt::Tensor<T>;
using c128 = numkit::codegen::rt::c128;

template <typename T>
inline Tensor<T> withLogicalRank(Tensor<T> t, keel::usize rank) noexcept {
    t.explicitRank = keel::as<keel::u8>(rank < 2u ? 2u : (rank > 32u ? 32u : rank));
    return t;
}

inline Tensor<c128> fft(const Tensor<keel::f64> &x) {
    const keel::usize n = x.numel();
    Tensor<c128> out = Tensor<c128>::uninitNd(x.dims.as_ref());
    if (n > 0u) {
        const keel::Error err = keel::fft::fft_1d_real(x.span(), keel::fft::FftNormalization::None, out.spanMut());
        if (err.is_err()) numkit::codegen::rt::rtThrow("dsp::fft: fft_1d_real failed");
    }
    return withLogicalRank(keel::move(out), x.logicalRank());
}

inline Tensor<c128> fft(const Tensor<c128> &x) {
    const keel::usize n = x.numel();
    Tensor<c128> out = Tensor<c128>::uninitNd(x.dims.as_ref());
    if (n > 0u) {
        const keel::Error err = keel::fft::fft_1d(x.span(), keel::fft::FftNormalization::None, out.spanMut());
        if (err.is_err()) numkit::codegen::rt::rtThrow("dsp::fft: fft_1d failed");
    }
    return withLogicalRank(keel::move(out), x.logicalRank());
}

inline Tensor<c128> ifft(const Tensor<c128> &x) {
    const keel::usize n = x.numel();
    Tensor<c128> out = Tensor<c128>::uninitNd(x.dims.as_ref());
    if (n > 0u) {
        const keel::Error err = keel::fft::ifft_1d(x.span(), keel::fft::FftNormalization::Backward, out.spanMut());
        if (err.is_err()) numkit::codegen::rt::rtThrow("dsp::ifft: ifft_1d failed");
    }
    return withLogicalRank(keel::move(out), x.logicalRank());
}

inline Tensor<c128> ifft(const Tensor<keel::f64> &x) {
    const keel::usize n = x.numel();
    Tensor<c128> cx = Tensor<c128>::uninitNd(x.dims.as_ref());
    const keel::f64 *src = x.raw();
    c128 *dst = cx.rawMut();
    for (keel::usize i = 0u; i < n; ++i) dst[i] = c128(src[i], 0.0);
    return ifft(cx);
}

inline Tensor<keel::f64> hann(keel::i64 n) {
    if (n < 0) numkit::codegen::rt::rtThrow("dsp::hann: window length must be >= 0");
    const keel::usize sh[2] = {keel::as<keel::usize>(n), 1u};
    Tensor<keel::f64> out = Tensor<keel::f64>::uninitNd(keel::ArrayRef<keel::usize>(sh, 2u));
    if (n > 0) stem::signal::hann(out.spanMut());
    return withLogicalRank(keel::move(out), 2u);
}

inline Tensor<keel::f64> hamming(keel::i64 n) {
    if (n < 0) numkit::codegen::rt::rtThrow("dsp::hamming: window length must be >= 0");
    const keel::usize sh[2] = {keel::as<keel::usize>(n), 1u};
    Tensor<keel::f64> out = Tensor<keel::f64>::uninitNd(keel::ArrayRef<keel::usize>(sh, 2u));
    if (n > 0) stem::signal::hamming(out.spanMut());
    return withLogicalRank(keel::move(out), 2u);
}

inline Tensor<keel::f64> blackman(keel::i64 n) {
    if (n < 0) numkit::codegen::rt::rtThrow("dsp::blackman: window length must be >= 0");
    const keel::usize sh[2] = {keel::as<keel::usize>(n), 1u};
    Tensor<keel::f64> out = Tensor<keel::f64>::uninitNd(keel::ArrayRef<keel::usize>(sh, 2u));
    if (n > 0) stem::signal::blackman(out.spanMut());
    return withLogicalRank(keel::move(out), 2u);
}

} // namespace numkit::dsp::aot
