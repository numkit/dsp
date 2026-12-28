/// @file dsp.hpp
/// @defgroup group_dsp Digital Signal Processing Primitives
/// @brief Multi-dimensional FFT/IFFT, chirp Z-transform, Fourier resampling, shaped convolution, deconvolution, correlation, and DF2T IIR filtering.
#pragma once

#include <keel/core.h>
#include <keel/memory.h>
#include <keel/ref.h>

#include <numkit/value/value.hpp>
#include <numkit/value/value_out.hpp>

#ifndef NUMKIT_DSP_API
#  if defined(_WIN32) || defined(__CYGWIN__)
#    if defined(NUMKIT_DSP_EXPORTS)
#      define NUMKIT_DSP_API __declspec(dllexport)
#    elif defined(NUMKIT_DSP_STATIC)
#      define NUMKIT_DSP_API
#    else
#      define NUMKIT_DSP_API __declspec(dllimport)
#    endif
#  else
#    if defined(__GNUC__) && __GNUC__ >= 4
#      define NUMKIT_DSP_API __attribute__((visibility("default")))
#    else
#      define NUMKIT_DSP_API
#    endif
#  endif
#endif

namespace numkit {
class PluginContext;
} // namespace numkit

namespace numkit::dsp {

/// @addtogroup group_dsp
/// @{

/// @brief Register the 15 core base-language DSP builtins into the bare namespace.
///
/// Installs `fft`, `ifft`, `fft2`, `ifft2`, `fftn`, `ifftn`, `nextpow2`, `fftshift`,
/// `ifftshift`, `conv`, `conv2`, `convn`, `deconv`, `filter`, and `filter2` into \p ctx
/// under namespace `""`.
///
/// @param ctx  Target plugin context receiving the global DSP function entries.
NUMKIT_DSP_API void install(PluginContext &ctx);

// ── Transforms ───────────────────────────────────────────────────────────────

/// @brief 1-D discrete Fourier transform along an explicit or first non-singleton axis.
///
/// Evaluates
/// \f[
///   X[k] = \sum_{j=0}^{L-1} x[j]\, e^{-2\pi i\, j k / N}, \qquad k = 0,\dots,N-1
/// \f]
/// along dimension \p dim (defaulting to the first non-singleton dimension of \p x), zero-padding
/// when \p n > \f$ L \f$ or truncating when \p n < \f$ L \f$. Exact arbitrary-length transforms
/// (non-power-of-two) are routed via Bluestein chirp-z convolution. Empty \p n keeps the input
/// axis extent; integer and logical inputs are promoted to `DOUBLE` before transforming.
///
/// @code
/// Value X = numkit::dsp::fft(x, Value::scalar(16.0));          // 16-point zero-padded FFT
/// Value M = numkit::dsp::fft(mat, Value(), Value::scalar(2.0)); // row-wise FFT
/// @endcode
///
/// @param x    Real or complex numeric/logical input (1-D, 2-D, or N-D).
/// @param n    Optional positive integer transform length (unset or `[]` keeps the axis length).
/// @param dim  Optional 1-based dimension index (`[]` rejected; unset uses first non-singleton).
/// @param mr   Memory resource for output allocation (`nullptr` for process default).
/// @return     `COMPLEX` array of the same rank as \p x with extent \p n along \p dim.
/// @throws numkit::Error  `numkit:fft:nNotInteger`, `numkit:fft:invalidDim`, `numkit:fft:extendDim`, or `numkit:fft:failed`.
/// @see ifft, fft2, fftn, czt, fftshift
[[nodiscard]] NUMKIT_DSP_API Value fft(const Value &x,
                         const Value &n = Value(),
                         const Value &dim = Value(),
                         keel::Allocator *mr = nullptr);

/// @brief 1-D inverse discrete Fourier transform with optional conjugate-symmetry enforcement.
///
/// Evaluates
/// \f[
///   y[j] = \frac{1}{N} \sum_{k=0}^{N-1} X[k]\, e^{+2\pi i\, j k / N}
/// \f]
/// along dimension \p dim. By default (`"nonsymmetric"`), outputs with maximum imaginary magnitude
/// at or below \f$ 10^{-10} \f$ automatically downgrade to `DOUBLE`. Passing `"symmetric"` in the
/// trailing non-unset argument treats \p X as conjugate-symmetric along \p dim (keeping bins
/// \f$ 0 \dots \lfloor L/2 \rfloor \f$ authoritative and reconstructing conjugate upper bins) and
/// returns an exact `DOUBLE` array.
///
/// @param X     Input spectrum (real, complex, or logical vector/matrix/N-D array).
/// @param arg2  Optional integer transform length \p n, `[]`, or trailing `"symmetric"` / `"nonsymmetric"` flag.
/// @param arg3  Optional 1-based transform dimension \p dim or trailing symmetry flag.
/// @param arg4  Optional trailing `"symmetric"` / `"nonsymmetric"` string flag.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @return      Inverse-transformed `DOUBLE` or `COMPLEX` array.
/// @throws numkit::Error  `numkit:ifft:badOption`, `numkit:ifft:invalidDim`, `numkit:ifft:symmetricNdims`, `numkit:ifft:symmetricDim`.
/// @see fft, ifft2, ifftn
[[nodiscard]] NUMKIT_DSP_API Value ifft(const Value &X,
                          const Value &arg2 = Value(),
                          const Value &arg3 = Value(),
                          const Value &arg4 = Value(),
                          keel::Allocator *mr = nullptr);

/// @brief 2-D discrete Fourier transform.
///
/// Computes the separable 2-D transform `fft(fft(X, m, 1), n, 2)` along rows then columns.
/// If explicit size bounds are provided, both \p m and \p n must be supplied; providing \p m
/// without \p n throws `numkit:fft2:nargin`.
///
/// @param X   2-D (or higher, slice-wise) numeric or logical array.
/// @param m   Optional positive integer row transform length (or `[]` when \p n is present).
/// @param n   Optional positive integer column transform length (required whenever \p m is supplied).
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
/// @return    `COMPLEX` matrix with dimensions `(m, n)` (or `size(X)` when defaulted).
/// @throws numkit::Error  `numkit:fft2:nargin`, `numkit:fft2:mNotInteger`, or `numkit:fft2:nNotInteger`.
/// @see ifft2, fft, fftn
[[nodiscard]] NUMKIT_DSP_API Value fft2(const Value &X,
                          const Value &m = Value(),
                          const Value &n = Value(),
                          keel::Allocator *mr = nullptr);

/// @brief 2-D inverse discrete Fourier transform with optional conjugate-symmetry enforcement.
///
/// Inverse of @ref fft2. Without `"symmetric"`, outputs with negligible imaginary residual
/// (\f$ \le 10^{-10} \f$) automatically downgrade to `DOUBLE`. Passing `"symmetric"` as the trailing
/// non-unset flag enforces Hermitian symmetry along each dimension of extent > 1 and yields an
/// exact `DOUBLE` matrix. Both numeric dimensions \p m and \p n must be supplied if resizing.
///
/// @param X     2-D input spectrum (real, complex, or logical).
/// @param arg2  Optional row count \p m, `[]`, or trailing `"symmetric"` / `"nonsymmetric"` flag.
/// @param arg3  Optional column count \p n (required whenever numeric \p m is present) or trailing flag.
/// @param arg4  Optional trailing `"symmetric"` / `"nonsymmetric"` flag.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @return      2-D inverse-transformed `DOUBLE` or `COMPLEX` array.
/// @throws numkit::Error  `numkit:ifft2:nargin`, `numkit:ifft2:badOption`, `numkit:ifft2:symmetricResize`, or `numkit:ifft2:symmetricNdims`.
/// @see fft2, ifft, ifftn
[[nodiscard]] NUMKIT_DSP_API Value ifft2(const Value &X,
                           const Value &arg2 = Value(),
                           const Value &arg3 = Value(),
                           const Value &arg4 = Value(),
                           keel::Allocator *mr = nullptr);

/// @brief N-D forward discrete Fourier transform.
///
/// Applies @ref fft sequentially along every dimension of \p X. When \p sz is supplied and non-empty,
/// axis \p k is padded or truncated to `sz(k)` prior to its 1-D transform.
///
/// @param X   N-D numeric or logical array (empty input returns \p X).
/// @param sz  Optional positive integer size vector with `numel(sz) <= ndims(X)`.
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
/// @return    `COMPLEX` N-D array with shape matching \p sz (or `size(X)`).
/// @throws numkit::Error  `numkit:fftn:badSize` if `sz` has non-positive/non-integer entries or exceeds rank.
/// @see ifftn, fft2, fft
[[nodiscard]] NUMKIT_DSP_API Value fftn(const Value &X,
                          const Value &sz = Value(),
                          keel::Allocator *mr = nullptr);

/// @brief N-D inverse discrete Fourier transform.
///
/// Inverse of @ref fftn. Supports an optional size vector \p sz and optional trailing
/// `"symmetric"` / `"nonsymmetric"` flag. Downgrades to `DOUBLE` when the inverse spectrum is
/// real-valued within \f$ 10^{-10} \f$ (or always returns `DOUBLE` under `"symmetric"`).
///
/// @param X        N-D input spectrum (real, complex, or logical).
/// @param sz       Optional positive integer size vector, `[]`, or symmetry string in 2-arg calls.
/// @param symflag  Optional `"symmetric"` or `"nonsymmetric"` string flag.
/// @param mr       Memory resource for output allocation (`nullptr` for process default).
/// @return         Inverse-transformed `DOUBLE` or `COMPLEX` N-D array.
/// @throws numkit::Error  `numkit:ifftn:badSize` or `numkit:ifftn:badOption`.
/// @see fftn, ifft2, ifft
[[nodiscard]] NUMKIT_DSP_API Value ifftn(const Value &X,
                           const Value &sz = Value(),
                           const Value &symflag = Value(),
                           keel::Allocator *mr = nullptr);

/// @brief Chirp Z-transform along a logarithmic spiral contour (Bluestein algorithm).
///
/// Evaluates \f$ Y[k] = \sum_{n=0}^{N-1} x[n]\, a^{-n}\, w^{n k} \f$ for \f$ k = 0,\dots,m-1 \f$
/// along the z-plane spiral \f$ z_k = a\, w^{-k} \f$. Defaults follow the standard DFT contour
/// (\p m = vector length or row count of matrix \p x, \f$ w = e^{-2\pi i / m} \f$, \f$ a = 1 \f$).
/// For 2-D and N-D inputs, transforms each column independently.
///
/// @param x   1-D, 2-D, or N-D floating/complex input (`DOUBLE`, `SINGLE`, `COMPLEX`, or empty).
/// @param m   Optional positive integer transform length (unset or `[]` uses axis length).
/// @param w   Optional scalar complex ratio between successive contour samples.
/// @param a   Optional scalar complex starting contour point on the z-plane.
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
/// @return    `COMPLEX` array of length \p m (or `m`-row matrix/N-D array). Empty input returns empty `COMPLEX`.
/// @throws numkit::Error  `numkit:czt:inputType`, `numkit:czt:badM`, `numkit:czt:wNotScalar`, or `numkit:czt:aNotScalar`.
/// @see fft, interpft
[[nodiscard]] NUMKIT_DSP_API Value czt(const Value &x,
                         const Value &m = Value(),
                         const Value &w = Value(),
                         const Value &a = Value(),
                         keel::Allocator *mr = nullptr);

/// @brief Band-limited periodic Fourier interpolation to \p n uniform samples.
///
/// Computes the forward DFT of \p x along \p dim, zero-pads or truncates the frequency spectrum
/// preserving Hermitian Nyquist symmetry, and evaluates the inverse DFT scaled by \f$ n / m \f$.
/// Downgrades to `DOUBLE` when imaginary residuals are within \f$ 10^{-10} \f$.
///
/// @param x    Real or complex scalar, vector, matrix, or N-D array.
/// @param n    Positive integer number of interpolated samples along \p dim.
/// @param dim  Optional 1-based axis (`1` rows, `2` columns, ..., up to `Dims::kMaxRank`; unset selects first non-singleton).
/// @param mr   Memory resource for output allocation (`nullptr` for process default).
/// @return     Interpolated array with extent \p n along \p dim.
/// @throws numkit::Error  `numkit:interpft:inputType`, `numkit:interpft:badN`, or `numkit:interpft:badDim`.
/// @see fft, ifft, czt
[[nodiscard]] NUMKIT_DSP_API Value interpft(const Value &x,
                              const Value &n,
                              const Value &dim = Value(),
                              keel::Allocator *mr = nullptr);

/// @brief Smallest integer exponent \f$ p \f$ such that \f$ 2^p \ge |x| \f$, elementwise.
///
/// Computes exact binary exponent bounds from IEEE-754 significand/exponent fields (`DOUBLE`,
/// `SINGLE`, `COMPLEX`) or unsigned magnitude bit widths (8- to 64-bit signed/unsigned integers),
/// preserving `SINGLE` and integer element classes and promoting `DOUBLE`, `COMPLEX`, `LOGICAL`,
/// and `CHAR` outputs to `DOUBLE` (`0 -> 0`, `+-Inf -> +Inf`, `NaN -> NaN`).
///
/// @param x   Numeric, character, or logical scalar or N-D array of any shape.
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
/// @return    Same-shape array preserving `SINGLE` and integer element classes, or `DOUBLE` otherwise.
/// @throws numkit::Error  `numkit:nextpow2:inputType` when \p x is not numeric, char, or logical.
/// @see fft, fftshift
[[nodiscard]] NUMKIT_DSP_API Value nextpow2(const Value &x, keel::Allocator *mr = nullptr);

/// @brief Shift zero-frequency component to the center of the spectrum.
///
/// Cyclically rotates elements by \f$ \lfloor N/2 \rfloor \f$ toward the right (equivalently swaps
/// the first \f$ \lceil N/2 \rceil \f$ elements with the trailing \f$ \lfloor N/2 \rfloor \f$)
/// along every dimension when \p dim is unset, or strictly along 1-based axis \p dim (up to `Dims::kMaxRank`).
/// Preserves the input element class (`DOUBLE`, `SINGLE`, `COMPLEX`, integer classes, `LOGICAL`, `CHAR`).
///
/// @param x    Numeric, logical, or character scalar, vector, matrix, or N-D array.
/// @param dim  Optional 1-based axis (`1 .. Dims::kMaxRank`; unset shifts all dimensions).
/// @param mr   Memory resource for output allocation (`nullptr` for process default).
/// @return     Same-shape, same-type shifted array.
/// @throws numkit::Error  `numkit:fftshift:inputType`, `numkit:fftshift:dim`, or `numkit:fftshift:dimNotInteger`.
/// @see ifftshift, fft
[[nodiscard]] NUMKIT_DSP_API Value fftshift(const Value &x,
                              const Value &dim = Value(),
                              keel::Allocator *mr = nullptr);

/// @brief Inverse zero-frequency shift, undoing @ref fftshift.
///
/// Cyclically shifts by \f$ \lceil N/2 \rceil \f$ so that `ifftshift(fftshift(x)) == x` holds for
/// both even and odd axis lengths \f$ N \f$, along all axes or single axis \p dim, preserving input type.
///
/// @param x    Numeric, logical, or character scalar, vector, matrix, or N-D array.
/// @param dim  Optional 1-based axis (`1 .. Dims::kMaxRank`; unset shifts all dimensions).
/// @param mr   Memory resource for output allocation (`nullptr` for process default).
/// @return     Same-shape, same-type unshifted array.
/// @throws numkit::Error  `numkit:ifftshift:inputType`, `numkit:ifftshift:dim`, or `numkit:ifftshift:dimNotInteger`.
/// @see fftshift, ifft
[[nodiscard]] NUMKIT_DSP_API Value ifftshift(const Value &x,
                               const Value &dim = Value(),
                               keel::Allocator *mr = nullptr);

// ── Convolution, Deconvolution & 2-D Filtering ───────────────────────────────

/// @brief 1-D linear convolution of two vectors.
///
/// Evaluates \f$ c[k] = \sum_j u[j]\, v[k - j] \f$, automatically choosing direct or FFT
/// convolution in `stem::signal`. Preserves `SINGLE` precision when either operand is `SINGLE`
/// (unless complex), promotes integers/logicals to `DOUBLE`, and returns a column vector only when
/// the longer vector (or both when equal length) is a column vector.
///
/// @param u      First numeric or logical vector.
/// @param v      Second numeric or logical vector.
/// @param shape  Optional region string: `"full"` (default), `"same"`, or `"valid"`.
/// @param mr     Memory resource for output allocation (`nullptr` for process default).
/// @return       Convolved vector (`DOUBLE`, `SINGLE`, or `COMPLEX`).
/// @throws numkit::Error  `numkit:conv:inputType`, `numkit:conv:notVector`, or `numkit:conv:badShape`.
/// @see conv2, convn, deconv, xcorr
[[nodiscard]] NUMKIT_DSP_API Value conv(const Value &u,
                          const Value &v,
                          const Value &shape = Value(),
                          keel::Allocator *mr = nullptr);

/// @brief 2-D linear convolution in matrix or separable vector-matrix form.
///
/// Supports both `conv2(A, B[, shape])` and separable `conv2(u, v, A[, shape])` (equivalent to
/// convolving \p A with outer product \f$ u\, v^T \f$). Detection is automatic: if \p arg3 is
/// present, non-empty, and non-string, arguments are interpreted as `(u, v, A[, shape])`.
/// Preserves `SINGLE` precision when any operand is `SINGLE` (unless complex).
///
/// @param arg1   Matrix \p A (standard form) or row/column vector \p u (separable form).
/// @param arg2   Kernel matrix \p B (standard form) or vector \p v (separable form).
/// @param arg3   Optional `"full"` / `"same"` / `"valid"` shape (standard form) or matrix \p A (separable form).
/// @param arg4   Optional `"full"` / `"same"` / `"valid"` shape string (separable form only).
/// @param mr     Memory resource for output allocation (`nullptr` for process default).
/// @return       2-D convolved matrix (`DOUBLE`, `SINGLE`, or `COMPLEX`).
/// @throws numkit::Error  `numkit:conv2:inputType`, `numkit:conv2:firstTwoInputsNotVectors`, `numkit:conv2:badShape`, or `numkit:conv2:nd`.
/// @see conv, convn, filter2
[[nodiscard]] NUMKIT_DSP_API Value conv2(const Value &arg1,
                           const Value &arg2,
                           const Value &arg3 = Value(),
                           const Value &arg4 = Value(),
                           keel::Allocator *mr = nullptr);

/// @brief N-D linear convolution of arbitrary-rank arrays.
///
/// Dispatches 1-D, 2-D, 3-D, and general N-D arrays (real or complex) over the requested region
/// \p shape (`"full"` default, `"same"`, or `"valid"`).
///
/// @param A      First N-D numeric or logical array.
/// @param B      Second N-D numeric or logical array.
/// @param shape  Optional region string: `"full"` (default), `"same"`, or `"valid"`.
/// @param mr     Memory resource for output allocation (`nullptr` for process default).
/// @return       N-D convolved array (`DOUBLE`, `SINGLE`, or `COMPLEX`).
/// @throws numkit::Error  `numkit:convn:inputType` or `numkit:convn:badShape`.
/// @see conv, conv2
[[nodiscard]] NUMKIT_DSP_API Value convn(const Value &A,
                           const Value &B,
                           const Value &shape = Value(),
                           keel::Allocator *mr = nullptr);

/// @brief Polynomial long division and deconvolution (`[q, r] = deconv(u, v)`), writing outputs.
///
/// Solves \f$ u = \mathrm{conv}(v, q) + r \f$ for quotient \p q and remainder \p r. Promotes
/// integer and logical inputs to `DOUBLE`. The 1-output overload returns only \p q.
///
/// @param u     Numerator polynomial vector.
/// @param v     Denominator polynomial vector with non-zero leading coefficient `v(1)`.
/// @param arg3  Optional reserved method selector (kept for 3-arg call compatibility).
/// @param outs  Output slice of length 1 or 2 (`outs[0] = q`, optional `outs[1] = r`).
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @throws numkit::Error  `numkit:deconv:tooManyOutputs`, `numkit:deconv:zeroLead`, or `numkit:deconv:inputType`.
/// @see conv
NUMKIT_DSP_API void deconv(const Value &u,
                           const Value &v,
                           const Value &arg3,
                           keel::MutArrayRef<Value> outs,
                           keel::Allocator *mr = nullptr);

/// @overload
/// @param u     Numerator polynomial vector.
/// @param v     Denominator polynomial vector (`v(1) != 0`).
/// @param arg3  Optional reserved third argument.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @return      Quotient polynomial `q` as a `DOUBLE` row vector.
/// @throws numkit::Error  `numkit:deconv:zeroLead` or `numkit:deconv:inputType`.
[[nodiscard]] NUMKIT_DSP_API Value deconv(const Value &u,
                                          const Value &v,
                                          const Value &arg3 = Value(),
                                          keel::Allocator *mr = nullptr);

/// @brief Typed multi-output @ref deconv returning `ValueOut<2>` (`[q, r]`).
/// @tparam N    Output arity (must equal `2`).
/// @param u     Numerator polynomial vector.
/// @param v     Denominator polynomial vector (`v(1) != 0`).
/// @param arg3  Optional reserved third argument.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @return      Tuple `(q, r)` supporting C++20 structured bindings.
/// @see deconv
template <keel::usize N>
requires (N == 2u)
[[nodiscard]] inline ValueOut<N> deconv(const Value &u,
                                        const Value &v,
                                        const Value &arg3 = Value(),
                                        keel::Allocator *mr = nullptr)
{
    Value buf[N];
    deconv(u, v, arg3, keel::MutArrayRef<Value>(buf, N), mr);
    return moveValueOut<N>(buf);
}

/// @brief 2-D finite-impulse-response correlation filtering (`conv2(X, rot90(h, 2), shape)`).
///
/// Filters matrix \p X with 2-D stencil \p h by rotating \p h 180 degrees and convolving without
/// edge wrapping. Defaults to `"same"` so output size matches \p X.
///
/// @param h      2-D filter kernel (numeric or logical).
/// @param X      2-D input matrix (numeric or logical).
/// @param shape  Optional region string: `"same"` (default), `"full"`, or `"valid"`.
/// @param mr     Memory resource for output allocation (`nullptr` for process default).
/// @return       Filtered 2-D matrix (`DOUBLE`, `SINGLE`, or `COMPLEX`).
/// @throws numkit::Error  `numkit:filter2:inputType`, `numkit:filter2:badShape`, or `numkit:filter2:nd`.
/// @see conv2
[[nodiscard]] NUMKIT_DSP_API Value filter2(const Value &h,
                             const Value &X,
                             const Value &shape = Value(),
                             keel::Allocator *mr = nullptr);

// ── Correlation & Covariance ─────────────────────────────────────────────────

/// @brief Cross-correlation or autocorrelation sequence with lag vector (`[r, lags] = xcorr(...)`).
///
/// Evaluates \f$ r[m] = \sum_n x[n+m]\, y^*[n] \f$ (zero-padding the shorter sequence to
/// \f$ N = \max(|x|, |y|) \f$) over lags \f$ -L \dots +L \f$ where \f$ L = |\mathrm{maxlag}| \f$
/// (default \f$ N - 1 \f$). Disambiguates optional arguments identically to signal toolboxes: a string
/// selects \p scaleopt (`"none"`, `"biased"`, `"unbiased"`, `"coeff"`, or `"normalized"`); a scalar
/// numeric in \p arg2 specifies \p maxlag (autocorrelation); a non-scalar numeric specifies \p y.
///
/// @param x     Primary real or complex input vector.
/// @param arg2  Optional secondary vector \p y, scalar \p maxlag, or \p scaleopt string.
/// @param arg3  Optional scalar \p maxlag or \p scaleopt string.
/// @param arg4  Optional \p scaleopt string (`"none"`, `"biased"`, `"unbiased"`, `"coeff"`, `"normalized"`).
/// @param outs  Output slice of length 1 or 2 (`outs[0] = r`, optional `outs[1] = lags`).
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @throws numkit::Error  `numkit:xcorr:tooManyOutputs`, `numkit:xcorr:maxlagNotInteger`, `numkit:xcorr:badScaleopt`, or `numkit:xcorr:inputType`.
/// @see xcov, conv
NUMKIT_DSP_API void xcorr(const Value &x,
                          const Value &arg2,
                          const Value &arg3,
                          const Value &arg4,
                          keel::MutArrayRef<Value> outs,
                          keel::Allocator *mr = nullptr);

/// @overload
/// @param x     Primary input vector.
/// @param arg2  Optional \p y vector, scalar \p maxlag, or \p scaleopt string.
/// @param arg3  Optional scalar \p maxlag or \p scaleopt string.
/// @param arg4  Optional \p scaleopt string.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @return      Cross-correlation vector `r`.
/// @throws numkit::Error  See multi-output overload.
[[nodiscard]] NUMKIT_DSP_API Value xcorr(const Value &x,
                                         const Value &arg2 = Value(),
                                         const Value &arg3 = Value(),
                                         const Value &arg4 = Value(),
                                         keel::Allocator *mr = nullptr);

/// @brief Typed multi-output @ref xcorr returning `ValueOut<2>` (`[r, lags]`).
/// @tparam N    Output arity (must equal `2`).
/// @param x     Primary input vector.
/// @param arg2  Optional \p y vector, scalar \p maxlag, or \p scaleopt string.
/// @param arg3  Optional scalar \p maxlag or \p scaleopt string.
/// @param arg4  Optional \p scaleopt string.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @return      Tuple `(r, lags)` supporting C++20 structured bindings.
/// @see xcorr
template <keel::usize N>
requires (N == 2u)
[[nodiscard]] inline ValueOut<N> xcorr(const Value &x,
                                       const Value &arg2 = Value(),
                                       const Value &arg3 = Value(),
                                       const Value &arg4 = Value(),
                                       keel::Allocator *mr = nullptr)
{
    Value buf[N];
    xcorr(x, arg2, arg3, arg4, keel::MutArrayRef<Value>(buf, N), mr);
    return moveValueOut<N>(buf);
}

/// @brief Mean-removed cross-covariance sequence (`[c, lags] = xcov(...)`), writing outputs.
///
/// Subtracts sample means \f$ \bar{x}, \bar{y} \f$ prior to evaluating @ref xcorr with identical
/// optional \p maxlag and \p scaleopt (`"none"`, `"biased"`, `"unbiased"`, `"coeff"`, `"normalized"`)
/// disambiguation.
///
/// @param x     Primary real or complex input vector.
/// @param arg2  Optional secondary vector \p y, scalar \p maxlag, or \p scaleopt string.
/// @param arg3  Optional scalar \p maxlag or \p scaleopt string.
/// @param arg4  Optional \p scaleopt string.
/// @param outs  Output slice of length 1 or 2 (`outs[0] = c`, optional `outs[1] = lags`).
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @throws numkit::Error  `numkit:xcov:tooManyOutputs`, `numkit:xcov:maxlagNotInteger`, `numkit:xcov:badScaleopt`, or `numkit:xcov:inputType`.
/// @see xcorr
NUMKIT_DSP_API void xcov(const Value &x,
                         const Value &arg2,
                         const Value &arg3,
                         const Value &arg4,
                         keel::MutArrayRef<Value> outs,
                         keel::Allocator *mr = nullptr);

/// @overload
/// @param x     Primary input vector.
/// @param arg2  Optional \p y vector, scalar \p maxlag, or \p scaleopt string.
/// @param arg3  Optional scalar \p maxlag or \p scaleopt string.
/// @param arg4  Optional \p scaleopt string.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @return      Cross-covariance vector `c`.
/// @throws numkit::Error  See multi-output overload.
[[nodiscard]] NUMKIT_DSP_API Value xcov(const Value &x,
                                        const Value &arg2 = Value(),
                                        const Value &arg3 = Value(),
                                        const Value &arg4 = Value(),
                                        keel::Allocator *mr = nullptr);

/// @brief Typed multi-output @ref xcov returning `ValueOut<2>` (`[c, lags]`).
/// @tparam N    Output arity (must equal `2`).
/// @param x     Primary input vector.
/// @param arg2  Optional \p y vector, scalar \p maxlag, or \p scaleopt string.
/// @param arg3  Optional scalar \p maxlag or \p scaleopt string.
/// @param arg4  Optional \p scaleopt string.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @return      Tuple `(c, lags)` supporting C++20 structured bindings.
/// @see xcov
template <keel::usize N>
requires (N == 2u)
[[nodiscard]] inline ValueOut<N> xcov(const Value &x,
                                      const Value &arg2 = Value(),
                                      const Value &arg3 = Value(),
                                      const Value &arg4 = Value(),
                                      keel::Allocator *mr = nullptr)
{
    Value buf[N];
    xcov(x, arg2, arg3, arg4, keel::MutArrayRef<Value>(buf, N), mr);
    return moveValueOut<N>(buf);
}

// ── Digital Filtering ────────────────────────────────────────────────────────

/// @brief Direct-Form II Transposed (DF2T) rational IIR/FIR difference-equation filter.
///
/// Implements the rational transfer function
/// \f[
///   a_0\, y[n] = \sum_{k=0}^{M} b_k\, x[n-k] - \sum_{k=1}^{N} a_k\, y[n-k]
/// \f]
/// normalizing coefficients by \f$ a_0 \f$. Operates along the first non-singleton dimension of \p x
/// and threads optional initial delay conditions \p zi (`max(numel(b), numel(a)) - 1` entries
/// globally or per signal), emitting final delay state \p zf when two outputs are requested.
///
/// @param b     Non-empty numerator polynomial vector (numeric or logical).
/// @param a     Non-empty denominator polynomial vector with `a(1) != 0`.
/// @param x     Input signal vector or matrix (numeric or logical).
/// @param zi    Optional initial delay state vector/matrix (unset or `[]` uses zero state).
/// @param dim   Optional dimension selector (reserved for 5-arg call parity).
/// @param outs  Output slice of length 1 or 2 (`outs[0] = y`, optional `outs[1] = zf`).
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @throws numkit::Error  `numkit:filter:inputType`, `numkit:filter:notVector`, `numkit:filter:zeroLead`, `numkit:filter:invalidInitialConditions`, or `numkit:filter:tooManyOutputs`.
/// @see filtfilt, filter2
NUMKIT_DSP_API void filter(const Value &b,
                           const Value &a,
                           const Value &x,
                           const Value &zi,
                           const Value &dim,
                           keel::MutArrayRef<Value> outs,
                           keel::Allocator *mr = nullptr);

/// @overload
/// @param b    Numerator polynomial vector.
/// @param a    Denominator polynomial vector (`a(1) != 0`).
/// @param x    Input signal vector or matrix.
/// @param zi   Optional initial delay state.
/// @param dim  Optional dimension selector.
/// @param mr   Memory resource for output allocation (`nullptr` for process default).
/// @return     Filtered signal `y` matching \p x shape.
/// @throws numkit::Error  See multi-output overload.
[[nodiscard]] NUMKIT_DSP_API Value filter(const Value &b,
                                          const Value &a,
                                          const Value &x,
                                          const Value &zi = Value(),
                                          const Value &dim = Value(),
                                          keel::Allocator *mr = nullptr);

/// @brief Typed multi-output @ref filter returning `ValueOut<2>` (`[y, zf]`).
/// @tparam N   Output arity (must equal `2`).
/// @param b    Numerator polynomial vector.
/// @param a    Denominator polynomial vector (`a(1) != 0`).
/// @param x    Input signal vector or matrix.
/// @param zi   Optional initial delay state.
/// @param dim  Optional dimension selector.
/// @param mr   Memory resource for output allocation (`nullptr` for process default).
/// @return     Tuple `(y, zf)` supporting C++20 structured bindings.
/// @see filter
template <keel::usize N>
requires (N == 2u)
[[nodiscard]] inline ValueOut<N> filter(const Value &b,
                                        const Value &a,
                                        const Value &x,
                                        const Value &zi = Value(),
                                        const Value &dim = Value(),
                                        keel::Allocator *mr = nullptr)
{
    Value buf[N];
    filter(b, a, x, zi, dim, keel::MutArrayRef<Value>(buf, N), mr);
    return moveValueOut<N>(buf);
}

/// @brief Zero-phase forward-and-reverse DF2T digital filtering.
///
/// Filters \p x forward and backward through rational filter \f$ H(z) = B(z)/A(z) \f$ using
/// reflection padding of length \f$ 3(\max(n_b, n_a) - 1) \f$ and DC initial state matching to
/// suppress startup and ending transients. Cancels phase distortion (zero phase, squared magnitude
/// response). Complex inputs filter real and imaginary parts independently.
///
/// @param b   Numerator polynomial vector (real).
/// @param a   Denominator polynomial vector with `a(1) != 0`.
/// @param x   Input real or complex signal vector/matrix (length must exceed pad length).
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
/// @return    Zero-phase filtered signal with the same dimensions as \p x.
/// @throws numkit::Error  `numkit:filtfilt:zeroLead` or `numkit:filtfilt:tooShort` on invalid denominator or short input.
/// @see filter
[[nodiscard]] NUMKIT_DSP_API Value filtfilt(const Value &b,
                              const Value &a,
                              const Value &x,
                              keel::Allocator *mr = nullptr);

/// @brief Continuous-time transfer-function impulse response (`[h, tout, x] = impulse(b, a[, t])`).
///
/// Evaluates the partial-fraction time response of strictly-proper \f$ B(s)/A(s) \f$ on grid \p t
/// (returning \p h as an `N x 1` column vector and empty `tout`, `x`).
///
/// @param b     Numerator polynomial vector.
/// @param a     Denominator polynomial vector.
/// @param t     Optional time grid vector (default uniform grid on `[0, 10]`).
/// @param outs  Output slice `[h]`, `[h, tout]`, or `[h, tout, x]`.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
NUMKIT_DSP_API void impulse(const Value &b,
                            const Value &a,
                            const Value &t,
                            keel::MutArrayRef<Value> outs,
                            keel::Allocator *mr = nullptr);

/// @overload
/// @param b   Numerator polynomial vector.
/// @param a   Denominator polynomial vector.
/// @param t   Optional time grid vector.
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
/// @return    Impulse response column vector `h`.
[[nodiscard]] NUMKIT_DSP_API Value impulse(const Value &b,
                                           const Value &a,
                                           const Value &t = Value(),
                                           keel::Allocator *mr = nullptr);

/// @brief Typed multi-output @ref impulse returning `ValueOut<N>` (`[h]`, `[h, tout]`, or `[h, tout, x]`).
/// @tparam N   Output arity in `[1, 3]`.
/// @param b    Numerator polynomial vector.
/// @param a    Denominator polynomial vector.
/// @param t    Optional time grid vector.
/// @param mr   Memory resource for output allocation (`nullptr` for process default).
/// @return     Structured-binding tuple of impulse outputs.
template <keel::usize N>
requires (N >= 1u && N <= 3u)
[[nodiscard]] inline ValueOut<N> impulse(const Value &b,
                                         const Value &a,
                                         const Value &t = Value(),
                                         keel::Allocator *mr = nullptr)
{
    Value buf[N];
    impulse(b, a, t, keel::MutArrayRef<Value>(buf, N), mr);
    return moveValueOut<N>(buf);
}

// ── Windows & Level Metrics (stem::signal delegation) ───────────────────────

/// @brief Hann window vector of length \p l.
/// @param l      Non-negative window length.
/// @param sflag  Optional sampling flag (`"symmetric"` or `"periodic"`).
/// @param mr     Memory resource for output allocation (`nullptr` for process default).
/// @return       Column vector of length \p l (`DOUBLE`).
[[nodiscard]] NUMKIT_DSP_API Value hann(const Value &l, const Value &sflag = Value(), keel::Allocator *mr = nullptr);

/// @brief Hamming window vector of length \p l.
/// @param l      Non-negative window length.
/// @param sflag  Optional sampling flag (`"symmetric"` or `"periodic"`).
/// @param mr     Memory resource for output allocation (`nullptr` for process default).
/// @return       Column vector of length \p l (`DOUBLE`).
[[nodiscard]] NUMKIT_DSP_API Value hamming(const Value &l, const Value &sflag = Value(), keel::Allocator *mr = nullptr);

/// @brief Blackman window vector of length \p l.
/// @param l      Non-negative window length.
/// @param sflag  Optional sampling flag (`"symmetric"` or `"periodic"`).
/// @param mr     Memory resource for output allocation (`nullptr` for process default).
/// @return       Column vector of length \p l (`DOUBLE`).
[[nodiscard]] NUMKIT_DSP_API Value blackman(const Value &l, const Value &sflag = Value(), keel::Allocator *mr = nullptr);

/// @brief Named window generator (`"hann"`, `"hamming"`, `"blackman"`, `"bartlett"`, `"rectwin"`, `"flattopwin"`).
/// @param kind  Window name text.
/// @param l     Non-negative window length.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @return      Column vector of length \p l (`DOUBLE`).
[[nodiscard]] NUMKIT_DSP_API Value window(const Value &kind, const Value &l, keel::Allocator *mr = nullptr);

/// @brief Root-mean-square level along \p dim (or first non-singleton axis).
/// @param x    Real or complex numeric input.
/// @param dim  Optional 1-based dimension index.
/// @param mr   Memory resource for output allocation (`nullptr` for process default).
/// @return     RMS level array (`DOUBLE` or `SINGLE`).
[[nodiscard]] NUMKIT_DSP_API Value rms(const Value &x, const Value &dim = Value(), keel::Allocator *mr = nullptr);

/// @brief Convert decibels to linear magnitude (`10^(ydb / 20)`).
/// @param ydb  Input magnitude in dB.
/// @param mr   Memory resource for output allocation (`nullptr` for process default).
/// @return     Linear magnitude array.
[[nodiscard]] NUMKIT_DSP_API Value db2mag(const Value &ydb, keel::Allocator *mr = nullptr);

/// @brief Convert linear magnitude to decibels (`20 * log10(y)`).
/// @param y   Input linear magnitude (real or complex).
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
/// @return    Magnitude array in dB.
[[nodiscard]] NUMKIT_DSP_API Value mag2db(const Value &y, keel::Allocator *mr = nullptr);

/// @}

} // namespace numkit::dsp
