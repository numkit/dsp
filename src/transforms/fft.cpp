// ops/src/signal/transforms/fft.cpp
//
// Thin Value wrappers for 1-D / 2-D / N-D FFT, IFFT, CZT, and interpft,
// delegating all transform and Hermitian/resampling kernels to keel::fft & stem::signal.

#include <keel/arena.h>
#include <keel/array.h>
#include <keel/complex.h>
#include <keel/core.h>
#include <keel/fft.h>
#include <keel/math.h>
#include <keel/memory.h>
#include <keel/ref.h>
#include <keel/vmath.h>
#include <stem/signal.h>

#include <numkit/dsp/detail/signal_detail.hpp>
#include <numkit/dsp/fft.hpp>
#include <numkit/ops/helpers.hpp>
#include <numkit/ops/parallel_for.hpp>
#include <numkit/ops/slice_iter.hpp>
#include <numkit/value/error.hpp>
#include <numkit/value/value.hpp>

namespace numkit::signal {

namespace {

Value downgradeComplexIfAllReal(Value &&result, keel::Allocator *mr)
{
    const keel::usize total = result.numel();
    if (total == 0u) return ops::createLikeUninit(result, ValueType::DOUBLE, mr);
    const keel::c64 *srcCx = result.complexData();
    if (keel::vmath::max_abs_imag(srcCx, total) > 1e-10)
        return keel::move(result);

    Value realOut = ops::createLikeUninit(result, ValueType::DOUBLE, mr);
    keel::f64 *dstRe = realOut.doubleDataMut();
    numkit::detail::parallel_for(total, 65536u,
        [=](keel::usize beg, keel::usize end) {
            keel::vmath::real(srcCx + beg, dstRe + beg, end - beg);
        }, numkit::detail::kElementwiseMaxWorkers);
    return realOut;
}

void fftAlongDimInPlaceComplex(Value &y, keel::i32 dim, keel::i32 dir, keel::Allocator *mr)
{
    const Dims &d = y.dims();
    const keel::i32 rank = keel::max<keel::i32>(dim, d.ndim());
    keel::usize dimsArr[Dims::kMaxRank];
    for (keel::i32 k = 0; k < rank; ++k)
        dimsArr[k] = (k < d.ndim()) ? d.dim(k) : 1u;
    const keel::usize axisLen = dimsArr[dim - 1];
    if (axisLen <= 1u || y.numel() == 0u) return;

    const auto layoutRes = keel::fft::FftBatchLayout::from_col_major(
        keel::ArrayRef<keel::usize>(dimsArr, keel::as<keel::usize>(rank)),
        keel::as<keel::usize>(dim - 1), axisLen, axisLen);
    if (!layoutRes.is_ok())
        throw Error("fft: invalid batch layout", 0, 0, "fft", "", "numkit:fft:invalidLayout");

    keel::c64 *buf = y.complexDataMut();
    const keel::usize n = y.numel();
    const auto kdir = (dir == +1) ? keel::fft::FftDirection::Forward
                                  : keel::fft::FftDirection::Inverse;
    if (!keel::fft::fft_batch(
            keel::ArrayRef<keel::c64>(buf, n), *layoutRes, kdir,
            keel::fft::FftNormalization::Backward,
            keel::MutArrayRef<keel::c64>(buf, n), mr).is_ok()) {
        throw Error("fft: batch transform failed", 0, 0, "fft", "", "numkit:fft:failed");
    }
}

Value fftAlongDim(const Value &x_in, keel::usize N_req, keel::i32 dim, keel::i32 dir,
                  keel::Allocator *mr, bool downgradeReal = true)
{
    Value xPromoted;
    const bool needsPromote = (x_in.type() != ValueType::DOUBLE && !x_in.isComplex());
    if (needsPromote) xPromoted = ops::toDoubleArray(x_in, mr);
    const Value &x = needsPromote ? xPromoted : x_in;
    const auto &d = x.dims();
    const keel::i32 rank = keel::max<keel::i32>(dim, d.ndim());

    keel::usize inDims[Dims::kMaxRank];
    keel::usize outDims[Dims::kMaxRank];
    for (keel::i32 k = 0; k < rank; ++k) {
        inDims[k] = (k < d.ndim()) ? d.dim(k) : 1u;
        outDims[k] = inDims[k];
    }

    const keel::usize axisLen = inDims[dim - 1];
    const keel::usize outAxisLen = (N_req > 0u) ? N_req : axisLen;
    if (axisLen <= 1u && outAxisLen > 1u) {
        throw Error("fft: extending dimension beyond ndims is not supported when the axis length is 1",
                    0, 0, "fft", "", "numkit:fft:extendDim");
    }
    outDims[dim - 1] = outAxisLen;
    const Dims outShape(outDims, rank);

    bool anyZero = (x.numel() == 0u);
    for (keel::i32 k = 0; k < rank; ++k) {
        if (outDims[k] == 0u) anyZero = true;
    }
    if (anyZero)
        return ops::createForDims(outShape, (dir == -1) ? ValueType::DOUBLE : ValueType::COMPLEX, mr);

    Value result = ops::createForDimsUninit(outShape, ValueType::COMPLEX, mr);
    const auto layoutRes = keel::fft::FftBatchLayout::from_col_major(
        keel::ArrayRef<keel::usize>(inDims, keel::as<keel::usize>(rank)),
        keel::as<keel::usize>(dim - 1), outAxisLen, outAxisLen);
    if (!layoutRes.is_ok())
        throw Error("fft: invalid batch layout", 0, 0, "fft", "", "numkit:fft:invalidLayout");
    const auto &layout = *layoutRes;

    keel::MutArrayRef<keel::c64> dstRef(result.complexDataMut(), result.numel());
    keel::Error fftErr;
    if (x.isComplex()) {
        const auto kdir = (dir == +1) ? keel::fft::FftDirection::Forward
                                      : keel::fft::FftDirection::Inverse;
        fftErr = keel::fft::fft_batch(
            keel::ArrayRef<keel::c64>(x.complexData(), x.numel()),
            layout, kdir, keel::fft::FftNormalization::Backward, dstRef, mr);
    } else if (dir == +1) {
        fftErr = keel::fft::fft_batch_real(
            keel::ArrayRef<keel::f64>(x.doubleData(), x.numel()),
            layout, keel::fft::FftNormalization::Backward, dstRef, mr);
    } else {
        fftErr = keel::fft::fft_batch_real(
            keel::ArrayRef<keel::f64>(x.doubleData(), x.numel()),
            layout, keel::fft::FftNormalization::None, dstRef, mr);
        if (fftErr.is_ok()) {
            const keel::f64 invN = 1.0 / keel::as<keel::f64>(outAxisLen);
            keel::c64 *out = result.complexDataMut();
            const keel::usize total = result.numel();
            numkit::detail::parallel_for(total, 65536u,
                [=](keel::usize beg, keel::usize end) {
                    keel::vmath::conj_scale(out + beg, invN, out + beg, end - beg);
                }, numkit::detail::kElementwiseMaxWorkers);
        }
    }
    if (!fftErr.is_ok())
        throw Error("fft: batch transform failed", 0, 0, "fft", "", "numkit:fft:failed");

    if (dir == -1 && downgradeReal)
        return downgradeComplexIfAllReal(keel::move(result), mr);
    return result;
}

inline keel::i32 resolveDefaultDim(const Value &x)
{
    const auto &d = x.dims();
    for (keel::i32 k = 0; k < d.ndim(); ++k) {
        if (d.dim(k) > 1u) return k + 1;
    }
    return 1;
}

inline keel::i32 effectiveNdim(const Value &X)
{
    return keel::max<keel::i32>(2, X.dims().ndim());
}

Value fftnImpl(const Value &X, keel::ArrayRef<keel::usize> sz, keel::i32 dir, keel::Allocator *mr)
{
    if (X.isEmpty()) return X;
    const keel::i32 ndim = keel::max<keel::i32>(effectiveNdim(X), keel::as<keel::i32>(sz.size()));
    if (ndim > Dims::kMaxRank || sz.size() > keel::as<keel::usize>(effectiveNdim(X)))
        throw Error("fftn: size vector length exceeds ndims(X)", 0, 0, "fftn", "", "numkit:fftn:badSize");

    const keel::usize n0 = (sz.size() >= 1u) ? sz[0] : 0u;
    Value Y = fftAlongDim(X, n0, 1, dir, mr, /*downgradeReal=*/false);
    for (keel::i32 d = 2; d <= ndim; ++d) {
        if (Y.numel() == 0u) break;
        const keel::usize reqN = (keel::as<keel::usize>(d) <= sz.size()) ? sz[keel::as<keel::usize>(d - 1)] : 0u;
        const keel::usize curN = (d <= Y.dims().ndim()) ? Y.dims().dim(d - 1) : 1u;
        if (Y.isComplex() && (reqN == 0u || reqN == curN)) {
            fftAlongDimInPlaceComplex(Y, d, dir, mr);
        } else {
            Y = fftAlongDim(Y, reqN, d, dir, mr, /*downgradeReal=*/false);
        }
    }
    if (dir == -1 && Y.isComplex())
        return downgradeComplexIfAllReal(keel::move(Y), mr);
    return Y;
}

} // namespace

Value fft(const Value &x, keel::i32 n, keel::i32 dim, keel::Allocator *mr)
{
    const keel::i32 maxDim = keel::max<keel::i32>(3, x.dims().ndim());
    if (dim < 0 || dim > maxDim || dim > Dims::kMaxRank)
        throw Error("fft: dim out of supported range", 0, 0, "fft", "", "numkit:fft:invalidDim");
    if (dim == 0) dim = resolveDefaultDim(x);
    return fftAlongDim(x, (n < 0) ? 0u : keel::as<keel::usize>(n), dim, /*dir=*/1, mr);
}

Value ifft(const Value &X, keel::i32 n, keel::i32 dim, keel::Allocator *mr)
{
    const keel::i32 maxDim = keel::max<keel::i32>(3, X.dims().ndim());
    if (dim < 0 || dim > maxDim || dim > Dims::kMaxRank)
        throw Error("ifft: dim out of supported range", 0, 0, "ifft", "", "numkit:ifft:invalidDim");
    if (dim == 0) dim = resolveDefaultDim(X);
    return fftAlongDim(X, (n < 0) ? 0u : keel::as<keel::usize>(n), dim, /*dir=*/-1, mr);
}

Value ifftSymmetric(const Value &X, keel::i32 n, keel::i32 dim, keel::Allocator *mr)
{
    detail::requireNumericOrLogicalInput(X, "ifft", "X", 1);
    const auto &d = X.dims();
    if (d.ndim() > 2)
        throw Error("ifft: the 'symmetric' option supports vectors and matrices only",
                    0, 0, "ifft", "", "numkit:ifft:symmetricNdims");
    const keel::i32 useDim = (dim == 0) ? resolveDefaultDim(X) : dim;
    if (useDim != 1 && useDim != 2)
        throw Error("ifft: the 'symmetric' option supports dim 1 or 2",
                    0, 0, "ifft", "", "numkit:ifft:symmetricDim");

    const keel::usize R = d.rows(), C = d.cols();
    const keel::usize origLen = (useDim == 1) ? R : C;
    const keel::usize L = (n > 0) ? keel::as<keel::usize>(n) : origLen;
    const keel::usize outR = (useDim == 1) ? L : R;
    const keel::usize outC = (useDim == 1) ? C : L;
    Value Xh = Value::matrixUninit(outR, outC, ValueType::COMPLEX, mr);
    if (Xh.numel() == 0u) return ifft(Xh, keel::as<keel::i32>(L), useDim, mr);

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const keel::ArrayRef<keel::c64> xView = X.viewComplex(scratch);
    (void)keel::fft::enforce_hermitian_col_major<keel::f64>(
        xView, R, C, L, keel::as<keel::u8>(useDim - 1),
        keel::MutArrayRef<keel::c64>(Xh.complexDataMut(), Xh.numel()));

    Value Y = ifft(Xh, keel::as<keel::i32>(L), useDim, mr);
    if (!Y.isComplex()) return Y;
    Value re = Value::matrixUninit(Y.dims().rows(), Y.dims().cols(), ValueType::DOUBLE, mr);
    keel::vmath::real(Y.complexData(), re.doubleDataMut(), Y.numel());
    return re;
}

Value ifft2Symmetric(const Value &X, keel::Allocator *mr)
{
    const auto &d = X.dims();
    if (d.ndim() > 2)
        throw Error("ifft2: the 'symmetric' option supports 2-D inputs only",
                    0, 0, "ifft2", "", "numkit:ifft2:symmetricNdims");
    const keel::usize R = d.rows(), C = d.cols();
    Value y = X;
    if (C > 1) y = ifftSymmetric(y, -1, 2, mr);
    if (R > 1) y = ifftSymmetric(y, -1, 1, mr);
    if (R <= 1 && C <= 1)
        return Value::scalar(X.elemAsComplex(0).real(), mr);
    return y;
}

Value fft2(const Value &X, keel::i32 m, keel::i32 n, keel::Allocator *mr)
{
    const keel::usize M = (m < 0) ? 0u : keel::as<keel::usize>(m);
    const keel::usize N = (n < 0) ? 0u : keel::as<keel::usize>(n);
    Value Y = fftAlongDim(X, M, 1, /*dir=*/1, mr, /*downgradeReal=*/false);
    if (Y.isEmpty() || Y.numel() == 0u) return Y;
    const keel::usize curCols = (Y.dims().ndim() >= 2) ? Y.dims().dim(1) : 1u;
    if (Y.isComplex() && (N == 0u || N == curCols)) {
        fftAlongDimInPlaceComplex(Y, 2, /*dir=*/1, mr);
        return Y;
    }
    return fftAlongDim(Y, N, 2, /*dir=*/1, mr, /*downgradeReal=*/false);
}

Value ifft2(const Value &X, keel::i32 m, keel::i32 n, keel::Allocator *mr)
{
    const keel::usize M = (m < 0) ? 0u : keel::as<keel::usize>(m);
    const keel::usize N = (n < 0) ? 0u : keel::as<keel::usize>(n);
    Value Y = fftAlongDim(X, M, 1, /*dir=*/-1, mr, /*downgradeReal=*/false);
    if (Y.isEmpty() || Y.numel() == 0u) return Y;
    const keel::usize curCols = (Y.dims().ndim() >= 2) ? Y.dims().dim(1) : 1u;
    if (Y.isComplex() && (N == 0u || N == curCols)) {
        fftAlongDimInPlaceComplex(Y, 2, /*dir=*/-1, mr);
        return downgradeComplexIfAllReal(keel::move(Y), mr);
    }
    return fftAlongDim(Y, N, 2, /*dir=*/-1, mr, /*downgradeReal=*/true);
}

Value fftn(const Value &X, keel::ArrayRef<keel::usize> sz, keel::Allocator *mr)
{
    return fftnImpl(X, sz, /*dir=*/1, mr);
}

Value ifftn(const Value &X, keel::ArrayRef<keel::usize> sz, keel::Allocator *mr)
{
    return fftnImpl(X, sz, /*dir=*/-1, mr);
}

Value czt(const Value &x, keel::i32 m, keel::c64 w, keel::c64 a, keel::Allocator *mr)
{
    detail::requireFloatInput(x, "czt");
    if (x.isEmpty() || m <= 0) return Value::complexMatrix(0, 0, mr);
    const keel::usize M = keel::as<keel::usize>(m);
    const auto &d = x.dims();
    const keel::usize R = d.rows(), C = d.cols();

    keel::ArenaTemp arena = keel::get_scratch(mr);
    const keel::ArrayRef<keel::c64> xView = x.viewComplex(arena);
    if ((R == 1 || C == 1) && !d.is3D()) {
        const keel::usize N = x.numel();
        Value out = (R == 1) ? Value::complexMatrix(1, M, mr) : Value::complexMatrix(M, 1, mr);
        (void)stem::signal::czt(xView.slice(0, N), M, w, a,
                                keel::MutArrayRef<keel::c64>(out.complexDataMut(), M), arena.allocator());
        return out;
    }

    const keel::i32 nd = d.ndim();
    keel::usize outDims[Dims::kMaxRank];
    outDims[0] = M;
    for (keel::i32 i = 1; i < nd; ++i) outDims[i] = d.dim(i);
    Value out = (nd <= 2) ? Value::complexMatrix(M, C, mr)
                          : Value::matrixND(outDims, nd, ValueType::COMPLEX, mr);
    const keel::usize nCols = (R > 0u) ? (x.numel() / R) : 0u;
    if (nCols > 0u) {
        (void)stem::signal::czt_batch(
            keel::MatRef<keel::c64>(xView, R, nCols), M, w, a,
            keel::MutMatRef<keel::c64>({out.complexDataMut(), M * nCols}, M, nCols),
            arena.allocator());
    }
    return out;
}

Value interpft(const Value &x, keel::i32 n, keel::i32 dim, keel::Allocator *mr)
{
    if (n <= 0)
        throw Error("interpft: output length n must be positive", 0, 0, "interpft", "", "numkit:interpft:badN");
    if (dim < 0 || dim > 3)
        throw Error("interpft: dim must be 0 (auto), 1, 2, or 3", 0, 0, "interpft", "", "numkit:interpft:badDim");

    const auto &d = x.dims();
    keel::i32 useDim = (dim == 0) ? resolveDefaultDim(x) : dim;
    keel::usize mLen = 1u;
    if      (useDim == 1) mLen = d.rows();
    else if (useDim == 2) mLen = d.cols();
    else if (useDim == 3) mLen = d.pages();
    if (mLen == 0u || keel::as<keel::usize>(n) == mLen) return x;
    if (useDim > 2 || d.ndim() > 2)
        throw Error("interpft: dim 3 / N-D inputs not yet supported",
                    0, 0, "interpft", "", "numkit:interpft:dimUnsupported");

    const keel::usize nOut = keel::as<keel::usize>(n);
    const keel::usize rOut = (useDim == 1) ? nOut : d.rows();
    const keel::usize cOut = (useDim == 1) ? d.cols() : nOut;
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    Value Y = Value::complexMatrix(rOut, cOut, mr);
    (void)stem::signal::interpft_2d(
        x.viewMatComplex(scratch), nOut, keel::as<keel::u8>(useDim - 1),
        keel::MutMatRef<keel::c64>({Y.complexDataMut(), rOut * cOut}, rOut, cOut),
        scratch.allocator());
    return downgradeComplexIfAllReal(keel::move(Y), mr);
}

} // namespace numkit::signal
