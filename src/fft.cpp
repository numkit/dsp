// modules/dsp/src/fft.cpp
//
// 1-D FFT and IFFT (including 'symmetric' Hermitian reconstruction).

#include "dsp_internal.hpp"

#include <keel/arena.h>
#include <keel/complex.h>
#include <keel/core.h>
#include <keel/fft.h>
#include <keel/format.h>
#include <keel/math.h>
#include <keel/memory.h>
#include <keel/ref.h>
#include <keel/string.h>
#include <keel/vmath.h>

#include <numkit/dsp.hpp>
#if defined(NUMKIT_WITH_THREADS)
#include <keel/thread_pool.h>
#endif
#include <numkit/value/argcheck.hpp>
#include <numkit/value/broadcast.hpp>
#include <numkit/value/coercions.hpp>
#include <numkit/value/error.hpp>
#include <numkit/value/value.hpp>
#include <numkit/value/value_factory.hpp>

namespace numkit::dsp {

namespace detail {

Value downgradeComplexIfAllReal(Value &&result, keel::Allocator *mr)
{
    const keel::usize total = result.numel();
    if (total == 0u) return numkit::createLikeUninit(result, ValueType::DOUBLE, mr);
    const keel::c64 *srcCx = result.data<keel::c64>();
    if (keel::vmath::max_abs_imag(srcCx, total) > 1e-10)
        return keel::move(result);

    Value realOut = numkit::createLikeUninit(result, ValueType::DOUBLE, mr);
    keel::f64 *dstRe = realOut.dataMut<keel::f64>();
#if defined(NUMKIT_WITH_THREADS)
    keel::parallel_for(total, 65536u,
        [=](keel::usize beg, keel::usize end) {
            keel::vmath::real(srcCx + beg, dstRe + beg, end - beg);
        }, numkit::kElementwiseMaxWorkers);
#else
    keel::vmath::real(srcCx, dstRe, total);
#endif
    return realOut;
}

void fftAlongDimInPlaceComplex(Value &y, keel::i32 dim, keel::i32 dir, keel::Allocator *mr)
{
    const Dims &d = y.dims();
    const keel::i32 rank = keel::max<keel::i32>(dim, d.ndim());
    keel::usize dimsArr[Dims::kMaxRank];
    d.toPaddedArray(keel::MutArrayRef<keel::usize>(dimsArr, keel::as<keel::usize>(rank)), 1u);
    const keel::usize axisLen = dimsArr[dim - 1];
    if (axisLen <= 1u || y.numel() == 0u) return;

    const auto layoutRes = keel::fft::FftBatchLayout::from_col_major(
        keel::ArrayRef<keel::usize>(dimsArr, keel::as<keel::usize>(rank)),
        keel::as<keel::usize>(dim - 1), axisLen, axisLen);
    if (!layoutRes.is_ok())
        throw Error("fft: invalid batch layout", 0, 0, "fft", "", "numkit:fft:invalidLayout");

    keel::c64 *buf = y.dataMut<keel::c64>();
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
                  keel::Allocator *mr, bool downgradeReal, bool preserveSingle)
{
    const bool wantSingle = preserveSingle
        && (x_in.type() == ValueType::SINGLE || x_in.type() == ValueType::COMPLEX_SINGLE);
    const Value x = numkit::coerce::widenToFloat64(x_in, mr);
    const auto &d = x.dims();
    const keel::i32 rank = keel::max<keel::i32>(dim, d.ndim());

    keel::usize inDims[Dims::kMaxRank];
    d.toPaddedArray(keel::MutArrayRef<keel::usize>(inDims, keel::as<keel::usize>(rank)), 1u);

    const keel::usize axisLen = inDims[dim - 1];
    const keel::usize outAxisLen = (N_req == 0u) ? axisLen : N_req;
    if (axisLen <= 1u && outAxisLen > 1u) {
        throw Error("fft: extending dimension beyond ndims is not supported when the axis length is 1",
                    0, 0, "fft", "", "numkit:fft:extendDim");
    }
    const Dims outShape = d.withDim(dim - 1, outAxisLen);

    if (x.numel() == 0u || outShape.numel() == 0u) {
        const ValueType emptyVt = x.isComplex()
            ? (wantSingle ? ValueType::COMPLEX_SINGLE : ValueType::COMPLEX)
            : (wantSingle ? ValueType::SINGLE : ValueType::DOUBLE);
        return numkit::createForDims(outShape, emptyVt, mr);
    }

    Value result = numkit::createForDimsUninit(outShape, ValueType::COMPLEX, mr);
    const auto layoutRes = keel::fft::FftBatchLayout::from_col_major(
        keel::ArrayRef<keel::usize>(inDims, keel::as<keel::usize>(rank)),
        keel::as<keel::usize>(dim - 1), outAxisLen, outAxisLen);
    if (!layoutRes.is_ok())
        throw Error("fft: invalid batch layout", 0, 0, "fft", "", "numkit:fft:invalidLayout");
    const auto &layout = *layoutRes;

    keel::MutArrayRef<keel::c64> dstRef(result.dataMut<keel::c64>(), result.numel());
    keel::Error fftErr;
    if (x.isComplex()) {
        const auto kdir = (dir == +1) ? keel::fft::FftDirection::Forward
                                      : keel::fft::FftDirection::Inverse;
        fftErr = keel::fft::fft_batch(
            keel::ArrayRef<keel::c64>(x.data<keel::c64>(), x.numel()),
            layout, kdir, keel::fft::FftNormalization::Backward, dstRef, mr);
    } else if (dir == +1) {
        fftErr = keel::fft::fft_batch_real(
            keel::ArrayRef<keel::f64>(x.data<keel::f64>(), x.numel()),
            layout, keel::fft::FftNormalization::Backward, dstRef, mr);
    } else {
        fftErr = keel::fft::fft_batch_real(
            keel::ArrayRef<keel::f64>(x.data<keel::f64>(), x.numel()),
            layout, keel::fft::FftNormalization::None, dstRef, mr);
        if (fftErr.is_ok()) {
            const keel::f64 invN = 1.0 / keel::as<keel::f64>(outAxisLen);
            keel::c64 *out = result.dataMut<keel::c64>();
            const keel::usize total = result.numel();
#if defined(NUMKIT_WITH_THREADS)
            keel::parallel_for(total, 65536u,
                [=](keel::usize beg, keel::usize end) {
                    keel::vmath::conj_scale(out + beg, invN, out + beg, end - beg);
                }, numkit::kElementwiseMaxWorkers);
#else
            keel::vmath::conj_scale(out, invN, out, total);
#endif
        }
    }
    if (!fftErr.is_ok())
        throw Error("fft: batch transform failed", 0, 0, "fft", "", "numkit:fft:failed");

    Value out = (dir == -1 && downgradeReal)
        ? downgradeComplexIfAllReal(keel::move(result), mr)
        : keel::move(result);
    return numkit::coerce::narrowDoubleToSingleIf(out, wantSingle, mr);
}

Value ifftSymmetricImpl(const Value &X, keel::i32 n, keel::i32 dim, keel::Allocator *mr)
{
    const bool wantSingle = (X.type() == ValueType::SINGLE || X.type() == ValueType::COMPLEX_SINGLE);
    argcheck::requireNumericOrLogical(X, "ifft", "X", 1);
    const auto &d = X.dims();
    if (d.ndim() > 2) {
        throw Error("ifft: the 'symmetric' option supports vectors and matrices only",
                    0, 0, "ifft", "", "numkit:ifft:symmetricNdims");
    }
    const keel::i32 useDim = (dim == 0) ? X.dims().firstNonSingletonDim() : dim;
    if (useDim != 1 && useDim != 2) {
        throw Error("ifft: the 'symmetric' option supports dim 1 or 2",
                    0, 0, "ifft", "", "numkit:ifft:symmetricDim");
    }

    const keel::usize R = d.rows(), C = d.cols();
    const keel::usize origLen = (useDim == 1) ? R : C;
    const keel::usize L = (n > 0) ? keel::as<keel::usize>(n) : origLen;
    const keel::usize outR = (useDim == 1) ? L : R;
    const keel::usize outC = (useDim == 1) ? C : L;
    Value Xh = Value::matrixUninit(outR, outC, ValueType::COMPLEX, mr);
    if (Xh.numel() == 0u) {
        Value emptyOut = fftAlongDim(Xh, L, useDim, /*dir=*/-1, mr, true, /*preserveSingle=*/false);
        return numkit::coerce::narrowDoubleToSingleIf(emptyOut, wantSingle, mr);
    }

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const keel::ArrayRef<keel::c64> xView = coerce::viewComplex(X, scratch);
    keel::discard(keel::fft::enforce_hermitian_col_major<keel::f64>(
        xView, R, C, L, keel::as<keel::u8>(useDim - 1),
        keel::MutArrayRef<keel::c64>(Xh.dataMut<keel::c64>(), Xh.numel())));

    Value Y = fftAlongDim(Xh, L, useDim, /*dir=*/-1, mr, true, /*preserveSingle=*/false);
    if (!Y.isComplex()) return numkit::coerce::narrowDoubleToSingleIf(Y, wantSingle, mr);
    Value re = Value::matrixUninit(Y.dims().rows(), Y.dims().cols(), ValueType::DOUBLE, mr);
    keel::vmath::real(Y.data<keel::c64>(), re.dataMut<keel::f64>(), Y.numel());
    return numkit::coerce::narrowDoubleToSingleIf(re, wantSingle, mr);
}

} // namespace detail

Value fft(const Value &x, const Value &n, const Value &dim, keel::Allocator *mr)
{
    bool hasN = false;
    keel::i32 nVal = -1;
    keel::i32 dimVal = 0;
    if (!n.isUnset() && !n.isEmpty()) {
        nVal = argcheck::expectedInteger(
            argcheck::expectedReal(n, 2, "n", "fft"), 2, "n", "fft");
        if (nVal < 0)
            throw Error("fft: FFT length n must be a nonnegative integer", 0, 0, "fft", "", "numkit:fft:badN");
        hasN = true;
    }
    if (!dim.isUnset() && !dim.isEmpty())
        dimVal = argcheck::dimArg(dim, "fft");

    const keel::i32 maxDim = keel::max<keel::i32>(3, x.dims().ndim());
    if (dimVal < 0 || dimVal > maxDim || dimVal > Dims::kMaxRank)
        throw Error("fft: dim out of supported range", 0, 0, "fft", "", "numkit:fft:invalidDim");
    if (dimVal == 0) dimVal = x.dims().firstNonSingletonDim();
    if (hasN && nVal == 0) {
        const bool wantSingle = (x.type() == ValueType::SINGLE || x.type() == ValueType::COMPLEX_SINGLE);
        const ValueType emptyVt = x.isComplex()
            ? (wantSingle ? ValueType::COMPLEX_SINGLE : ValueType::COMPLEX)
            : (wantSingle ? ValueType::SINGLE : ValueType::DOUBLE);
        return numkit::createForDims(x.dims().withDim(dimVal - 1, 0u), emptyVt, mr);
    }
    return detail::fftAlongDim(x, (nVal < 0) ? 0u : keel::as<keel::usize>(nVal),
                               dimVal, /*dir=*/1, mr);
}

Value ifft(const Value &X, const Value &arg2, const Value &arg3, const Value &arg4,
           keel::Allocator *mr)
{
    bool symmetric = false;
    keel::i32 nVal = -1;
    keel::i32 dimVal = 0;

    argcheck::SlotParser slots("ifft", 2u, arg2, arg3, arg4);
    slots.consumeTrailingEnum(symmetric, detail::kSymmetricChoices, "symflag", "badOption", false);
    const bool hasN = slots.optionalInt(nVal, "n", 0.0, "badN");
    if (const Value *dimPtr = slots.consumeIfPresent(/*treatEmptyAsOmitted=*/false))
        dimVal = argcheck::dimArg(*dimPtr, "ifft");
    slots.expectEnd("badOption");

    const keel::i32 maxDim = keel::max<keel::i32>(3, X.dims().ndim());
    if (dimVal < 0 || dimVal > maxDim || dimVal > Dims::kMaxRank)
        throw Error("ifft: dim out of supported range", 0, 0, "ifft", "", "numkit:ifft:invalidDim");
    if (dimVal == 0) dimVal = X.dims().firstNonSingletonDim();

    if (hasN && nVal == 0) {
        const bool wantSingle = (X.type() == ValueType::SINGLE || X.type() == ValueType::COMPLEX_SINGLE);
        const ValueType emptyVt = symmetric
            ? (wantSingle ? ValueType::SINGLE : ValueType::DOUBLE)
            : (X.isComplex() ? (wantSingle ? ValueType::COMPLEX_SINGLE : ValueType::COMPLEX)
                             : (wantSingle ? ValueType::SINGLE : ValueType::DOUBLE));
        return numkit::createForDims(X.dims().withDim(dimVal - 1, 0u), emptyVt, mr);
    }
    if (symmetric)
        return detail::ifftSymmetricImpl(X, nVal, dimVal, mr);
    return detail::fftAlongDim(X, (nVal < 0) ? 0u : keel::as<keel::usize>(nVal),
                               dimVal, /*dir=*/-1, mr);
}

} // namespace numkit::dsp
