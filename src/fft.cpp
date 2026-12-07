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
#include <numkit/ops/coercions.hpp>
#include <numkit/ops/helpers.hpp>
#include <numkit/ops/parallel_for.hpp>
#include <numkit/value/argcheck.hpp>
#include <numkit/value/error.hpp>
#include <numkit/value/value.hpp>

namespace numkit::dsp {

namespace {

bool parseSymFlag(const Value &v, const char *fn)
{
    keel::String raw = v.toString();
    keel::String flag = raw.clone();
    flag.to_ascii_lower_in_place();
    if (flag == "symmetric") return true;
    if (flag == "nonsymmetric") return false;
    throw Error(keel::format("{}: unknown option '{}' (expected 'symmetric' or 'nonsymmetric')",
                             fn, raw),
                0, 0, fn, "", keel::format("numkit:{}:badOption", fn));
}

} // namespace

namespace detail {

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
                  keel::Allocator *mr, bool downgradeReal)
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

Value ifftSymmetricImpl(const Value &X, keel::i32 n, keel::i32 dim, keel::Allocator *mr)
{
    requireNumericOrLogical(X, "ifft", "X", 1);
    const auto &d = X.dims();
    if (d.ndim() > 2) {
        throw Error("ifft: the 'symmetric' option supports vectors and matrices only",
                    0, 0, "ifft", "", "numkit:ifft:symmetricNdims");
    }
    const keel::i32 useDim = (dim == 0) ? resolveDefaultDim(X) : dim;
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
    if (Xh.numel() == 0u)
        return fftAlongDim(Xh, L, useDim, /*dir=*/-1, mr);

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const keel::ArrayRef<keel::c64> xView = X.viewComplex(scratch);
    (void)keel::fft::enforce_hermitian_col_major<keel::f64>(
        xView, R, C, L, keel::as<keel::u8>(useDim - 1),
        keel::MutArrayRef<keel::c64>(Xh.complexDataMut(), Xh.numel()));

    Value Y = fftAlongDim(Xh, L, useDim, /*dir=*/-1, mr);
    if (!Y.isComplex()) return Y;
    Value re = Value::matrixUninit(Y.dims().rows(), Y.dims().cols(), ValueType::DOUBLE, mr);
    keel::vmath::real(Y.complexData(), re.doubleDataMut(), Y.numel());
    return re;
}

} // namespace detail

Value fft(const Value &x, const Value &n, const Value &dim, keel::Allocator *mr)
{
    keel::i32 nVal = -1;
    keel::i32 dimVal = 0;
    if (!n.isUnset() && !n.isEmpty()) {
        nVal = argcheck::expectedInteger(
            argcheck::expectedReal(n, 2, "n", "fft"), 2, "n", "fft");
    }
    if (!dim.isUnset())
        dimVal = argcheck::dimArg(dim, "fft");

    const keel::i32 maxDim = keel::max<keel::i32>(3, x.dims().ndim());
    if (dimVal < 0 || dimVal > maxDim || dimVal > Dims::kMaxRank)
        throw Error("fft: dim out of supported range", 0, 0, "fft", "", "numkit:fft:invalidDim");
    if (dimVal == 0) dimVal = detail::resolveDefaultDim(x);
    return detail::fftAlongDim(x, (nVal < 0) ? 0u : keel::as<keel::usize>(nVal),
                               dimVal, /*dir=*/1, mr);
}

Value ifft(const Value &X, const Value &arg2, const Value &arg3, const Value &arg4,
           keel::Allocator *mr)
{
    const Value *slots[3] = { &arg2, &arg3, &arg4 };
    keel::i32 last = -1;
    for (keel::i32 i = 0; i < 3; ++i) {
        if (!slots[i]->isUnset()) last = i;
    }

    bool symmetric = false;
    if (last >= 0 && (slots[last]->isChar() || slots[last]->isString())) {
        symmetric = parseSymFlag(*slots[last], "ifft");
        slots[last] = nullptr;
    } else if (!arg4.isUnset()) {
        throw Error("ifft: fourth argument must be 'symmetric' or 'nonsymmetric'",
                    0, 0, "ifft", "", "numkit:ifft:badOption");
    }

    const Value *nValPtr = (slots[0] && !slots[0]->isUnset()) ? slots[0] : nullptr;
    const Value *dimValPtr = (slots[1] && !slots[1]->isUnset()) ? slots[1] : nullptr;

    keel::i32 nVal = -1;
    keel::i32 dimVal = 0;
    if (nValPtr && !nValPtr->isEmpty()) {
        nVal = argcheck::expectedInteger(
            argcheck::expectedReal(*nValPtr, 2, "n", "ifft"), 2, "n", "ifft");
    }
    if (dimValPtr)
        dimVal = argcheck::dimArg(*dimValPtr, "ifft");

    const keel::i32 maxDim = keel::max<keel::i32>(3, X.dims().ndim());
    if (dimVal < 0 || dimVal > maxDim || dimVal > Dims::kMaxRank)
        throw Error("ifft: dim out of supported range", 0, 0, "ifft", "", "numkit:ifft:invalidDim");
    if (dimVal == 0) dimVal = detail::resolveDefaultDim(X);

    if (symmetric)
        return detail::ifftSymmetricImpl(X, nVal, dimVal, mr);
    return detail::fftAlongDim(X, (nVal < 0) ? 0u : keel::as<keel::usize>(nVal),
                               dimVal, /*dir=*/-1, mr);
}

} // namespace numkit::dsp
