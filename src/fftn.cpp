// modules/dsp/src/fftn.cpp
//
// 2-D and N-D FFT / IFFT.

#include "dsp_internal.hpp"

#include <keel/arena.h>
#include <keel/array.h>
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
#include <numkit/value/coercions.hpp>
#include <numkit/value/argcheck.hpp>
#include <numkit/value/error.hpp>
#include <numkit/value/value.hpp>
#include <numkit/value/value_factory.hpp>

namespace numkit::dsp {

namespace {

Value fft2Impl(const Value &X, keel::i32 m, keel::i32 n, keel::i32 dir, keel::Allocator *mr)
{
    const bool wantSingle = (X.type() == ValueType::SINGLE || X.type() == ValueType::COMPLEX_SINGLE);
    if (m == 0 || n == 0) {
        const Dims &xd = X.dims();
        Dims outDims = xd.withDim(0, (m >= 0) ? keel::as<keel::usize>(m) : xd.rows());
        outDims = outDims.withDim(1, (n >= 0) ? keel::as<keel::usize>(n) : xd.cols());
        const ValueType emptyVt = (dir == -1)
            ? (wantSingle ? ValueType::SINGLE : ValueType::DOUBLE)
            : (wantSingle ? ValueType::COMPLEX_SINGLE : ValueType::COMPLEX);
        return numkit::createForDims(outDims, emptyVt, mr);
    }
    const keel::usize M = (m < 0) ? 0u : keel::as<keel::usize>(m);
    const keel::usize N = (n < 0) ? 0u : keel::as<keel::usize>(n);
    Value Y = detail::fftAlongDim(X, M, 1, dir, mr, /*downgradeReal=*/false, /*preserveSingle=*/false);
    if (Y.isEmpty() || Y.numel() == 0u)
        return numkit::coerce::narrowDoubleToSingleIf(Y, wantSingle, mr);
    const keel::usize curCols = (Y.dims().ndim() >= 2) ? Y.dims().dim(1) : 1u;
    if (Y.isComplex() && (N == 0u || N == curCols)) {
        detail::fftAlongDimInPlaceComplex(Y, 2, dir, mr);
        Value out = (dir == -1) ? detail::downgradeComplexIfAllReal(keel::move(Y), mr) : keel::move(Y);
        return numkit::coerce::narrowDoubleToSingleIf(out, wantSingle, mr);
    }
    Value out = detail::fftAlongDim(Y, N, 2, dir, mr, /*downgradeReal=*/(dir == -1), /*preserveSingle=*/false);
    return numkit::coerce::narrowDoubleToSingleIf(out, wantSingle, mr);
}

Value ifft2SymmetricImpl(const Value &X, keel::i32 mVal, keel::i32 nVal, keel::Allocator *mr)
{
    const bool wantSingle = (X.type() == ValueType::SINGLE || X.type() == ValueType::COMPLEX_SINGLE);
    if (X.dims().ndim() > 2) {
        throw Error("ifft2: the 'symmetric' option supports 2-D inputs only",
                    0, 0, "ifft2", "", "numkit:ifft2:symmetricNdims");
    }
    const auto &d = X.dims();
    const keel::usize R = d.rows(), C = d.cols();
    const keel::usize outR = (mVal > 0) ? keel::as<keel::usize>(mVal) : R;
    const keel::usize outC = (nVal > 0) ? keel::as<keel::usize>(nVal) : C;
    Value Xh = Value::matrixUninit(outR, outC, ValueType::COMPLEX, mr);
    if (Xh.numel() == 0u) {
        Value emptyOut = fft2Impl(Xh, mVal, nVal, /*dir=*/-1, mr);
        return numkit::coerce::narrowDoubleToSingleIf(emptyOut, wantSingle, mr);
    }
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const keel::ArrayRef<keel::c64> xView = coerce::viewComplex(X, scratch);
    keel::discard(keel::fft::enforce_hermitian_2d_col_major<keel::f64>(
        xView, R, C, outR, outC,
        keel::MutArrayRef<keel::c64>(Xh.dataMut<keel::c64>(), Xh.numel())));
    Value y = fft2Impl(Xh, mVal, nVal, /*dir=*/-1, mr);
    if (!y.isComplex()) return numkit::coerce::narrowDoubleToSingleIf(y, wantSingle, mr);
    Value re = Value::matrixUninit(y.dims().rows(), y.dims().cols(), ValueType::DOUBLE, mr);
    keel::vmath::real(y.data<keel::c64>(), re.dataMut<keel::f64>(), y.numel());
    return numkit::coerce::narrowDoubleToSingleIf(re, wantSingle, mr);
}

void extractSizeArg(const Value &v, keel::StringRef fn, keel::StringRef id, keel::Array<keel::usize> &dst,
                    keel::Allocator *mr)
{
    argcheck::requireNumericOrLogical(v, fn, "sz", 2);
    argcheck::extractPositiveSizeVector(v, fn, id, dst, mr);
}

Value fftnImpl(const Value &X, keel::ArrayRef<keel::usize> sz, keel::i32 dir, keel::StringRef fn,
               keel::StringRef badSizeId, keel::Allocator *mr)
{
    if (X.isEmpty()) return X;
    const keel::i32 effNdim = keel::max<keel::i32>(2, X.dims().ndim());
    const keel::i32 ndim = keel::max<keel::i32>(effNdim, keel::as<keel::i32>(sz.size()));
    if (ndim > Dims::kMaxRank || sz.size() > keel::as<keel::usize>(effNdim)) {
        throw Error(keel::format("{}: size vector length exceeds ndims(X)", fn),
                    0, 0, fn, "", badSizeId);
    }

    const bool wantSingle = (X.type() == ValueType::SINGLE || X.type() == ValueType::COMPLEX_SINGLE);
    const Value x = numkit::coerce::widenToFloat64(X, mr);

    const keel::i32 rank = x.dims().ndim();
    keel::usize inDims[Dims::kMaxRank];
    keel::usize outDims[Dims::kMaxRank];
    x.dims().toPaddedArray(keel::MutArrayRef<keel::usize>(inDims, keel::as<keel::usize>(rank)), 1u);
    const Dims outShape = sz.empty() ? x.dims() : x.dims().withLeadingDims(sz);
    outShape.toPaddedArray(keel::MutArrayRef<keel::usize>(outDims, keel::as<keel::usize>(rank)), 1u);

    if (x.numel() == 0u || outShape.numel() == 0u) {
        const ValueType emptyVt = (dir == -1)
            ? (wantSingle ? ValueType::SINGLE : ValueType::DOUBLE)
            : (wantSingle ? ValueType::COMPLEX_SINGLE : ValueType::COMPLEX);
        return numkit::createForDims(outShape, emptyVt, mr);
    }

    Value Y = numkit::createForDimsUninit(outShape, ValueType::COMPLEX, mr);
    const auto kdir = (dir == +1) ? keel::fft::FftDirection::Forward
                                  : keel::fft::FftDirection::Inverse;
    const keel::ArrayRef<keel::usize> inDimsRef(inDims, keel::as<keel::usize>(rank));
    const keel::ArrayRef<keel::usize> outDimsRef(outDims, keel::as<keel::usize>(rank));
    const keel::MutArrayRef<keel::c64> dstRef(Y.dataMut<keel::c64>(), Y.numel());
    const keel::Error err = x.isComplex()
        ? keel::fft::fft_nd_col_major(
              keel::ArrayRef<keel::c64>(x.data<keel::c64>(), x.numel()), inDimsRef, kdir,
              keel::fft::FftNormalization::Backward, dstRef, outDimsRef, mr)
        : keel::fft::fft_nd_real_col_major(
              keel::ArrayRef<keel::f64>(x.data<keel::f64>(), x.numel()), inDimsRef, kdir,
              keel::fft::FftNormalization::Backward, dstRef, outDimsRef, mr);
    if (!err.is_ok()) {
        throw Error(keel::format("{}: N-D transform failed", fn),
                    0, 0, fn, "", "numkit:fftn:failed");
    }
    Value out = (dir == -1) ? detail::downgradeComplexIfAllReal(keel::move(Y), mr) : keel::move(Y);
    return numkit::coerce::narrowDoubleToSingleIf(out, wantSingle, mr);
}

} // namespace

Value fft2(const Value &X, const Value &m, const Value &n, keel::Allocator *mr)
{
    if (m.isUnset() != n.isUnset()) {
        throw Error("fft2: requires 1 or 3 arguments (got 2 — specify both m and n)",
                    0, 0, "fft2", "", "numkit:fft2:nargin");
    }
    keel::i32 mVal = -1, nVal = -1;
    if (!m.isUnset() && !m.isEmpty()) {
        const keel::f64 mv = argcheck::expectedReal(m, 2, "m", "fft2");
        argcheck::expectedNonNegative(mv, 2, "m", "fft2");
        mVal = argcheck::expectedInteger(mv, 2, "m", "fft2");
    }
    if (!n.isUnset() && !n.isEmpty()) {
        const keel::f64 nv = argcheck::expectedReal(n, 3, "n", "fft2");
        argcheck::expectedNonNegative(nv, 3, "n", "fft2");
        nVal = argcheck::expectedInteger(nv, 3, "n", "fft2");
    }
    return fft2Impl(X, mVal, nVal, /*dir=*/1, mr);
}

Value ifft2(const Value &X, const Value &arg2, const Value &arg3, const Value &arg4,
            keel::Allocator *mr)
{
    bool symmetric = false;
    keel::i32 mVal = -1, nVal = -1;

    argcheck::SlotParser slots("ifft2", 2u, arg2, arg3, arg4);
    slots.consumeTrailingEnum(symmetric, detail::kSymmetricChoices, "symflag", "badOption", false);
    const bool hasM = slots.hasMore() && !slots.peek().isUnset();
    if (hasM != (slots.remaining() >= 2u)) {
        throw Error("ifft2: requires 1 or 3 numeric arguments (got 2 — specify both m and n)",
                    0, 0, "ifft2", "", "numkit:ifft2:nargin");
    }
    slots.optionalInt(mVal, "m", 0.0);
    slots.optionalInt(nVal, "n", 0.0);
    slots.expectEnd("badOption");

    if (symmetric) {
        return ifft2SymmetricImpl(X, mVal, nVal, mr);
    }
    return fft2Impl(X, mVal, nVal, /*dir=*/-1, mr);
}

Value fftn(const Value &X, const Value &sz, keel::Allocator *mr)
{
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::Array<keel::usize> szVec(scratch.allocator());
    if (!sz.isUnset() && !sz.isEmpty())
        extractSizeArg(sz, "fftn", "numkit:fftn:badSize", szVec, scratch.allocator());
    return fftnImpl(X, szVec.as_ref(), /*dir=*/1, "fftn", "numkit:fftn:badSize", mr);
}

Value ifftn(const Value &X, const Value &sz, const Value &symflag, keel::Allocator *mr)
{
    bool symmetric = false;
    argcheck::SlotParser slots("ifftn", 2u, sz, symflag);
    slots.consumeTrailingEnum(symmetric, detail::kSymmetricChoices, "symflag", "badOption", false);

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::Array<keel::usize> szVec(scratch.allocator());
    if (const Value *szPtr = slots.consumeIfPresent(/*treatEmptyAsOmitted=*/true))
        extractSizeArg(*szPtr, "ifftn", "numkit:ifftn:badSize", szVec, scratch.allocator());
    slots.expectEnd("badOption");

    Value out = fftnImpl(X, szVec.as_ref(), /*dir=*/-1, "ifftn", "numkit:ifftn:badSize", mr);
    if (symmetric && out.isComplex()) {
        const bool isS = (out.type() == ValueType::COMPLEX_SINGLE);
        Value re = numkit::createLikeUninit(out, isS ? ValueType::SINGLE : ValueType::DOUBLE, mr);
        if (isS) keel::vmath::real(out.data<keel::c32>(), re.dataMut<keel::f32>(), out.numel());
        else     keel::vmath::real(out.data<keel::c64>(), re.dataMut<keel::f64>(), out.numel());
        return re;
    }
    return out;
}

} // namespace numkit::dsp
