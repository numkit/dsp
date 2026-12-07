// modules/dsp/src/fftn.cpp
//
// 2-D and N-D FFT / IFFT.

#include "dsp_internal.hpp"

#include <keel/arena.h>
#include <keel/array.h>
#include <keel/complex.h>
#include <keel/core.h>
#include <keel/format.h>
#include <keel/math.h>
#include <keel/memory.h>
#include <keel/ref.h>
#include <keel/string.h>
#include <keel/vmath.h>

#include <numkit/dsp.hpp>
#include <numkit/ops/helpers.hpp>
#include <numkit/value/argcheck.hpp>
#include <numkit/value/error.hpp>
#include <numkit/value/value.hpp>

namespace numkit::dsp {

namespace {

bool parseSymOption(const Value &v, const char *fn)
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

Value fft2Impl(const Value &X, keel::i32 m, keel::i32 n, keel::i32 dir, keel::Allocator *mr)
{
    const keel::usize M = (m < 0) ? 0u : keel::as<keel::usize>(m);
    const keel::usize N = (n < 0) ? 0u : keel::as<keel::usize>(n);
    Value Y = detail::fftAlongDim(X, M, 1, dir, mr, /*downgradeReal=*/false);
    if (Y.isEmpty() || Y.numel() == 0u) return Y;
    const keel::usize curCols = (Y.dims().ndim() >= 2) ? Y.dims().dim(1) : 1u;
    if (Y.isComplex() && (N == 0u || N == curCols)) {
        detail::fftAlongDimInPlaceComplex(Y, 2, dir, mr);
        return (dir == -1) ? detail::downgradeComplexIfAllReal(keel::move(Y), mr) : Y;
    }
    return detail::fftAlongDim(Y, N, 2, dir, mr, /*downgradeReal=*/(dir == -1));
}

Value ifft2SymmetricImpl(const Value &X, keel::Allocator *mr)
{
    const auto &d = X.dims();
    if (d.ndim() > 2) {
        throw Error("ifft2: the 'symmetric' option supports 2-D inputs only",
                    0, 0, "ifft2", "", "numkit:ifft2:symmetricNdims");
    }
    const keel::usize R = d.rows(), C = d.cols();
    Value y = X;
    if (C > 1) y = detail::ifftSymmetricImpl(y, -1, 2, mr);
    if (R > 1) y = detail::ifftSymmetricImpl(y, -1, 1, mr);
    if (R <= 1 && C <= 1) {
        keel::ArenaTemp scratch = keel::get_scratch(mr);
        const keel::c64 v0 = (X.numel() > 0u) ? X.viewComplex(scratch)[0] : keel::c64(0.0, 0.0);
        return Value::scalar(v0.real(), mr);
    }
    return y;
}

void extractSizeArg(const Value &v, const char *fn, const char *id, keel::Array<keel::usize> &dst,
                    keel::Allocator *mr)
{
    detail::requireNumericOrLogical(v, fn, "sz", 2);
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const keel::ArrayRef<keel::f64> sv = v.viewDouble(scratch);
    dst.resize(sv.size());
    for (keel::usize i = 0; i < sv.size(); ++i) {
        const keel::f64 d = sv[i];
        if (!keel::is_finite(d) || d <= 0.0 || d != keel::floor(d)) {
            throw Error(keel::format("{}: size entries must be positive integers", fn),
                        0, 0, fn, "", id);
        }
        dst[i] = keel::as<keel::usize>(d);
    }
}

Value fftnImpl(const Value &X, keel::ArrayRef<keel::usize> sz, keel::i32 dir, const char *fn,
               const char *badSizeId, keel::Allocator *mr)
{
    if (X.isEmpty()) return X;
    const keel::i32 effNdim = keel::max<keel::i32>(2, X.dims().ndim());
    const keel::i32 ndim = keel::max<keel::i32>(effNdim, keel::as<keel::i32>(sz.size()));
    if (ndim > Dims::kMaxRank || sz.size() > keel::as<keel::usize>(effNdim)) {
        throw Error(keel::format("{}: size vector length exceeds ndims(X)", fn),
                    0, 0, fn, "", badSizeId);
    }

    const keel::usize n0 = (sz.size() >= 1u) ? sz[0] : 0u;
    Value Y = detail::fftAlongDim(X, n0, 1, dir, mr, /*downgradeReal=*/false);
    for (keel::i32 d = 2; d <= ndim; ++d) {
        if (Y.numel() == 0u) break;
        const keel::usize reqN = (keel::as<keel::usize>(d) <= sz.size())
                                     ? sz[keel::as<keel::usize>(d - 1)]
                                     : 0u;
        const keel::usize curN = (d <= Y.dims().ndim()) ? Y.dims().dim(d - 1) : 1u;
        if (Y.isComplex() && (reqN == 0u || reqN == curN)) {
            detail::fftAlongDimInPlaceComplex(Y, d, dir, mr);
        } else {
            Y = detail::fftAlongDim(Y, reqN, d, dir, mr, /*downgradeReal=*/false);
        }
    }
    if (dir == -1 && Y.isComplex())
        return detail::downgradeComplexIfAllReal(keel::move(Y), mr);
    return Y;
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
        mVal = argcheck::expectedInteger(
            argcheck::expectedReal(m, 2, "m", "fft2"), 2, "m", "fft2");
    }
    if (!n.isUnset() && !n.isEmpty()) {
        nVal = argcheck::expectedInteger(
            argcheck::expectedReal(n, 3, "n", "fft2"), 3, "n", "fft2");
    }
    return fft2Impl(X, mVal, nVal, /*dir=*/1, mr);
}

Value ifft2(const Value &X, const Value &arg2, const Value &arg3, const Value &arg4,
            keel::Allocator *mr)
{
    const Value *slots[3] = { &arg2, &arg3, &arg4 };
    keel::i32 last = -1;
    for (keel::i32 i = 0; i < 3; ++i) {
        if (!slots[i]->isUnset()) last = i;
    }

    bool symmetric = false;
    if (last >= 0 && (slots[last]->isChar() || slots[last]->isString())) {
        symmetric = parseSymOption(*slots[last], "ifft2");
        slots[last] = nullptr;
    } else if (!arg4.isUnset()) {
        throw Error("ifft2: fourth argument must be 'symmetric' or 'nonsymmetric'",
                    0, 0, "ifft2", "", "numkit:ifft2:badOption");
    }

    const Value *mPtr = (slots[0] && !slots[0]->isUnset()) ? slots[0] : nullptr;
    const Value *nPtr = (slots[1] && !slots[1]->isUnset()) ? slots[1] : nullptr;

    if ((mPtr != nullptr) != (nPtr != nullptr)) {
        throw Error("ifft2: requires 1 or 3 numeric arguments (got 2 — specify both m and n)",
                    0, 0, "ifft2", "", "numkit:ifft2:nargin");
    }

    keel::i32 mVal = -1, nVal = -1;
    if (mPtr && !mPtr->isEmpty()) {
        mVal = argcheck::expectedInteger(
            argcheck::expectedReal(*mPtr, 2, "m", "ifft2"), 2, "m", "ifft2");
    }
    if (nPtr && !nPtr->isEmpty()) {
        nVal = argcheck::expectedInteger(
            argcheck::expectedReal(*nPtr, 3, "n", "ifft2"), 3, "n", "ifft2");
    }

    if (symmetric) {
        if (mVal > 0 || nVal > 0) {
            throw Error("ifft2: the 'symmetric' option with explicit size args "
                        "(m, n) is not supported in this revision",
                        0, 0, "ifft2", "", "numkit:ifft2:symmetricResize");
        }
        return ifft2SymmetricImpl(X, mr);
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
    const Value *szPtr = sz.isUnset() ? nullptr : &sz;
    bool symmetric = false;
    if (!symflag.isUnset() && (symflag.isChar() || symflag.isString())) {
        symmetric = parseSymOption(symflag, "ifftn");
    } else if (szPtr && (szPtr->isChar() || szPtr->isString())) {
        symmetric = parseSymOption(*szPtr, "ifftn");
        szPtr = nullptr;
    }

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::Array<keel::usize> szVec(scratch.allocator());
    if (szPtr && !szPtr->isEmpty())
        extractSizeArg(*szPtr, "ifftn", "numkit:ifftn:badSize", szVec, scratch.allocator());

    Value out = fftnImpl(X, szVec.as_ref(), /*dir=*/-1, "ifftn", "numkit:ifftn:badSize", mr);
    if (symmetric && out.isComplex()) {
        Value re = ops::createLikeUninit(out, ValueType::DOUBLE, mr);
        keel::vmath::real(out.complexData(), re.doubleDataMut(), out.numel());
        return re;
    }
    return out;
}

} // namespace numkit::dsp
