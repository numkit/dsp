// modules/dsp/src/transforms.cpp
//
// Chirp Z-transform, Fourier interpolation, nextpow2, fftshift, and ifftshift.

#include "dsp_internal.hpp"

#include <keel/arena.h>
#include <keel/complex.h>
#include <keel/core.h>
#include <keel/fft.h>
#include <keel/math.h>
#include <keel/memory.h>
#include <keel/ref.h>
#include <stem/signal.h>

#include <numkit/dsp.hpp>
#include <numkit/ops/helpers.hpp>
#include <numkit/value/argcheck.hpp>
#include <numkit/value/error.hpp>
#include <numkit/value/value.hpp>

namespace numkit::dsp {

namespace {

inline keel::f64 nextpow2Element(keel::f64 v_abs) noexcept
{
    if (keel::is_nan(v_abs)) return keel::Limits<keel::f64>::quiet_nan();
    if (keel::is_inf(v_abs)) return keel::Limits<keel::f64>::infinity();
    if (v_abs == 0.0) return 0.0;
    return keel::ceil(keel::log2(v_abs));
}

Value cyclicShiftAll(const Value &x, bool inverse, keel::Allocator *mr)
{
    const keel::usize R = x.dims().rows();
    const keel::usize C = x.dims().cols();
    const keel::usize P = x.dims().is3D() ? x.dims().pages() : 1u;
    const bool cplx = x.isComplex();
    Value r = ops::createLike(x, cplx ? ValueType::COMPLEX : ValueType::DOUBLE, mr);
    const keel::usize total = x.numel();
    if (total == 0u) return r;
    if (cplx) {
        (void)keel::fft::fftshift_3d_col_major<keel::c64>(
            {x.complexData(), total}, R, C, P, inverse, {r.complexDataMut(), total}, mr);
    } else {
        (void)keel::fft::fftshift_3d_col_major<keel::f64>(
            {x.doubleData(), total}, R, C, P, inverse, {r.doubleDataMut(), total}, mr);
    }
    return r;
}

Value cyclicShiftOneDim(const Value &x, keel::i32 dim, bool inverse, keel::Allocator *mr)
{
    const keel::usize R = x.dims().rows();
    const keel::usize C = x.dims().cols();
    const keel::usize P = x.dims().is3D() ? x.dims().pages() : 1u;
    const bool cplx = x.isComplex();
    Value r = ops::createLike(x, cplx ? ValueType::COMPLEX : ValueType::DOUBLE, mr);
    const keel::usize total = x.numel();
    if (total == 0u) return r;
    const keel::u8 axis = keel::as<keel::u8>(dim - 1);
    if (cplx) {
        (void)keel::fft::fftshift_axis_col_major<keel::c64>(
            {x.complexData(), total}, R, C, P, axis, inverse, {r.complexDataMut(), total});
    } else {
        (void)keel::fft::fftshift_axis_col_major<keel::f64>(
            {x.doubleData(), total}, R, C, P, axis, inverse, {r.doubleDataMut(), total});
    }
    return r;
}

} // namespace

Value czt(const Value &x, const Value &m, const Value &w, const Value &a, keel::Allocator *mr)
{
    detail::requireFloatInput(x, "czt", "x", 1);
    if (x.isEmpty()) return Value::complexMatrix(0, 0, mr);

    const bool isRowVec = (x.dims().ndim() == 2 && x.dims().rows() == 1 && x.dims().cols() > 1);
    keel::i32 mVal = keel::as<keel::i32>(isRowVec ? x.dims().cols() : x.dims().rows());
    if (!m.isUnset() && !m.isEmpty()) {
        mVal = argcheck::expectedPositiveInteger(
            argcheck::expectedReal(m, 2, "m", "czt"), 2, "m", "czt");
    }
    if (mVal <= 0)
        throw Error("czt: m must be a positive integer", 0, 0, "czt", "", "numkit:czt:badM");

    keel::c64 wVal(keel::cos(-2.0 * keel::kPi / mVal), keel::sin(-2.0 * keel::kPi / mVal));
    if (!w.isUnset() && !w.isEmpty()) {
        if (w.numel() != 1)
            throw Error("czt: input 3 (W) must be a scalar", 0, 0, "czt", "", "numkit:czt:wNotScalar");
        wVal = detail::scalarToComplex(w);
    }

    keel::c64 aVal(1.0, 0.0);
    if (!a.isUnset() && !a.isEmpty()) {
        if (a.numel() != 1)
            throw Error("czt: input 4 (A) must be a scalar", 0, 0, "czt", "", "numkit:czt:aNotScalar");
        aVal = detail::scalarToComplex(a);
    }

    const keel::usize M = keel::as<keel::usize>(mVal);
    const auto &d = x.dims();
    const keel::usize R = d.rows(), C = d.cols();
    keel::ArenaTemp arena = keel::get_scratch(mr);
    const keel::ArrayRef<keel::c64> xView = x.viewComplex(arena);
    if ((R == 1 || C == 1) && !d.is3D()) {
        const keel::usize N = x.numel();
        Value out = (R == 1) ? Value::complexMatrix(1, M, mr) : Value::complexMatrix(M, 1, mr);
        (void)stem::signal::czt(xView.slice(0, N), M, wVal, aVal,
                                keel::MutArrayRef<keel::c64>(out.complexDataMut(), M),
                                arena.allocator());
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
            keel::MatRef<keel::c64>(xView, R, nCols), M, wVal, aVal,
            keel::MutMatRef<keel::c64>({out.complexDataMut(), M * nCols}, M, nCols),
            arena.allocator());
    }
    return out;
}

Value interpft(const Value &x, const Value &n, const Value &dim, keel::Allocator *mr)
{
    const keel::i32 nVal = argcheck::expectedPositiveInteger(
        argcheck::expectedReal(n, 2, "n", "interpft"), 2, "n", "interpft");
    keel::i32 dimVal = 0;
    if (!dim.isUnset())
        dimVal = argcheck::dimArg(dim, "interpft");

    if (nVal <= 0)
        throw Error("interpft: output length n must be positive", 0, 0, "interpft", "", "numkit:interpft:badN");
    if (dimVal < 0 || dimVal > 3)
        throw Error("interpft: dim must be 0 (auto), 1, 2, or 3", 0, 0, "interpft", "", "numkit:interpft:badDim");

    const auto &d = x.dims();
    const keel::i32 useDim = (dimVal == 0) ? detail::resolveDefaultDim(x) : dimVal;
    keel::usize mLen = 1u;
    if      (useDim == 1) mLen = d.rows();
    else if (useDim == 2) mLen = d.cols();
    else if (useDim == 3) mLen = d.pages();
    if (mLen == 0u || keel::as<keel::usize>(nVal) == mLen) return x;
    if (useDim > 2 || d.ndim() > 2)
        throw Error("interpft: dim 3 / N-D inputs not yet supported",
                    0, 0, "interpft", "", "numkit:interpft:dimUnsupported");

    const keel::usize nOut = keel::as<keel::usize>(nVal);
    const keel::usize rOut = (useDim == 1) ? nOut : d.rows();
    const keel::usize cOut = (useDim == 1) ? d.cols() : nOut;
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    Value Y = Value::complexMatrix(rOut, cOut, mr);
    (void)stem::signal::interpft_2d(
        x.viewMatComplex(scratch), nOut, keel::as<keel::u8>(useDim - 1),
        keel::MutMatRef<keel::c64>({Y.complexDataMut(), rOut * cOut}, rOut, cOut),
        scratch.allocator());
    return detail::downgradeComplexIfAllReal(keel::move(Y), mr);
}

Value nextpow2(const Value &x, keel::Allocator *mr)
{
    if (x.isEmpty()) return x;
    if (x.isComplex()) {
        if (x.isScalar())
            return Value::scalar(nextpow2Element(keel::abs(x.complexData()[0])), mr);
        Value out = ops::createLikeUninit(x, ValueType::DOUBLE, mr);
        keel::f64 *dst = out.doubleDataMut();
        const keel::c64 *src = x.complexData();
        const keel::usize n = x.numel();
        for (keel::usize i = 0; i < n; ++i) dst[i] = nextpow2Element(keel::abs(src[i]));
        return out;
    }
    if (x.isScalar()) return Value::scalar(nextpow2Element(keel::abs(x.toScalar())), mr);
    Value out = ops::createLikeUninit(x, ValueType::DOUBLE, mr);
    keel::f64 *dst = out.doubleDataMut();
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const keel::ArrayRef<keel::f64> xv = x.viewDouble(scratch);
    for (keel::usize i = 0; i < xv.size(); ++i) dst[i] = nextpow2Element(keel::abs(xv[i]));
    return out;
}

Value fftshift(const Value &x, const Value &dim, keel::Allocator *mr)
{
    if (dim.isUnset()) return cyclicShiftAll(x, false, mr);
    const keel::i32 d = argcheck::dimArg(dim, "fftshift");
    if (d < 1 || d > 3)
        throw Error("fftshift: dim must be 1, 2, or 3", 0, 0, "fftshift", "", "numkit:fftshift:dim");
    return cyclicShiftOneDim(x, d, false, mr);
}

Value ifftshift(const Value &x, const Value &dim, keel::Allocator *mr)
{
    if (dim.isUnset()) return cyclicShiftAll(x, true, mr);
    const keel::i32 d = argcheck::dimArg(dim, "ifftshift");
    if (d < 1 || d > 3)
        throw Error("ifftshift: dim must be 1, 2, or 3", 0, 0, "ifftshift", "", "numkit:ifftshift:dim");
    return cyclicShiftOneDim(x, d, true, mr);
}

} // namespace numkit::dsp
