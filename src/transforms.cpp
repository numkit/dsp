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
#include <keel/vmath.h>
#include <stem/signal.h>

#include <numkit/dsp.hpp>
#include <numkit/ops/helpers.hpp>
#include <numkit/value/argcheck.hpp>
#include <numkit/value/error.hpp>
#include <numkit/value/value.hpp>
#include <numkit/value/value_type.hpp>

namespace numkit::dsp {

namespace {

template <typename IntT>
Value nextpow2Typed(const Value &x, const IntT *src, IntT *(Value::*mutFn)(), keel::Allocator *mr)
{
    const keel::usize n = x.numel();
    if (n == 0u) return ops::createLike(x, x.type(), mr);
    Value out = ops::createLikeUninit(x, x.type(), mr);
    keel::vmath::next_pow2_exp(src, (out.*mutFn)(), n);
    return out;
}

template <typename Elem>
void runShiftByElemSize(const Value &src, Value &dst, keel::ArrayRef<keel::usize> dims,
                        keel::i32 dim, bool inverse, keel::Allocator *mr)
{
    const keel::usize n = src.numel();
    const keel::ArrayRef<Elem> sRef(static_cast<const Elem *>(src.rawData()), n);
    const keel::MutArrayRef<Elem> dRef(static_cast<Elem *>(dst.rawDataMut()), n);
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const keel::Error err = (dim == 0)
        ? keel::fft::fftshift_nd_col_major<Elem>(sRef, dims, inverse, dRef, scratch.allocator())
        : keel::fft::fftshift_axis_nd_col_major<Elem>(
              sRef, dims, keel::as<keel::usize>(dim - 1), inverse, dRef);
    (void)err;
}

Value cyclicShiftImpl(const Value &x, keel::i32 dim, bool inverse, keel::Allocator *mr)
{
    if (!x.isNumeric() && !x.isLogical() && !x.isChar()) {
        const char *fn = inverse ? "ifftshift" : "fftshift";
        detail::throwInputType(x, fn, "x", 1, "numeric, logical, or char");
    }
    if (x.type() == ValueType::EMPTY || x.numel() <= 1u) {
        return x;
    }

    const Dims &d = x.dims();
    keel::usize dimsArr[Dims::kMaxRank];
    const keel::i32 nd = d.ndim();
    for (keel::i32 k = 0; k < nd; ++k) {
        dimsArr[k] = d.dim(k);
    }
    const keel::ArrayRef<keel::usize> dimsRef(dimsArr, keel::as<keel::usize>(nd));

    Value out = ops::createLikeUninit(x, x.type(), mr);
    if (x.isComplex() && x.isSingleComplex()) {
        out.setSingleComplex(true);
    }

    const keel::usize es = elementSize(x.type());
    switch (es) {
    case 1u:  runShiftByElemSize<keel::u8>(x, out, dimsRef, dim, inverse, mr);  break;
    case 2u:  runShiftByElemSize<keel::u16>(x, out, dimsRef, dim, inverse, mr); break;
    case 4u:  runShiftByElemSize<keel::u32>(x, out, dimsRef, dim, inverse, mr); break;
    case 8u:  runShiftByElemSize<keel::u64>(x, out, dimsRef, dim, inverse, mr); break;
    case 16u: runShiftByElemSize<keel::c64>(x, out, dimsRef, dim, inverse, mr); break;
    default:  return x;
    }
    return out;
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

    const keel::c64 wVal = (!w.isUnset() && !w.isEmpty())
        ? detail::parseScalarComplexArg(w, 3, "W", "czt", "numkit:czt:wNotScalar")
        : keel::polar(1.0, -keel::tau<keel::f64> / keel::as<keel::f64>(mVal));
    const keel::c64 aVal = (!a.isUnset() && !a.isEmpty())
        ? detail::parseScalarComplexArg(a, 4, "A", "czt", "numkit:czt:aNotScalar")
        : keel::c64(1.0, 0.0);

    const keel::usize M = keel::as<keel::usize>(mVal);
    const auto &d = x.dims();
    const keel::usize R = d.rows(), C = d.cols();
    keel::ArenaTemp arena = keel::get_scratch(mr);

    if ((R == 1u || C == 1u) && !d.is3D()) {
        const keel::usize N = x.numel();
        Value out = (R == 1u) ? Value::matrixUninit(1, M, ValueType::COMPLEX, mr)
                              : Value::matrixUninit(M, 1, ValueType::COMPLEX, mr);
        const keel::MutArrayRef<keel::c64> outRef(out.complexDataMut(), M);
        if (x.isComplex()) {
            (void)stem::signal::czt(x.viewComplex(arena).slice(0, N), M, wVal, aVal, outRef, arena.allocator());
        } else {
            (void)stem::signal::czt(x.viewDouble(arena).slice(0, N), M, wVal, aVal, outRef, arena.allocator());
        }
        return out;
    }

    const keel::i32 nd = d.ndim();
    keel::usize outDims[Dims::kMaxRank];
    outDims[0] = M;
    for (keel::i32 i = 1; i < nd; ++i) outDims[i] = d.dim(i);
    const Dims outShape(outDims, nd);
    const keel::usize nCols = (R > 0u) ? (x.numel() / R) : 0u;
    if (nCols == 0u) {
        return ops::createForDims(outShape, ValueType::COMPLEX, mr);
    }

    Value out = ops::createForDimsUninit(outShape, ValueType::COMPLEX, mr);
    const keel::MutMatRef<keel::c64> outMat({out.complexDataMut(), M * nCols}, M, nCols);
    if (x.isComplex()) {
        (void)stem::signal::czt_batch(
            keel::MatRef<keel::c64>(x.viewComplex(arena), R, nCols), M, wVal, aVal, outMat, arena.allocator());
    } else {
        (void)stem::signal::czt_batch(
            keel::MatRef<keel::f64>(x.viewDouble(arena), R, nCols), M, wVal, aVal, outMat, arena.allocator());
    }
    return out;
}

Value interpft(const Value &x, const Value &n, const Value &dim, keel::Allocator *mr)
{
    detail::requireNumericOrLogical(x, "interpft", "x", 1);
    const keel::i32 nVal = argcheck::expectedPositiveInteger(
        argcheck::expectedReal(n, 2, "n", "interpft"), 2, "n", "interpft");
    keel::i32 dimVal = 0;
    if (!dim.isUnset())
        dimVal = argcheck::dimArg(dim, "interpft");

    if (nVal <= 0)
        throw Error("interpft: output length n must be positive", 0, 0, "interpft", "", "numkit:interpft:badN");
    if (dimVal < 0 || dimVal > Dims::kMaxRank)
        throw Error("interpft: dim out of supported range", 0, 0, "interpft", "", "numkit:interpft:badDim");

    const auto &d = x.dims();
    const keel::i32 useDim = (dimVal == 0) ? detail::resolveDefaultDim(x) : dimVal;
    const keel::i32 rank = keel::max<keel::i32>(useDim, d.ndim());
    keel::usize inDims[Dims::kMaxRank];
    keel::usize outDims[Dims::kMaxRank];
    for (keel::i32 k = 0; k < rank; ++k) {
        inDims[k] = (k < d.ndim()) ? d.dim(k) : 1u;
        outDims[k] = inDims[k];
    }

    const keel::usize nOut = keel::as<keel::usize>(nVal);
    const keel::usize mLen = inDims[useDim - 1];
    if (mLen == 0u || nOut == mLen) return x;
    outDims[useDim - 1] = nOut;
    const Dims outShape(outDims, rank);
    if (x.numel() == 0u) return ops::createForDims(outShape, ValueType::DOUBLE, mr);

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    Value Y = ops::createForDimsUninit(outShape, ValueType::COMPLEX, mr);
    (void)stem::signal::interpft_nd(
        x.viewComplex(scratch),
        keel::ArrayRef<keel::usize>(inDims, keel::as<keel::usize>(rank)),
        nOut,
        keel::as<keel::usize>(useDim - 1),
        keel::MutArrayRef<keel::c64>(Y.complexDataMut(), Y.numel()),
        scratch.allocator());
    return detail::downgradeComplexIfAllReal(keel::move(Y), mr);
}

Value nextpow2(const Value &x, keel::Allocator *mr)
{
    const keel::usize n = x.numel();
    switch (x.type()) {
    case ValueType::EMPTY:
        return Value::matrix(0, 0, ValueType::DOUBLE, mr);
    case ValueType::DOUBLE: {
        if (n == 0u) return ops::createLike(x, ValueType::DOUBLE, mr);
        Value out = ops::createLikeUninit(x, ValueType::DOUBLE, mr);
        keel::vmath::next_pow2_exp(x.doubleData(), out.doubleDataMut(), n);
        return out;
    }
    case ValueType::SINGLE: {
        if (n == 0u) return ops::createLike(x, ValueType::SINGLE, mr);
        Value out = ops::createLikeUninit(x, ValueType::SINGLE, mr);
        keel::vmath::next_pow2_exp(x.singleData(), out.singleDataMut(), n);
        return out;
    }
    case ValueType::COMPLEX: {
        if (x.isSingleComplex()) {
            if (n == 0u) return ops::createLike(x, ValueType::SINGLE, mr);
            Value out = ops::createLikeUninit(x, ValueType::SINGLE, mr);
            keel::vmath::next_pow2_exp_c64_to_f32(x.complexData(), out.singleDataMut(), n);
            return out;
        }
        if (n == 0u) return ops::createLike(x, ValueType::DOUBLE, mr);
        Value out = ops::createLikeUninit(x, ValueType::DOUBLE, mr);
        keel::vmath::next_pow2_exp(x.complexData(), out.doubleDataMut(), n);
        return out;
    }
    case ValueType::LOGICAL:
        return ops::createLike(x, ValueType::DOUBLE, mr);
    case ValueType::CHAR: {
        if (n == 0u) return ops::createLike(x, ValueType::DOUBLE, mr);
        Value out = ops::createLikeUninit(x, ValueType::DOUBLE, mr);
        keel::f64 *dst = out.doubleDataMut();
        keel::vmath::convert<keel::u8, keel::f64>(reinterpret_cast<const keel::u8 *>(x.charData()), dst, n);
        keel::vmath::next_pow2_exp(dst, dst, n);
        return out;
    }
    case ValueType::INT8:   return nextpow2Typed(x, x.int8Data(),   &Value::int8DataMut,   mr);
    case ValueType::INT16:  return nextpow2Typed(x, x.int16Data(),  &Value::int16DataMut,  mr);
    case ValueType::INT32:  return nextpow2Typed(x, x.int32Data(),  &Value::int32DataMut,  mr);
    case ValueType::INT64:  return nextpow2Typed(x, x.int64Data(),  &Value::int64DataMut,  mr);
    case ValueType::UINT8:  return nextpow2Typed(x, x.uint8Data(),  &Value::uint8DataMut,  mr);
    case ValueType::UINT16: return nextpow2Typed(x, x.uint16Data(), &Value::uint16DataMut, mr);
    case ValueType::UINT32: return nextpow2Typed(x, x.uint32Data(), &Value::uint32DataMut, mr);
    case ValueType::UINT64: return nextpow2Typed(x, x.uint64Data(), &Value::uint64DataMut, mr);
    default:
        detail::throwInputType(x, "nextpow2", "x", 1, "numeric, char, or logical");
    }
}

Value fftshift(const Value &x, const Value &dim, keel::Allocator *mr)
{
    if (dim.isUnset()) return cyclicShiftImpl(x, 0, false, mr);
    const keel::i32 d = argcheck::dimArg(dim, "fftshift");
    if (d < 1 || d > Dims::kMaxRank)
        throw Error("fftshift: dim out of supported range", 0, 0, "fftshift", "", "numkit:fftshift:dim");
    return cyclicShiftImpl(x, d, false, mr);
}

Value ifftshift(const Value &x, const Value &dim, keel::Allocator *mr)
{
    if (dim.isUnset()) return cyclicShiftImpl(x, 0, true, mr);
    const keel::i32 d = argcheck::dimArg(dim, "ifftshift");
    if (d < 1 || d > Dims::kMaxRank)
        throw Error("ifftshift: dim out of supported range", 0, 0, "ifftshift", "", "numkit:ifftshift:dim");
    return cyclicShiftImpl(x, d, true, mr);
}

} // namespace numkit::dsp
