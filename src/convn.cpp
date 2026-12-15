// modules/dsp/src/convn.cpp
//
// N-D linear convolution (convn) and 2-D correlation filter (filter2).

#include "dsp_internal.hpp"

#include <keel/algo.h>
#include <keel/arena.h>
#include <keel/array.h>
#include <keel/complex.h>
#include <keel/core.h>
#include <keel/memory.h>
#include <keel/ref.h>
#include <keel/vmath.h>
#include <stem/signal.h>

#include <numkit/dsp.hpp>
#include <numkit/value/coercions.hpp>
#include <numkit/value/error.hpp>
#include <numkit/value/value.hpp>
#include <numkit/value/value_type.hpp>

namespace numkit::dsp {

namespace {

Value promoteIfNonDoubleReal(const Value &v, keel::Allocator *mr)
{
    if (!v.isComplex() && (v.isLogical() || isIntegerType(v.type()) || v.type() == ValueType::SINGLE))
        return numkit::coerce::toDoubleValue(v, mr);
    return Value();
}

Value extractComplexPart(const Value &v, bool imagPart, keel::Allocator *mr)
{
    Value out = Value::forDimsUninit(v.dims(), ValueType::DOUBLE, mr);
    keel::f64 *od = out.dataMut<keel::f64>();
    const keel::usize n = v.numel();
    if (v.isComplex()) {
        keel::ArenaTemp scratch = keel::get_scratch(mr);
        const auto cv = coerce::viewComplex(v, scratch);
        if (imagPart) keel::vmath::imag(cv.data(), od, n);
        else          keel::vmath::real(cv.data(), od, n);
    } else if (imagPart) {
        keel::fill_n(od, n, 0.0);
    } else {
        coerce::copyAsDouble(v, od);
    }
    return out;
}

} // namespace

Value filter2(const Value &h, const Value &X, const Value &shape, keel::Allocator *mr)
{
    argcheck::requireNumericOrLogical(h, "filter2", "h", 1);
    argcheck::requireNumericOrLogical(X, "filter2", "X", 2);
    const stem::signal::ConvShape sh = detail::parseConvShape(shape, "same", "filter2");
    if (h.dims().ndim() > 2 || X.dims().ndim() > 2)
        throw Error("filter2: N-D arrays are not supported", 0, 0, "filter2", "", "numkit:filter2:nd");

    const bool wantSingle = (h.type() == ValueType::SINGLE || h.type() == ValueType::COMPLEX_SINGLE ||
                             X.type() == ValueType::SINGLE || X.type() == ValueType::COMPLEX_SINGLE);
    const bool anyCplx = h.isComplex() || X.isComplex();
    const keel::usize P = h.dims().rows(), Q = h.dims().cols();
    const keel::usize M = X.dims().rows(), N = X.dims().cols();
    if (M == 0u || N == 0u || P == 0u || Q == 0u) {
        const ValueType vt = anyCplx ? (wantSingle ? ValueType::COMPLEX_SINGLE : ValueType::COMPLEX)
                                     : (wantSingle ? ValueType::SINGLE : ValueType::DOUBLE);
        return Value::matrix(0, 0, vt, mr);
    }

    keel::usize outR = 0u, outC = 0u;
    stem::signal::conv_2d_shaped_dims(M, N, P, Q, sh, outR, outC);
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    if (anyCplx) {
        Value out = Value::matrix(outR, outC, ValueType::COMPLEX, mr);
        if (outR > 0u && outC > 0u) {
            keel::discard(stem::signal::filter_2d(
                coerce::viewMatComplex(h, scratch), coerce::viewMatComplex(X, scratch), sh,
                keel::MutMatRef<keel::c64>({out.dataMut<keel::c64>(), outR * outC}, outR, outC),
                scratch.allocator()));
        }
        return numkit::coerce::narrowDoubleToSingleIf(out, wantSingle, mr);
    }

    Value out = Value::matrix(outR, outC, ValueType::DOUBLE, mr);
    if (outR > 0u && outC > 0u) {
        keel::discard(stem::signal::filter_2d(
            coerce::viewMatDouble(h, scratch), coerce::viewMatDouble(X, scratch), sh,
            keel::MutMatRef<keel::f64>({out.dataMut<keel::f64>(), outR * outC}, outR, outC),
            scratch.allocator()));
    }
    return numkit::coerce::narrowDoubleToSingleIf(out, wantSingle, mr);
}

Value convn(const Value &A, const Value &B, const Value &shape, keel::Allocator *mr)
{
    argcheck::requireNumericOrLogical(A, "convn", "A", 1);
    argcheck::requireNumericOrLogical(B, "convn", "B", 2);
    const stem::signal::ConvShape sh = detail::parseConvShape(shape, "full", "convn");

    const bool wantSingle = (A.type() == ValueType::SINGLE || B.type() == ValueType::SINGLE);
    const bool pureSingle3D = (A.type() == ValueType::SINGLE && B.type() == ValueType::SINGLE &&
                               keel::max(A.dims().ndim(), B.dims().ndim()) == 3);
    Value aHold = pureSingle3D ? Value{} : promoteIfNonDoubleReal(A, mr);
    Value bHold = pureSingle3D ? Value{} : promoteIfNonDoubleReal(B, mr);
    const Value &a = aHold.isUnset() ? A : aHold;
    const Value &b = bHold.isUnset() ? B : bHold;

    if (a.isComplex() || b.isComplex()) {
        Value ar = extractComplexPart(a, false, mr);
        Value ai = extractComplexPart(a, true, mr);
        Value br = extractComplexPart(b, false, mr);
        Value bi = extractComplexPart(b, true, mr);
        Value rr = convn(ar, br, shape, mr);
        const keel::usize nOut = rr.numel();
        Value ri = b.isComplex() ? convn(ar, bi, shape, mr)
                                 : Value::forDims(rr.dims(), ValueType::DOUBLE, mr);
        Value ir = a.isComplex() ? convn(ai, br, shape, mr)
                                 : Value::forDims(rr.dims(), ValueType::DOUBLE, mr);
        Value ii = (a.isComplex() && b.isComplex())
                       ? convn(ai, bi, shape, mr)
                       : Value::forDims(rr.dims(), ValueType::DOUBLE, mr);
        Value out = Value::forDimsUninit(rr.dims(), ValueType::COMPLEX, mr);
        keel::ArenaTemp scratch = keel::get_scratch(mr);
        keel::Array<keel::f64> re(nOut, scratch.allocator()), im(nOut, scratch.allocator());
        keel::vmath::sub(rr.data<keel::f64>(), ii.data<keel::f64>(), re.data(), nOut);
        keel::vmath::add(ri.data<keel::f64>(), ir.data<keel::f64>(), im.data(), nOut);
        keel::vmath::pack_complex(re.data(), im.data(), out.dataMut<keel::c64>(), nOut);
        return out;
    }

    const keel::i32 da = a.dims().ndim(), db = b.dims().ndim();
    const keel::i32 nd = keel::max(da, db);
    if (nd <= 1) return numkit::coerce::narrowDoubleToSingleIf(conv(a, b, shape, mr), wantSingle, mr);
    if (nd == 2) return numkit::coerce::narrowDoubleToSingleIf(conv2(a, b, shape, Value(), mr), wantSingle, mr);

    if (nd == 3) {
        const keel::usize M = a.dims().rows(), N = a.dims().cols();
        const keel::usize Mp = (da == 3) ? a.dims().pages() : 1u;
        const keel::usize P = b.dims().rows(), Q = b.dims().cols();
        const keel::usize Pp = (db == 3) ? b.dims().pages() : 1u;
        keel::usize dstR = 0u, dstC = 0u, dstP = 0u;
        stem::signal::conv_3d_shaped_dims(M, N, Mp, P, Q, Pp, sh, dstR, dstC, dstP);
        if (dstR == 0u || dstC == 0u || dstP == 0u)
            return Value::matrix(0, 0, wantSingle ? ValueType::SINGLE : ValueType::DOUBLE, mr);
        if (pureSingle3D) {
            Value outV = Value::matrix3dUninit(dstR, dstC, dstP, ValueType::SINGLE, mr);
            keel::discard(stem::signal::conv_3d_shaped(
                keel::VolRef<keel::f32>({a.data<keel::f32>(), M * N * Mp}, M, N, Mp),
                keel::VolRef<keel::f32>({b.data<keel::f32>(), P * Q * Pp}, P, Q, Pp), sh,
                keel::MutVolRef<keel::f32>({outV.dataMut<keel::f32>(), dstR * dstC * dstP}, dstR, dstC, dstP)));
            return outV;
        }
        Value outV = Value::matrix3dUninit(dstR, dstC, dstP, ValueType::DOUBLE, mr);
        keel::discard(stem::signal::conv_3d_shaped(
            keel::VolRef<keel::f64>({a.data<keel::f64>(), M * N * Mp}, M, N, Mp),
            keel::VolRef<keel::f64>({b.data<keel::f64>(), P * Q * Pp}, P, Q, Pp), sh,
            keel::MutVolRef<keel::f64>({outV.dataMut<keel::f64>(), dstR * dstC * dstP}, dstR, dstC, dstP)));
        return numkit::coerce::narrowDoubleToSingleIf(outV, wantSingle, mr);
    }

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const keel::usize ndu = keel::as<keel::usize>(nd);
    keel::Array<keel::usize> sa(ndu, 1u, scratch.allocator());
    keel::Array<keel::usize> sb(ndu, 1u, scratch.allocator());
    keel::Array<keel::usize> sout(ndu, 1u, scratch.allocator());
    a.dims().toPaddedArray(sa.as_mut_ref(), 1u);
    b.dims().toPaddedArray(sb.as_mut_ref(), 1u);
    bool isEmpty = false;
    keel::discard(stem::signal::conv_nd_output_shape(sa.as_ref(), sb.as_ref(), sh, sout.as_mut_ref(), &isEmpty));
    if (isEmpty)
        return Value::matrix(0, 0, wantSingle ? ValueType::SINGLE : ValueType::DOUBLE, mr);
    Value outV = Value::matrixNDUninit(sout.data(), nd, ValueType::DOUBLE, mr);
    keel::discard(stem::signal::conv_nd_shaped(
        {a.data<keel::f64>(), a.numel()}, sa.as_ref(),
        {b.data<keel::f64>(), b.numel()}, sb.as_ref(), sh,
        {outV.dataMut<keel::f64>(), outV.numel()}, scratch.allocator()));
    return numkit::coerce::narrowDoubleToSingleIf(outV, wantSingle, mr);
}

} // namespace numkit::dsp
