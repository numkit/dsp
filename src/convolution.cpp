// modules/dsp/src/convolution.cpp
//
// 1-D / 2-D convolution and polynomial deconvolution.

#include "dsp_internal.hpp"

#include <keel/arena.h>
#include <keel/complex.h>
#include <keel/core.h>
#include <keel/memory.h>
#include <keel/ref.h>
#include <stem/signal.h>

#include <numkit/dsp.hpp>
#include <numkit/value/coercions.hpp>
#include <numkit/value/argcheck.hpp>
#include <numkit/value/error.hpp>
#include <numkit/value/value.hpp>
#include <numkit/value/value_type.hpp>
#include <numkit/value/value_factory.hpp>

namespace numkit::dsp {

namespace {

bool convRowOut(const Value &a, const Value &b) noexcept
{
    auto isCol = [](const Value &v) { return v.dims().cols() == 1 && v.numel() > 1; };
    if (a.numel() > b.numel()) return !isCol(a);
    if (b.numel() > a.numel()) return !isCol(b);
    return !isCol(a) && !isCol(b);
}

Value conv2MatrixImpl(const Value &A, const Value &B, const Value &shapeVal, keel::Allocator *mr)
{
    argcheck::requireNumericOrLogical(A, "conv2", "A", 1);
    argcheck::requireNumericOrLogical(B, "conv2", "B", 2);
    const stem::signal::ConvShape sh = detail::parseConvShape(shapeVal, "full", "conv2");
    if (A.dims().ndim() > 2 || B.dims().ndim() > 2)
        throw Error("conv2: N-D arrays are not supported", 0, 0, "conv2", "", "numkit:conv2:nd");

    const bool wantSingle = (A.type() == ValueType::SINGLE || A.type() == ValueType::COMPLEX_SINGLE ||
                             B.type() == ValueType::SINGLE || B.type() == ValueType::COMPLEX_SINGLE);
    const bool anyCplx = A.isComplex() || B.isComplex();
    const keel::usize M = A.dims().rows(), N = A.dims().cols();
    const keel::usize P = B.dims().rows(), Q = B.dims().cols();
    if (M == 0u || N == 0u || P == 0u || Q == 0u) {
        const ValueType vt = anyCplx ? (wantSingle ? ValueType::COMPLEX_SINGLE : ValueType::COMPLEX)
                                     : (wantSingle ? ValueType::SINGLE : ValueType::DOUBLE);
        return Value::matrix(0, 0, vt, mr);
    }

    keel::usize outR = 0u, outC = 0u;
    stem::signal::conv_2d_shaped_dims(M, N, P, Q, sh, outR, outC);
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    if (anyCplx) {
        Value out = (outR > 0u && outC > 0u) ? Value::matrixUninit(outR, outC, ValueType::COMPLEX, mr)
                                             : Value::matrix(outR, outC, ValueType::COMPLEX, mr);
        if (outR > 0u && outC > 0u) {
            keel::discard(stem::signal::conv_2d_shaped(
                coerce::viewMatComplex(A, scratch), coerce::viewMatComplex(B, scratch), sh,
                keel::MutMatRef<keel::c64>({out.dataMut<keel::c64>(), outR * outC}, outR, outC),
                scratch.allocator()));
        }
        return numkit::coerce::narrowDoubleToSingleIf(out, wantSingle, mr);
    }

    Value out = (outR > 0u && outC > 0u) ? Value::matrixUninit(outR, outC, ValueType::DOUBLE, mr)
                                         : Value::matrix(outR, outC, ValueType::DOUBLE, mr);
    if (outR > 0u && outC > 0u) {
        keel::discard(stem::signal::conv_2d_shaped(
            coerce::viewMatDouble(A, scratch), coerce::viewMatDouble(B, scratch), sh,
            keel::MutMatRef<keel::f64>({out.dataMut<keel::f64>(), outR * outC}, outR, outC),
            scratch.allocator()));
    }
    return numkit::coerce::narrowDoubleToSingleIf(out, wantSingle, mr);
}

Value conv2SeparableImpl(const Value &u, const Value &v, const Value &A, const Value &shapeVal,
                         keel::Allocator *mr)
{
    argcheck::requireNumericOrLogical(A, "conv2", "A", 3);
    const stem::signal::ConvShape sh = detail::parseConvShape(shapeVal, "full", "conv2");
    if (A.dims().ndim() > 2)
        throw Error("conv2: N-D arrays are not supported", 0, 0, "conv2", "", "numkit:conv2:nd");

    const bool wantSingle = (u.type() == ValueType::SINGLE || u.type() == ValueType::COMPLEX_SINGLE ||
                             v.type() == ValueType::SINGLE || v.type() == ValueType::COMPLEX_SINGLE ||
                             A.type() == ValueType::SINGLE || A.type() == ValueType::COMPLEX_SINGLE);
    const bool anyCplx = u.isComplex() || v.isComplex() || A.isComplex();
    const keel::usize M = A.dims().rows(), N = A.dims().cols();
    const keel::usize P = u.numel(), Q = v.numel();
    if (M == 0u || N == 0u || P == 0u || Q == 0u) {
        const ValueType vt = anyCplx ? (wantSingle ? ValueType::COMPLEX_SINGLE : ValueType::COMPLEX)
                                     : (wantSingle ? ValueType::SINGLE : ValueType::DOUBLE);
        return Value::matrix(0, 0, vt, mr);
    }

    keel::usize outR = 0u, outC = 0u;
    stem::signal::conv_2d_shaped_dims(M, N, P, Q, sh, outR, outC);
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    if (anyCplx) {
        Value out = (outR > 0u && outC > 0u) ? Value::matrixUninit(outR, outC, ValueType::COMPLEX, mr)
                                             : Value::matrix(outR, outC, ValueType::COMPLEX, mr);
        if (outR > 0u && outC > 0u) {
            keel::discard(stem::signal::conv_2d_separable(
                coerce::viewComplex(u, scratch), coerce::viewComplex(v, scratch), coerce::viewMatComplex(A, scratch), sh,
                keel::MutMatRef<keel::c64>({out.dataMut<keel::c64>(), outR * outC}, outR, outC),
                scratch.allocator()));
        }
        return numkit::coerce::narrowDoubleToSingleIf(out, wantSingle, mr);
    }

    Value out = (outR > 0u && outC > 0u) ? Value::matrixUninit(outR, outC, ValueType::DOUBLE, mr)
                                         : Value::matrix(outR, outC, ValueType::DOUBLE, mr);
    if (outR > 0u && outC > 0u) {
        keel::discard(stem::signal::conv_2d_separable(
            coerce::viewDouble(u, scratch), coerce::viewDouble(v, scratch), coerce::viewMatDouble(A, scratch), sh,
            keel::MutMatRef<keel::f64>({out.dataMut<keel::f64>(), outR * outC}, outR, outC),
            scratch.allocator()));
    }
    return numkit::coerce::narrowDoubleToSingleIf(out, wantSingle, mr);
}

} // namespace

Value conv(const Value &u, const Value &v, const Value &shape, keel::Allocator *mr)
{
    argcheck::requireNumericOrLogical(u, "conv", "a", 1);
    argcheck::requireNumericOrLogical(v, "conv", "b", 2);
    argcheck::requireVector(u, "conv", "a", 1);
    argcheck::requireVector(v, "conv", "b", 2);
    const stem::signal::ConvShape sh = detail::parseConvShape(shape, "full", "conv");

    const bool wantSingle = (u.type() == ValueType::SINGLE || u.type() == ValueType::COMPLEX_SINGLE ||
                             v.type() == ValueType::SINGLE || v.type() == ValueType::COMPLEX_SINGLE);
    const keel::usize na = u.numel(), nb = v.numel();
    const keel::usize outLen = stem::signal::conv_1d_shaped_len(na, nb, sh);
    const bool rowOut = convRowOut(u, v);

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    if (u.isComplex() || v.isComplex()) {
        Value rc = (outLen > 0u)
            ? (rowOut ? Value::matrixUninit(1, outLen, ValueType::COMPLEX, mr)
                      : Value::matrixUninit(outLen, 1, ValueType::COMPLEX, mr))
            : (rowOut ? Value::matrix(1, outLen, ValueType::COMPLEX, mr)
                      : Value::matrix(outLen, 1, ValueType::COMPLEX, mr));
        if (outLen > 0u) {
            keel::discard(stem::signal::conv_1d_shaped(
                coerce::viewComplex(u, scratch), coerce::viewComplex(v, scratch), sh,
                {rc.dataMut<keel::c64>(), outLen}, scratch.allocator()));
        }
        return numkit::coerce::narrowDoubleToSingleIf(rc, wantSingle, mr);
    }

    Value r = (outLen > 0u)
        ? (rowOut ? Value::matrixUninit(1, outLen, ValueType::DOUBLE, mr)
                  : Value::matrixUninit(outLen, 1, ValueType::DOUBLE, mr))
        : (rowOut ? Value::matrix(1, outLen, ValueType::DOUBLE, mr)
                  : Value::matrix(outLen, 1, ValueType::DOUBLE, mr));
    if (outLen > 0u) {
        keel::discard(stem::signal::conv_1d_shaped(
            coerce::viewDouble(u, scratch), coerce::viewDouble(v, scratch), sh,
            {r.dataMut<keel::f64>(), outLen}, scratch.allocator()));
    }
    return numkit::coerce::narrowDoubleToSingleIf(r, wantSingle, mr);
}

Value conv2(const Value &arg1, const Value &arg2, const Value &arg3, const Value &arg4,
            keel::Allocator *mr)
{
    if (!arg3.isUnset() && !arg3.isEmpty() && !arg3.isText()) {
        if ((!arg1.isEmpty() && !arg1.dims().isVector()) ||
            (!arg2.isEmpty() && !arg2.dims().isVector())) {
            throw Error("conv2: first two arguments u and v must be vectors in separable form conv2(u, v, A)",
                        0, 0, "conv2", "", "numkit:conv2:firstTwoInputsNotVectors");
        }
        if ((!arg1.isNumeric() && !arg1.isLogical()) ||
            (!arg2.isNumeric() && !arg2.isLogical())) {
            throw Error("conv2: first two arguments u and v must be numeric or logical vectors",
                        0, 0, "conv2", "", "numkit:conv2:inputType");
        }
        return conv2SeparableImpl(arg1, arg2, arg3, arg4, mr);
    }
    return conv2MatrixImpl(arg1, arg2, arg3, mr);
}

void deconv(const Value &u, const Value &v, const Value & /*arg3*/,
            keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    argcheck::checkNargout(outs.size(), 2u, "deconv");
    argcheck::requireNumericOrLogical(u, "deconv", "u", 1);
    argcheck::requireNumericOrLogical(v, "deconv", "v", 2);
    const bool uIsCol = (u.dims().cols() == 1u && u.dims().rows() > 1u);
    auto makeVecDims = [uIsCol](keel::usize n) noexcept -> Dims {
        return uIsCol ? Dims{n, 1u} : Dims{1u, n};
    };
    const bool wantSingle = (u.type() == ValueType::SINGLE || v.type() == ValueType::SINGLE
                             || u.type() == ValueType::COMPLEX_SINGLE || v.type() == ValueType::COMPLEX_SINGLE);
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    if (u.isComplex() || v.isComplex()) {
        auto res = stem::signal::deconv(coerce::viewComplex(u, scratch), coerce::viewComplex(v, scratch), scratch.allocator());
        if (!res.is_ok())
            throw Error("deconv: leading coefficient is zero", 0, 0, "deconv", "", "numkit:deconv:zeroLead");
        outs[0] = numkit::coerce::narrowDoubleToSingleIf(
            fromBuffer(makeVecDims(res->q.size()), res->q.as_ref(), ValueType::COMPLEX, mr),
            wantSingle, mr);
        if (outs.size() > 1u) {
            outs[1] = numkit::coerce::narrowDoubleToSingleIf(
                fromBuffer(makeVecDims(res->r.size()), res->r.as_ref(), ValueType::COMPLEX, mr),
                wantSingle, mr);
        }
        return;
    }

    auto res = stem::signal::deconv(coerce::viewDouble(u, scratch), coerce::viewDouble(v, scratch), scratch.allocator());
    if (!res.is_ok())
        throw Error("deconv: leading coefficient is zero", 0, 0, "deconv", "", "numkit:deconv:zeroLead");

    outs[0] = numkit::coerce::narrowDoubleToSingleIf(
        fromBuffer(makeVecDims(res->q.size()), res->q.as_ref(), ValueType::DOUBLE, mr),
        wantSingle, mr);
    if (outs.size() > 1u) {
        outs[1] = numkit::coerce::narrowDoubleToSingleIf(
            fromBuffer(makeVecDims(res->r.size()), res->r.as_ref(), ValueType::DOUBLE, mr),
            wantSingle, mr);
    }
}

Value deconv(const Value &u, const Value &v, const Value &arg3, keel::Allocator *mr)
{
    Value q;
    deconv(u, v, arg3, keel::MutArrayRef<Value>(&q, 1u), mr);
    return q;
}

} // namespace numkit::dsp
