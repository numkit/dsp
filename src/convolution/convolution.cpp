// toolboxes/signal/src/convolution/convolution.cpp
//
// Thin Value wrappers for 1-D / 2-D / 3-D / N-D convolution, deconvolution,
// and correlation delegating to stem::signal.

#include <keel/algo.h>
#include <keel/arena.h>
#include <keel/array.h>
#include <keel/complex.h>
#include <keel/core.h>
#include <keel/math.h>
#include <keel/memory.h>
#include <keel/ref.h>
#include <keel/tuple.h>
#include <keel/vmath.h>
#include <stem/signal.h>

#include <numkit/dsp/convolution.hpp>
#include <numkit/dsp/detail/signal_detail.hpp>
#include <numkit/ops/coercions.hpp>
#include <numkit/value/error.hpp>
#include <numkit/value/value.hpp>
#include <numkit/value/value_type.hpp>

namespace numkit::signal {

namespace {

stem::signal::ConvShape parseConvShape(keel::StringRef shape, const char *fn)
{
    if (shape == "full") return stem::signal::ConvShape::Full;
    if (shape == "same") return stem::signal::ConvShape::Same;
    if (shape == "valid") return stem::signal::ConvShape::Valid;
    throw Error(keel::format("{}: shape must be 'full', 'same', or 'valid'", fn),
                0, 0, fn, "", keel::format("numkit:{}:badShape", fn));
}

void conv_argcheck(const Value &a, const Value &b, keel::StringRef shape)
{
    detail::requireNumericSignalInput(a, "conv", "a", 1);
    detail::requireNumericSignalInput(b, "conv", "b", 2);
    detail::requireVectorInput(a, "conv", "a", 1);
    detail::requireVectorInput(b, "conv", "b", 2);
    detail::validateShapeOption(shape, "conv");
}

bool convRowOut(const Value &a, const Value &b) noexcept
{
    auto isCol = [](const Value &v) { return v.dims().cols() == 1 && v.numel() > 1; };
    if (a.numel() > b.numel()) return !isCol(a);
    if (b.numel() > a.numel()) return !isCol(b);
    return !isCol(a) && !isCol(b);
}

void convMatrixArgcheck(const Value &v, keel::StringRef fn, keel::StringRef argName, keel::i32 argNum)
{
    const ValueType t = v.type();
    if (t == ValueType::DOUBLE || t == ValueType::SINGLE || t == ValueType::COMPLEX ||
        t == ValueType::LOGICAL || isIntegerType(t))
        return;
    detail::throwInputType(v, fn, argName, argNum, "numeric or logical");
}

Value convPromoteIfNeeded(const Value &v, keel::Allocator *mr)
{
    if (!v.isComplex() && (v.isLogical() || isIntegerType(v.type()) || v.type() == ValueType::SINGLE))
        return ops::toDoubleArray(v, mr);
    return Value();
}

Value extractPartValue(const Value &v, bool imagPart, keel::Allocator *mr)
{
    Value out = Value::forDimsUninit(v.dims(), ValueType::DOUBLE, mr);
    keel::f64 *od = out.doubleDataMut();
    const keel::usize n = v.numel();
    if (v.isComplex()) {
        if (imagPart) keel::vmath::imag(v.complexData(), od, n);
        else keel::vmath::real(v.complexData(), od, n);
    } else if (imagPart) {
        keel::fill_n(od, n, 0.0);
    } else {
        v.copyAsDouble(od);
    }
    return out;
}

} // namespace

Value conv(const Value &aIn, const Value &bIn, keel::StringRef shape, keel::Allocator *mr)
{
    conv_argcheck(aIn, bIn, shape);
    const stem::signal::ConvShape sh = parseConvShape(shape, "conv");
    const bool wantSingle = (aIn.type() == ValueType::SINGLE || bIn.type() == ValueType::SINGLE);
    const keel::usize na = aIn.numel(), nb = bIn.numel();
    const keel::usize outLen = stem::signal::conv_1d_shaped_len(na, nb, sh);
    const bool rowOut = convRowOut(aIn, bIn);

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    if (aIn.isComplex() || bIn.isComplex()) {
        Value rc = rowOut ? Value::matrix(1, outLen, ValueType::COMPLEX, mr)
                          : Value::matrix(outLen, 1, ValueType::COMPLEX, mr);
        if (outLen > 0u) {
            (void)stem::signal::conv_1d_shaped(
                aIn.viewComplex(scratch), bIn.viewComplex(scratch), sh,
                {rc.complexDataMut(), outLen}, scratch.allocator());
        }
        return rc;
    }

    Value r = rowOut ? Value::matrix(1, outLen, ValueType::DOUBLE, mr)
                     : Value::matrix(outLen, 1, ValueType::DOUBLE, mr);
    if (outLen > 0u) {
        (void)stem::signal::conv_1d_shaped(
            aIn.viewDouble(scratch), bIn.viewDouble(scratch), sh,
            {r.doubleDataMut(), outLen}, scratch.allocator());
    }
    return detail::narrowDoubleToSingleIf(r, wantSingle, mr);
}

keel::Tuple<Value, Value> deconv(const Value &bIn, const Value &aIn, keel::Allocator *mr)
{
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    auto res = stem::signal::deconv(bIn.viewDouble(scratch), aIn.viewDouble(scratch), scratch.allocator());
    if (!res.is_ok())
        throw Error("deconv: leading coefficient is zero", 0, 0, "deconv", "", "numkit:deconv:zeroLead");
    return keel::make_tuple(
        Value::fromBuffer(Dims{1, res->q.size()}, res->q.as_ref(), ValueType::DOUBLE, mr),
        Value::fromBuffer(Dims{1, res->r.size()}, res->r.as_ref(), ValueType::DOUBLE, mr));
}

keel::Tuple<Value, Value> xcorr(const Value &xIn, const Value &yIn, keel::Allocator *mr)
{
    const keel::usize nx = xIn.numel(), ny = yIn.numel();
    const keel::usize maxLen = keel::max(nx, ny);
    const keel::usize nc = (maxLen > 0u) ? (2u * maxLen - 1u) : 0u;
    const bool colOut = (xIn.dims().rows() > 1 && xIn.dims().cols() == 1);
    auto lags = Value::matrix(1, nc, ValueType::DOUBLE, mr);
    keel::ArenaTemp scratch = keel::get_scratch(mr);

    if (xIn.isComplex() || yIn.isComplex()) {
        auto r = colOut ? Value::matrix(nc, 1, ValueType::COMPLEX, mr)
                        : Value::matrix(1, nc, ValueType::COMPLEX, mr);
        if (nc > 0u) {
            (void)stem::signal::xcorr(
                xIn.viewComplex(scratch), yIn.viewComplex(scratch),
                {r.complexDataMut(), nc}, {lags.doubleDataMut(), nc}, scratch.allocator());
        }
        return keel::make_tuple(keel::move(r), keel::move(lags));
    }

    auto r = colOut ? Value::matrix(nc, 1, ValueType::DOUBLE, mr)
                    : Value::matrix(1, nc, ValueType::DOUBLE, mr);
    if (nc > 0u) {
        (void)stem::signal::xcorr(
            xIn.viewDouble(scratch), yIn.viewDouble(scratch),
            {r.doubleDataMut(), nc}, {lags.doubleDataMut(), nc}, scratch.allocator());
    }
    return keel::make_tuple(keel::move(r), keel::move(lags));
}

keel::Tuple<Value, Value> xcov(const Value &x, const Value &y, keel::i32 maxlag,
                               keel::StringRef scaleopt, keel::Allocator *mr)
{
    stem::signal::XcorrScale sc = stem::signal::XcorrScale::None;
    if (scaleopt.equals_ignore_ascii_case("biased")) sc = stem::signal::XcorrScale::Biased;
    else if (scaleopt.equals_ignore_ascii_case("unbiased")) sc = stem::signal::XcorrScale::Unbiased;
    else if (scaleopt.equals_ignore_ascii_case("coeff") || scaleopt.equals_ignore_ascii_case("normalized"))
        sc = stem::signal::XcorrScale::Coeff;
    else if (!(scaleopt.empty() || scaleopt.equals_ignore_ascii_case("none")))
        throw Error("xcov: scaleopt must be 'none', 'biased', 'unbiased', or 'coeff'",
                    0, 0, "xcov", "", "numkit:xcov:badScaleopt");

    const keel::usize outLen = stem::signal::xcov_length(x.numel(), y.numel(), maxlag);
    const bool colOut = (x.dims().rows() > 1 && x.dims().cols() == 1) && (maxlag < 0);
    Value cv = colOut ? Value::matrix(outLen, 1, ValueType::DOUBLE, mr)
                      : Value::matrix(1, outLen, ValueType::DOUBLE, mr);
    Value lv = Value::matrix(1, outLen, ValueType::DOUBLE, mr);
    if (outLen > 0u) {
        keel::ArenaTemp scratch = keel::get_scratch(mr);
        (void)stem::signal::xcov(
            x.viewDouble(scratch), y.viewDouble(scratch), maxlag, sc,
            {cv.doubleDataMut(), outLen}, {lv.doubleDataMut(), outLen}, scratch.allocator());
    }
    return keel::make_tuple(keel::move(cv), keel::move(lv));
}

Value conv2(const Value &A, const Value &B, keel::StringRef shape, keel::Allocator *mr)
{
    convMatrixArgcheck(A, "conv2", "A", 1);
    convMatrixArgcheck(B, "conv2", "B", 2);
    detail::validateShapeOption(shape, "conv2");
    if (A.dims().ndim() > 2 || B.dims().ndim() > 2)
        throw Error("conv2: N-D arrays are not supported", 0, 0, "conv2", "", "numkit:conv2:nd");

    const stem::signal::ConvShape sh = parseConvShape(shape, "conv2");
    const bool wantSingle = (A.type() == ValueType::SINGLE || B.type() == ValueType::SINGLE);
    const bool anyCplx = A.isComplex() || B.isComplex();
    const keel::usize M = A.dims().rows(), N = A.dims().cols();
    const keel::usize P = B.dims().rows(), Q = B.dims().cols();
    if (M == 0u || N == 0u || P == 0u || Q == 0u)
        return Value::matrix(0, 0, anyCplx ? ValueType::COMPLEX : (wantSingle ? ValueType::SINGLE : ValueType::DOUBLE), mr);

    keel::usize outR = 0u, outC = 0u;
    stem::signal::conv_2d_shaped_dims(M, N, P, Q, sh, outR, outC);
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    if (anyCplx) {
        Value out = Value::matrix(outR, outC, ValueType::COMPLEX, mr);
        if (outR > 0u && outC > 0u) {
            (void)stem::signal::conv_2d_shaped(
                A.viewMatComplex(scratch), B.viewMatComplex(scratch), sh,
                keel::MutMatRef<keel::c64>({out.complexDataMut(), outR * outC}, outR, outC),
                scratch.allocator());
        }
        return out;
    }

    Value out = Value::matrix(outR, outC, ValueType::DOUBLE, mr);
    if (outR > 0u && outC > 0u) {
        (void)stem::signal::conv_2d_shaped(
            A.viewMatDouble(scratch), B.viewMatDouble(scratch), sh,
            keel::MutMatRef<keel::f64>({out.doubleDataMut(), outR * outC}, outR, outC),
            scratch.allocator());
    }
    return detail::narrowDoubleToSingleIf(out, wantSingle, mr);
}

Value filter2(const Value &h, const Value &X, keel::StringRef shape, keel::Allocator *mr)
{
    convMatrixArgcheck(h, "filter2", "h", 1);
    convMatrixArgcheck(X, "filter2", "X", 2);
    detail::validateShapeOption(shape, "filter2");
    if (h.dims().ndim() > 2 || X.dims().ndim() > 2)
        throw Error("filter2: N-D arrays are not supported", 0, 0, "filter2", "", "numkit:filter2:nd");

    const stem::signal::ConvShape sh = parseConvShape(shape, "filter2");
    const bool wantSingle = (h.type() == ValueType::SINGLE || X.type() == ValueType::SINGLE);
    const bool anyCplx = h.isComplex() || X.isComplex();
    const keel::usize P = h.dims().rows(), Q = h.dims().cols();
    const keel::usize M = X.dims().rows(), N = X.dims().cols();
    if (M == 0u || N == 0u || P == 0u || Q == 0u)
        return Value::matrix(0, 0, anyCplx ? ValueType::COMPLEX : (wantSingle ? ValueType::SINGLE : ValueType::DOUBLE), mr);

    keel::usize outR = 0u, outC = 0u;
    stem::signal::conv_2d_shaped_dims(M, N, P, Q, sh, outR, outC);
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    if (anyCplx) {
        Value out = Value::matrix(outR, outC, ValueType::COMPLEX, mr);
        if (outR > 0u && outC > 0u) {
            (void)stem::signal::filter_2d(
                h.viewMatComplex(scratch), X.viewMatComplex(scratch), sh,
                keel::MutMatRef<keel::c64>({out.complexDataMut(), outR * outC}, outR, outC),
                scratch.allocator());
        }
        return out;
    }

    Value out = Value::matrix(outR, outC, ValueType::DOUBLE, mr);
    if (outR > 0u && outC > 0u) {
        (void)stem::signal::filter_2d(
            h.viewMatDouble(scratch), X.viewMatDouble(scratch), sh,
            keel::MutMatRef<keel::f64>({out.doubleDataMut(), outR * outC}, outR, outC),
            scratch.allocator());
    }
    return detail::narrowDoubleToSingleIf(out, wantSingle, mr);
}

Value convn(const Value &A, const Value &B, keel::StringRef shape, keel::Allocator *mr)
{
    convMatrixArgcheck(A, "convn", "A", 1);
    convMatrixArgcheck(B, "convn", "B", 2);
    detail::validateShapeOption(shape, "convn");
    const stem::signal::ConvShape sh = parseConvShape(shape, "convn");
    const bool wantSingle = (A.type() == ValueType::SINGLE || B.type() == ValueType::SINGLE);
    const bool pureSingle3D = (A.type() == ValueType::SINGLE && B.type() == ValueType::SINGLE &&
                               keel::max(A.dims().ndim(), B.dims().ndim()) == 3);
    Value aHold = pureSingle3D ? Value{} : convPromoteIfNeeded(A, mr);
    Value bHold = pureSingle3D ? Value{} : convPromoteIfNeeded(B, mr);
    const Value &a = aHold.isEmpty() ? A : aHold;
    const Value &b = bHold.isEmpty() ? B : bHold;

    if (a.isComplex() || b.isComplex()) {
        Value ar = extractPartValue(a, false, mr);
        Value ai = extractPartValue(a, true, mr);
        Value br = extractPartValue(b, false, mr);
        Value bi = extractPartValue(b, true, mr);
        Value rr = convn(ar, br, shape, mr);
        const keel::usize nOut = rr.numel();
        Value ri = b.isComplex() ? convn(ar, bi, shape, mr) : Value::forDims(rr.dims(), ValueType::DOUBLE, mr);
        Value ir = a.isComplex() ? convn(ai, br, shape, mr) : Value::forDims(rr.dims(), ValueType::DOUBLE, mr);
        Value ii = (a.isComplex() && b.isComplex()) ? convn(ai, bi, shape, mr) : Value::forDims(rr.dims(), ValueType::DOUBLE, mr);
        Value out = Value::forDimsUninit(rr.dims(), ValueType::COMPLEX, mr);
        keel::ArenaTemp scratch = keel::get_scratch(mr);
        keel::Array<keel::f64> re(nOut, scratch.allocator()), im(nOut, scratch.allocator());
        keel::vmath::sub(rr.doubleData(), ii.doubleData(), re.data(), nOut);
        keel::vmath::add(ri.doubleData(), ir.doubleData(), im.data(), nOut);
        keel::vmath::pack_complex(re.data(), im.data(), out.complexDataMut(), nOut);
        return out;
    }

    const keel::i32 da = a.dims().ndim(), db = b.dims().ndim();
    const keel::i32 nd = keel::max(da, db);
    if (nd <= 1) return detail::narrowDoubleToSingleIf(conv(a, b, shape, mr), wantSingle, mr);
    if (nd == 2) return detail::narrowDoubleToSingleIf(conv2(a, b, shape, mr), wantSingle, mr);

    if (nd == 3) {
        const keel::usize M = a.dims().rows(), N = a.dims().cols();
        const keel::usize Mp = (a.dims().ndim() == 3) ? a.dims().pages() : 1u;
        const keel::usize P = b.dims().rows(), Q = b.dims().cols();
        const keel::usize Pp = (b.dims().ndim() == 3) ? b.dims().pages() : 1u;
        keel::usize dstR = 0u, dstC = 0u, dstP = 0u;
        stem::signal::conv_3d_shaped_dims(M, N, Mp, P, Q, Pp, sh, dstR, dstC, dstP);
        if (dstR == 0u || dstC == 0u || dstP == 0u)
            return Value::matrix(0, 0, wantSingle ? ValueType::SINGLE : ValueType::DOUBLE, mr);
        if (pureSingle3D) {
            Value outV = Value::matrix3dUninit(dstR, dstC, dstP, ValueType::SINGLE, mr);
            (void)stem::signal::conv_3d_shaped(
                keel::VolRef<keel::f32>({a.singleData(), M * N * Mp}, M, N, Mp),
                keel::VolRef<keel::f32>({b.singleData(), P * Q * Pp}, P, Q, Pp), sh,
                keel::MutVolRef<keel::f32>({outV.singleDataMut(), dstR * dstC * dstP}, dstR, dstC, dstP));
            return outV;
        }
        Value outV = Value::matrix3dUninit(dstR, dstC, dstP, ValueType::DOUBLE, mr);
        (void)stem::signal::conv_3d_shaped(
            keel::VolRef<keel::f64>({a.doubleData(), M * N * Mp}, M, N, Mp),
            keel::VolRef<keel::f64>({b.doubleData(), P * Q * Pp}, P, Q, Pp), sh,
            keel::MutVolRef<keel::f64>({outV.doubleDataMut(), dstR * dstC * dstP}, dstR, dstC, dstP));
        return detail::narrowDoubleToSingleIf(outV, wantSingle, mr);
    }

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const keel::usize ndu = keel::as<keel::usize>(nd);
    keel::Array<keel::usize> sa(ndu, 1u, scratch.allocator());
    keel::Array<keel::usize> sb(ndu, 1u, scratch.allocator());
    keel::Array<keel::usize> sout(ndu, 1u, scratch.allocator());
    for (keel::i32 d = 0; d < nd; ++d) {
        const keel::usize du = keel::as<keel::usize>(d);
        if (d < da) sa[du] = a.dims().dim(d);
        if (d < db) sb[du] = b.dims().dim(d);
        if (sa[du] == 0u || sb[du] == 0u)
            return Value::matrix(0, 0, wantSingle ? ValueType::SINGLE : ValueType::DOUBLE, mr);
        if (sh == stem::signal::ConvShape::Full) sout[du] = sa[du] + sb[du] - 1u;
        else if (sh == stem::signal::ConvShape::Same) sout[du] = sa[du];
        else {
            if (sa[du] < sb[du])
                return Value::matrix(0, 0, wantSingle ? ValueType::SINGLE : ValueType::DOUBLE, mr);
            sout[du] = sa[du] - sb[du] + 1u;
        }
    }
    Value outV = Value::matrixNDUninit(sout.data(), nd, ValueType::DOUBLE, mr);
    (void)stem::signal::conv_nd_shaped(
        {a.doubleData(), a.numel()}, sa.as_ref(),
        {b.doubleData(), b.numel()}, sb.as_ref(), sh,
        {outV.doubleDataMut(), outV.numel()}, scratch.allocator());
    return detail::narrowDoubleToSingleIf(outV, wantSingle, mr);
}

} // namespace numkit::signal
