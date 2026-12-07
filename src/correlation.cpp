// modules/dsp/src/correlation.cpp
//
// Cross-correlation (xcorr) and cross-covariance (xcov) Value wrappers
// delegating lag cropping, normalization, and FFT dispatch to stem::signal.

#include "dsp_internal.hpp"

#include <keel/arena.h>
#include <keel/core.h>
#include <keel/format.h>
#include <keel/math.h>
#include <keel/memory.h>
#include <keel/ref.h>
#include <keel/string.h>
#include <stem/signal.h>

#include <numkit/dsp.hpp>
#include <numkit/value/argcheck.hpp>
#include <numkit/value/error.hpp>
#include <numkit/value/value.hpp>

namespace numkit::dsp {

namespace {

stem::signal::XcorrScale parseScaleOpt(const Value &v, const char *fn)
{
    if (v.isUnset() || v.isEmpty())
        return stem::signal::XcorrScale::None;
    keel::String opt = v.toString();
    opt.to_ascii_lower_in_place();
    if (opt.empty() || opt == "none") return stem::signal::XcorrScale::None;
    if (opt == "biased") return stem::signal::XcorrScale::Biased;
    if (opt == "unbiased") return stem::signal::XcorrScale::Unbiased;
    if (opt == "coeff" || opt == "normalized") return stem::signal::XcorrScale::Coeff;
    throw Error(keel::format("{}: scaleopt must be 'none', 'biased', 'unbiased', or 'coeff'", fn),
                0, 0, fn, "", keel::format("numkit:{}:badScaleopt", fn));
}

struct CorrArgs {
    const Value *yPtr;
    keel::i32 maxlag;
    stem::signal::XcorrScale scale;
};

CorrArgs parseCorrArgs(const Value &x, const Value &arg2, const Value &arg3, const Value &arg4,
                       const char *fn)
{
    CorrArgs out{ &x, -1, stem::signal::XcorrScale::None };
    const Value *trailing[3] = { &arg2, &arg3, &arg4 };
    keel::usize startIdx = 0;

    if (!arg2.isUnset() && !arg2.isEmpty()) {
        if (arg2.isChar() || arg2.isString()) {
            out.scale = parseScaleOpt(arg2, fn);
        } else if (arg2.numel() == 1) {
            out.maxlag = keel::abs(argcheck::expectedInteger(
                argcheck::expectedReal(arg2, 2, "maxlag", fn), 2, "maxlag", fn));
        } else {
            out.yPtr = &arg2;
        }
        startIdx = 1;
    }

    for (keel::usize i = startIdx; i < 3; ++i) {
        const Value &v = *trailing[i];
        if (v.isUnset() || v.isEmpty()) continue;
        if (v.isChar() || v.isString()) {
            out.scale = parseScaleOpt(v, fn);
        } else {
            const keel::i32 argPos = keel::as<keel::i32>(i) + 2;
            out.maxlag = keel::abs(argcheck::expectedInteger(
                argcheck::expectedReal(v, argPos, "maxlag", fn), argPos, "maxlag", fn));
        }
    }
    return out;
}

template <bool IsXcov>
void runCorrOrCov(keel::MutArrayRef<Value> outs, const Value &x, const Value &arg2,
                  const Value &arg3, const Value &arg4, const char *fn, keel::Allocator *mr)
{
    argcheck::checkNargout(outs.size(), 2u, fn);
    detail::requireNumericOrLogical(x, fn, "x", 1);
    const CorrArgs args = parseCorrArgs(x, arg2, arg3, arg4, fn);
    const Value &y = *args.yPtr;
    detail::requireNumericOrLogical(y, fn, "y", 2);

    const keel::usize outLen = stem::signal::xcov_length(x.numel(), y.numel(), args.maxlag);
    const bool isCol = (x.dims().rows() > 1 && x.dims().cols() == 1);
    const bool colOut = IsXcov ? (isCol && args.maxlag < 0) : isCol;
    const bool isCplx = x.isComplex() || y.isComplex();
    const ValueType vt = isCplx ? ValueType::COMPLEX : ValueType::DOUBLE;

    const bool wantLags = (outs.size() > 1u);
    Value rOut = (outLen > 0u)
        ? (colOut ? Value::matrixUninit(outLen, 1, vt, mr) : Value::matrixUninit(1, outLen, vt, mr))
        : (colOut ? Value::matrix(outLen, 1, vt, mr) : Value::matrix(1, outLen, vt, mr));
    Value lOut = wantLags
        ? ((outLen > 0u) ? Value::matrixUninit(1, outLen, ValueType::DOUBLE, mr)
                         : Value::matrix(1, outLen, ValueType::DOUBLE, mr))
        : Value();
    keel::MutArrayRef<keel::f64> lagsRef = wantLags
        ? keel::MutArrayRef<keel::f64>(lOut.doubleDataMut(), outLen)
        : keel::MutArrayRef<keel::f64>{};

    if (outLen > 0u) {
        keel::ArenaTemp scratch = keel::get_scratch(mr);
        if (isCplx) {
            keel::MutArrayRef<keel::c64> rRef(rOut.complexDataMut(), outLen);
            if constexpr (IsXcov) {
                (void)stem::signal::xcov(x.viewComplex(scratch), y.viewComplex(scratch),
                                         args.maxlag, args.scale, rRef, lagsRef, scratch.allocator());
            } else {
                (void)stem::signal::xcorr(x.viewComplex(scratch), y.viewComplex(scratch),
                                          args.maxlag, args.scale, rRef, lagsRef, scratch.allocator());
            }
        } else {
            keel::MutArrayRef<keel::f64> rRef(rOut.doubleDataMut(), outLen);
            if constexpr (IsXcov) {
                (void)stem::signal::xcov(x.viewDouble(scratch), y.viewDouble(scratch),
                                         args.maxlag, args.scale, rRef, lagsRef, scratch.allocator());
            } else {
                (void)stem::signal::xcorr(x.viewDouble(scratch), y.viewDouble(scratch),
                                          args.maxlag, args.scale, rRef, lagsRef, scratch.allocator());
            }
        }
    }

    outs[0] = keel::move(rOut);
    if (wantLags)
        outs[1] = keel::move(lOut);
}

} // namespace

void xcorr(keel::MutArrayRef<Value> outs, const Value &x, const Value &arg2, const Value &arg3,
           const Value &arg4, keel::Allocator *mr)
{
    runCorrOrCov<false>(outs, x, arg2, arg3, arg4, "xcorr", mr);
}

Value xcorr(const Value &x, const Value &arg2, const Value &arg3, const Value &arg4,
            keel::Allocator *mr)
{
    Value r;
    xcorr(keel::MutArrayRef<Value>(&r, 1u), x, arg2, arg3, arg4, mr);
    return r;
}

void xcov(keel::MutArrayRef<Value> outs, const Value &x, const Value &arg2, const Value &arg3,
          const Value &arg4, keel::Allocator *mr)
{
    runCorrOrCov<true>(outs, x, arg2, arg3, arg4, "xcov", mr);
}

Value xcov(const Value &x, const Value &arg2, const Value &arg3, const Value &arg4,
           keel::Allocator *mr)
{
    Value c;
    xcov(keel::MutArrayRef<Value>(&c, 1u), x, arg2, arg3, arg4, mr);
    return c;
}

} // namespace numkit::dsp
