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

struct CorrArgs {
    const Value *yPtr;
    keel::i32 maxlag;
    stem::signal::XcorrScale scale;
};

CorrArgs parseCorrArgs(const Value &x, const Value &arg2, const Value &arg3, const Value &arg4,
                       const char *fn)
{
    static constexpr argcheck::EnumChoice<stem::signal::XcorrScale> kScaleChoices[] = {
        {"none", stem::signal::XcorrScale::None},
        {"biased", stem::signal::XcorrScale::Biased},
        {"unbiased", stem::signal::XcorrScale::Unbiased},
        {"coeff", stem::signal::XcorrScale::Coeff},
        {"normalized", stem::signal::XcorrScale::Coeff},
    };

    CorrArgs out{&x, -1, stem::signal::XcorrScale::None};
    argcheck::SlotParser slots(fn, 2u, arg2, arg3, arg4);
    slots.consumeTrailingEnum(out.scale, kScaleChoices, "scaleopt", "badScaleopt", false);

    auto parseLag = [&](const Value &v, keel::i32 pos) {
        return keel::abs(argcheck::expectedInteger(
            argcheck::expectedReal(v, pos, "maxlag", fn), pos, "maxlag", fn));
    };

    if (slots.remaining() >= 2u) {
        if (const Value *y = slots.consumeIfPresent(/*treatEmptyAsOmitted=*/true))
            out.yPtr = y;
        if (const Value *lag = slots.consumeIfPresent(/*treatEmptyAsOmitted=*/true))
            out.maxlag = parseLag(*lag, slots.argPos(slots.pos() - 1u));
    } else if (slots.remaining() == 1u) {
        if (const Value *a = slots.consumeIfPresent(/*treatEmptyAsOmitted=*/true)) {
            if (a->numel() == 1u)
                out.maxlag = parseLag(*a, slots.argPos(slots.pos() - 1u));
            else
                out.yPtr = a;
        }
    }
    slots.expectEnd();
    return out;
}

template <bool IsXcov>
void runCorrOrCov(const Value &x, const Value &arg2, const Value &arg3, const Value &arg4,
                  const char *fn, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    argcheck::checkNargout(outs.size(), 2u, fn);
    argcheck::requireNumericOrLogical(x, fn, "x", 1);
    const CorrArgs args = parseCorrArgs(x, arg2, arg3, arg4, fn);
    const Value &y = *args.yPtr;
    argcheck::requireNumericOrLogical(y, fn, "y", 2);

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
                keel::discard(stem::signal::xcov(x.viewComplex(scratch), y.viewComplex(scratch),
                                         args.maxlag, args.scale, rRef, lagsRef, scratch.allocator()));
            } else {
                keel::discard(stem::signal::xcorr(x.viewComplex(scratch), y.viewComplex(scratch),
                                          args.maxlag, args.scale, rRef, lagsRef, scratch.allocator()));
            }
        } else {
            keel::MutArrayRef<keel::f64> rRef(rOut.doubleDataMut(), outLen);
            if constexpr (IsXcov) {
                keel::discard(stem::signal::xcov(x.viewDouble(scratch), y.viewDouble(scratch),
                                         args.maxlag, args.scale, rRef, lagsRef, scratch.allocator()));
            } else {
                keel::discard(stem::signal::xcorr(x.viewDouble(scratch), y.viewDouble(scratch),
                                          args.maxlag, args.scale, rRef, lagsRef, scratch.allocator()));
            }
        }
    }

    outs[0] = keel::move(rOut);
    if (wantLags)
        outs[1] = keel::move(lOut);
}

} // namespace

void xcorr(const Value &x, const Value &arg2, const Value &arg3, const Value &arg4,
           keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    runCorrOrCov<false>(x, arg2, arg3, arg4, "xcorr", outs, mr);
}

Value xcorr(const Value &x, const Value &arg2, const Value &arg3, const Value &arg4,
            keel::Allocator *mr)
{
    Value r;
    xcorr(x, arg2, arg3, arg4, keel::MutArrayRef<Value>(&r, 1u), mr);
    return r;
}

void xcov(const Value &x, const Value &arg2, const Value &arg3, const Value &arg4,
          keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    runCorrOrCov<true>(x, arg2, arg3, arg4, "xcov", outs, mr);
}

Value xcov(const Value &x, const Value &arg2, const Value &arg3, const Value &arg4,
           keel::Allocator *mr)
{
    Value c;
    xcov(x, arg2, arg3, arg4, keel::MutArrayRef<Value>(&c, 1u), mr);
    return c;
}

} // namespace numkit::dsp
