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
#include <numkit/value/coercions.hpp>

namespace numkit::dsp {

namespace {

struct CorrArgs {
    const Value *yPtr;
    bool hasY;
    keel::i32 maxlag;
    stem::signal::XcorrScale scale;
};

CorrArgs parseCorrArgs(const Value &x, const Value &arg2, const Value &arg3, const Value &arg4,
                       keel::StringRef fn)
{
    static constexpr argcheck::EnumChoice<stem::signal::XcorrScale> kScaleChoices[] = {
        {"none", stem::signal::XcorrScale::None},
        {"biased", stem::signal::XcorrScale::Biased},
        {"unbiased", stem::signal::XcorrScale::Unbiased},
        {"coeff", stem::signal::XcorrScale::Coeff},
        {"normalized", stem::signal::XcorrScale::Coeff},
    };

    CorrArgs out{&x, false, -1, stem::signal::XcorrScale::None};
    argcheck::SlotParser slots(fn, 2u, arg2, arg3, arg4);
    slots.consumeTrailingEnum(out.scale, kScaleChoices, "scaleopt", "badScaleopt", false);

    auto parseLag = [&](const Value &v, keel::i32 pos) {
        return keel::abs(argcheck::expectedInteger(
            argcheck::expectedReal(v, pos, "maxlag", fn), pos, "maxlag", fn));
    };

    if (slots.remaining() >= 2u) {
        if (const Value *y = slots.consumeIfPresent(/*treatEmptyAsOmitted=*/true)) {
            out.yPtr = y;
            out.hasY = true;
        }
        if (const Value *lag = slots.consumeIfPresent(/*treatEmptyAsOmitted=*/true))
            out.maxlag = parseLag(*lag, slots.argPos(slots.pos() - 1u));
    } else if (slots.remaining() == 1u) {
        if (const Value *a = slots.consumeIfPresent(/*treatEmptyAsOmitted=*/true)) {
            if (a->numel() == 1u) {
                out.maxlag = parseLag(*a, slots.argPos(slots.pos() - 1u));
            } else {
                out.yPtr = a;
                out.hasY = true;
            }
        }
    }
    slots.expectEnd();
    return out;
}

template <bool IsXcov>
void runCorrOrCov(const Value &x, const Value &arg2, const Value &arg3, const Value &arg4,
                  keel::StringRef fn, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    argcheck::checkNargout(outs.size(), 2u, fn);
    argcheck::requireNumericOrLogical(x, fn, "x", 1);
    if (x.dims().ndim() > 2u)
        throw Error(keel::format("{}: input must be at most 2-D", fn), 0, 0, fn, "",
                    keel::format("numkit:{}:expected2D", fn));
    const CorrArgs args = parseCorrArgs(x, arg2, arg3, arg4, fn);
    const Value &y = *args.yPtr;
    argcheck::requireNumericOrLogical(y, fn, "y", 2);
    if (y.dims().ndim() > 2u)
        throw Error(keel::format("{}: input must be at most 2-D", fn), 0, 0, fn, "",
                    keel::format("numkit:{}:expected2D", fn));
    if (args.hasY && (!x.dims().isVector() || !y.dims().isVector()))
        throw Error(keel::format("{}: cross-correlation requires vector inputs", fn),
                    0, 0, fn, "", keel::format("numkit:{}:matrixCross", fn));

    const bool wantLags = (outs.size() > 1u);
    const bool isCplx = x.isComplex() || y.isComplex();
    const ValueType vt = isCplx ? ValueType::COMPLEX : ValueType::DOUBLE;

    if (!args.hasY && !x.dims().isVector()) {
        const keel::usize rows = x.dims().rows();
        const keel::usize cols = x.dims().cols();
        const keel::usize outLen = stem::signal::xcov_length(rows, rows, args.maxlag);
        const keel::usize outCols = cols * cols;
        Value rOut = Value::matrixUninit(outLen, outCols, vt, mr);
        Value lOut = wantLags ? Value::matrixUninit(1u, outLen, ValueType::DOUBLE, mr) : Value();
        keel::MutArrayRef<keel::f64> lagsRef = wantLags
            ? keel::MutArrayRef<keel::f64>(lOut.dataMut<keel::f64>(), outLen)
            : keel::MutArrayRef<keel::f64>{};
        if (outLen > 0u && cols > 0u) {
            keel::ArenaTemp scratch = keel::get_scratch(mr);
            if (isCplx) {
                keel::discard(stem::signal::xcorr_matrix_auto(
                    keel::MatRef<keel::c64>(coerce::viewComplex(x, scratch), rows, cols), args.maxlag, args.scale,
                    IsXcov,
                    keel::MutMatRef<keel::c64>(keel::MutArrayRef<keel::c64>(rOut.dataMut<keel::c64>(), outLen * outCols),
                                               outLen, outCols),
                    lagsRef, scratch.allocator()));
            } else {
                keel::discard(stem::signal::xcorr_matrix_auto(
                    keel::MatRef<keel::f64>(coerce::viewDouble(x, scratch), rows, cols), args.maxlag, args.scale,
                    IsXcov,
                    keel::MutMatRef<keel::f64>(keel::MutArrayRef<keel::f64>(rOut.dataMut<keel::f64>(), outLen * outCols),
                                               outLen, outCols),
                    lagsRef, scratch.allocator()));
            }
        }
        outs[0] = keel::move(rOut);
        if (wantLags) outs[1] = keel::move(lOut);
        return;
    }

    const keel::usize outLen = stem::signal::xcov_length(x.numel(), y.numel(), args.maxlag);
    const bool colOut = (x.dims().rows() > 1 && x.dims().cols() == 1);

    Value rOut = (outLen > 0u)
        ? (colOut ? Value::matrixUninit(outLen, 1, vt, mr) : Value::matrixUninit(1, outLen, vt, mr))
        : (colOut ? Value::matrix(outLen, 1, vt, mr) : Value::matrix(1, outLen, vt, mr));
    Value lOut = wantLags
        ? ((outLen > 0u) ? Value::matrixUninit(1, outLen, ValueType::DOUBLE, mr)
                         : Value::matrix(1, outLen, ValueType::DOUBLE, mr))
        : Value();
    keel::MutArrayRef<keel::f64> lagsRef = wantLags
        ? keel::MutArrayRef<keel::f64>(lOut.dataMut<keel::f64>(), outLen)
        : keel::MutArrayRef<keel::f64>{};

    if (outLen > 0u) {
        keel::ArenaTemp scratch = keel::get_scratch(mr);
        if (isCplx) {
            keel::MutArrayRef<keel::c64> rRef(rOut.dataMut<keel::c64>(), outLen);
            if constexpr (IsXcov) {
                keel::discard(stem::signal::xcov(coerce::viewComplex(x, scratch), coerce::viewComplex(y, scratch),
                                         args.maxlag, args.scale, rRef, lagsRef, scratch.allocator()));
            } else {
                keel::discard(stem::signal::xcorr(coerce::viewComplex(x, scratch), coerce::viewComplex(y, scratch),
                                          args.maxlag, args.scale, rRef, lagsRef, scratch.allocator()));
            }
        } else {
            keel::MutArrayRef<keel::f64> rRef(rOut.dataMut<keel::f64>(), outLen);
            if constexpr (IsXcov) {
                keel::discard(stem::signal::xcov(coerce::viewDouble(x, scratch), coerce::viewDouble(y, scratch),
                                         args.maxlag, args.scale, rRef, lagsRef, scratch.allocator()));
            } else {
                keel::discard(stem::signal::xcorr(coerce::viewDouble(x, scratch), coerce::viewDouble(y, scratch),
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
