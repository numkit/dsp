// modules/dsp/src/windows_metrics.cpp
//
// Thin, loop-free wrappers delegating window generation, RMS, and dB conversions
// directly to stem::signal (single source of truth).

#include "dsp_internal.hpp"
#include <numkit/dsp.hpp>

#include <keel/algo.h>
#include <keel/arena.h>
#include <keel/array.h>
#include <keel/complex.h>
#include <keel/core.h>
#include <keel/format.h>
#include <keel/math.h>
#include <keel/memory.h>
#include <keel/ref.h>
#include <keel/string.h>
#include <stem/signal.h>

#include <numkit/value/coercions.hpp>
#include <numkit/value/reductions.hpp>
#include <numkit/value/tensor_ops.hpp>
#include <numkit/value/value_factory.hpp>

namespace numkit::dsp {

namespace {

keel::usize checkWindowLen(const Value &lVal, keel::StringRef fn)
{
    const keel::f64 raw = argcheck::expectedReal(lVal, 1, "l", fn);
    if (!keel::is_finite(raw) || raw < 0.0) {
        throw Error(keel::format("{}: window length must be a finite non-negative integer", fn),
                    0, 0, fn, "", keel::format("numkit:{}:invalidLength", fn));
    }
    return keel::as<keel::usize>(keel::round_i64(raw));
}

bool parsePeriodicFlag(const Value &sflag, keel::StringRef fn)
{
    if (sflag.isUnset() || sflag.isEmpty()) return false;
    if (!sflag.isText()) {
        throw Error(keel::format("{}: sampling flag must be text", fn),
                    0, 0, fn, "", keel::format("numkit:{}:invalidOption", fn));
    }
    keel::String low = sflag.toString();
    low.to_ascii_lower_in_place();
    if (low == "periodic" || low == "p") return true;
    if (low == "symmetric" || low == "s") return false;
    throw Error(keel::format("{}: unrecognized option '{}'", fn, sflag.toString()),
                0, 0, fn, "", keel::format("numkit:{}:invalidOption", fn));
}

template <typename Fn>
Value buildWindow(const Value &lVal, const Value &sflag, keel::StringRef fn,
                  bool allowPeriodic, Fn &&fillSym, keel::Allocator *mr)
{
    const keel::usize n = checkWindowLen(lVal, fn);
    const bool periodic = allowPeriodic ? parsePeriodicFlag(sflag, fn) : false;
    if (n == 0u) return Value::matrix(0u, 1u, ValueType::DOUBLE, mr);
    Value out = Value::matrix(n, 1u, ValueType::DOUBLE, mr);
    if (!periodic) {
        fillSym(keel::MutArrayRef<keel::f64>(out.dataMut<keel::f64>(), n));
    } else {
        keel::ArenaTemp scratch = keel::get_scratch(mr);
        keel::Array<keel::f64> tmp(n + 1u, 0.0, scratch.allocator());
        fillSym(tmp.as_mut_ref());
        keel::copy_n(tmp.data(), n, out.dataMut<keel::f64>());
    }
    return out;
}

template <typename FnReal, typename FnCplx>
Value mapDb(const Value &x, FnReal &&fnReal, FnCplx &&fnCplx, keel::Allocator *mr)
{
    const bool isSingle = (x.type() == ValueType::SINGLE || x.type() == ValueType::COMPLEX_SINGLE);
    Value out = numkit::createForDimsUninit(x.dims(), ValueType::DOUBLE, mr);
    const keel::usize n = x.numel();
    if (n > 0u) {
        keel::MutArrayRef<keel::f64> dst(out.dataMut<keel::f64>(), n);
        keel::ArenaTemp scratch = keel::get_scratch(mr);
        if (x.isComplex()) {
            fnCplx(coerce::viewComplex(x, scratch), dst);
        } else {
            fnReal(coerce::viewDouble(x, scratch), dst);
        }
    }
    return coerce::narrowDoubleToSingleIf(keel::move(out), isSingle, mr);
}

} // namespace

Value hann(const Value &l, const Value &sflag, keel::Allocator *mr)
{
    return buildWindow(l, sflag, "hann", true,
                       [](keel::MutArrayRef<keel::f64> out) { stem::signal::hann(out); }, mr);
}

Value hamming(const Value &l, const Value &sflag, keel::Allocator *mr)
{
    return buildWindow(l, sflag, "hamming", true,
                       [](keel::MutArrayRef<keel::f64> out) { stem::signal::hamming(out); }, mr);
}

Value blackman(const Value &l, const Value &sflag, keel::Allocator *mr)
{
    return buildWindow(l, sflag, "blackman", true,
                       [](keel::MutArrayRef<keel::f64> out) { stem::signal::blackman(out); }, mr);
}

Value window(const Value &kind, const Value &l, keel::Allocator *mr)
{
    if (!kind.isText()) {
        throw Error("window: kind must be text", 0, 0, "window", "", "numkit:window:invalidKind");
    }
    keel::String low = kind.toString();
    low.to_ascii_lower_in_place();
    if (low == "hann" || low == "hanning") return hann(l, Value(), mr);
    if (low == "hamming") return hamming(l, Value(), mr);
    if (low == "blackman") return blackman(l, Value(), mr);
    if (low == "bartlett") {
        return buildWindow(l, Value(), "window", false,
                           [](keel::MutArrayRef<keel::f64> out) { stem::signal::bartlett(out); }, mr);
    }
    if (low == "rectwin" || low == "rect") {
        return buildWindow(l, Value(), "window", false,
                           [](keel::MutArrayRef<keel::f64> out) { stem::signal::rectwin(out); }, mr);
    }
    if (low == "flattopwin" || low == "flattop") {
        return buildWindow(l, Value(), "window", false,
                           [](keel::MutArrayRef<keel::f64> out) { stem::signal::flattopwin(out); }, mr);
    }
    throw Error(keel::format("window: unknown window '{}'", kind.toString()),
                0, 0, "window", "", "numkit:window:unknownKind");
}

Value rms(const Value &x, const Value &dim, keel::Allocator *mr)
{
    const bool isSingle = (x.type() == ValueType::SINGLE || x.type() == ValueType::COMPLEX_SINGLE);
    const keel::i32 reqDim = (!dim.isUnset() && !dim.isEmpty()) ? argcheck::dimArg(dim, "rms") : 0;
    const keel::i32 resDim = numkit::resolveDim(x, reqDim, "rms");
    if (x.isEmpty()) {
        return coerce::narrowDoubleToSingleIf(
            numkit::emptyReductionResult(x, reqDim, ValueType::DOUBLE, keel::kNaN, mr), isSingle, mr);
    }
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    Value work = x;
    if (x.isComplex()) {
        work = numkit::createForDimsUninit(x.dims(), ValueType::DOUBLE, scratch.allocator());
        stem::signal::complex_abs(coerce::viewComplex(x, scratch),
                                  {work.dataMut<keel::f64>(), work.numel()});
    }
    Value out = numkit::applyAlongDim(work, resDim,
        [](keel::usize, const keel::f64 *slice, keel::usize n) {
            return stem::signal::slice_rms(keel::ArrayRef<keel::f64>(slice, n));
        }, mr);
    return coerce::narrowDoubleToSingleIf(keel::move(out), isSingle, mr);
}

Value db2mag(const Value &ydb, keel::Allocator *mr)
{
    return mapDb(
        ydb,
        [](keel::ArrayRef<keel::f64> in, keel::MutArrayRef<keel::f64> dst) { stem::signal::db2mag(in, dst); },
        [](keel::ArrayRef<keel::c64> in, keel::MutArrayRef<keel::f64> dst) { stem::signal::db2mag(in, dst); },
        mr);
}

Value mag2db(const Value &y, keel::Allocator *mr)
{
    return mapDb(
        y,
        [](keel::ArrayRef<keel::f64> in, keel::MutArrayRef<keel::f64> dst) { stem::signal::mag2db(in, dst); },
        [](keel::ArrayRef<keel::c64> in, keel::MutArrayRef<keel::f64> dst) { stem::signal::mag2db(in, dst); },
        mr);
}

} // namespace numkit::dsp
