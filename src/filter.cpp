// modules/dsp/src/filter.cpp
//
// DF2T rational IIR/FIR filter and zero-phase forward-backward filtfilt.

#include "dsp_internal.hpp"

#include <keel/arena.h>
#include <keel/complex.h>
#include <keel/core.h>
#include <keel/format.h>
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

bool isVectorValue(const Value &v) noexcept
{
    if (v.numel() == 0) return false;
    const Dims &d = v.dims();
    return d.ndim() <= 2 && (d.dim(0) == 1 || d.dim(1) == 1);
}

keel::usize firstNonSingletonExtent(const Value &x) noexcept
{
    const Dims &d = x.dims();
    for (keel::i32 k = 0; k < d.ndim(); ++k)
        if (d.dim(k) != 1) return d.dim(k);
    return x.numel();
}

void requireFilterInputType(const Value &v, const char *name)
{
    if (!v.isNumeric() && !v.isLogical()) {
        throw Error(keel::format("filter: {} must be numeric or logical (type is {}).",
                                 name, mtypeName(v.type())),
                    0, 0, "filter", "", "numkit:filter:inputType");
    }
}

} // namespace

void filter(keel::MutArrayRef<Value> outs, const Value &b, const Value &a, const Value &x,
            const Value &zi, const Value & /*dim*/, keel::Allocator *mr)
{
    argcheck::checkNargout(outs.size(), 2u, "filter");
    requireFilterInputType(b, "b");
    requireFilterInputType(a, "a");
    requireFilterInputType(x, "x");
    const bool hasZi = (!zi.isUnset() && !zi.isEmpty() && !zi.isChar() && !zi.isString());
    if (hasZi)
        requireFilterInputType(zi, "zi");

    if (!isVectorValue(b) || !isVectorValue(a)) {
        const Value &bad = isVectorValue(b) ? a : b;
        const char *name = isVectorValue(b) ? "a" : "b";
        const Dims &d = bad.dims();
        throw Error(keel::format("filter: b and a must be non-empty vectors ({} is {}x{}).",
                                 name, d.dim(0), d.dim(1)),
                    0, 0, "filter", "", "numkit:filter:notVector");
    }

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    if (a.viewComplex(scratch)[0] == keel::c64(0.0, 0.0)) {
        throw Error("filter: first denominator coefficient a(1) must be non-zero (got 0).",
                    0, 0, "filter", "", "numkit:filter:zeroLead");
    }

    const keel::usize nb = b.numel(), na = a.numel(), nx = x.numel();
    const bool isCplx = b.isComplex() || a.isComplex() || x.isComplex() || (hasZi && zi.isComplex());
    const keel::usize sigLen = (nx == 0) ? 0 : firstNonSingletonExtent(x);
    const keel::usize nSig = (sigLen > 0) ? (nx / sigLen) : 0;
    const keel::usize stateLen = keel::max(nb, na) - 1;

    if (hasZi) {
        const keel::usize ziLen = zi.numel();
        const bool perSignal = nSig > 1 && ziLen == stateLen * nSig;
        if (!(ziLen == stateLen || perSignal)) {
            throw Error(keel::format("filter: zi must have max(length(a),length(b))-1 = {} elements per signal (got {}).",
                                     stateLen, ziLen),
                        0, 0, "filter", "", "numkit:filter:invalidInitialConditions");
        }
    }

    const keel::usize zfCols = (nSig > 0) ? nSig : 1;
    const bool wantZf = (outs.size() > 1u);
    if (isCplx) {
        Value rc = (nx > 0u) ? ops::createLikeUninit(x, ValueType::COMPLEX, mr)
                             : ops::createLike(x, ValueType::COMPLEX, mr);
        Value zfv = wantZf
            ? ((stateLen > 0u && zfCols > 0u) ? Value::matrixUninit(stateLen, zfCols, ValueType::COMPLEX, mr)
                                              : Value::matrix(stateLen, zfCols, ValueType::COMPLEX, mr))
            : Value();
        const keel::ArrayRef<keel::c64> ziRef = hasZi ? zi.viewComplex(scratch)
                                                      : keel::ArrayRef<keel::c64>{};
        keel::MutArrayRef<keel::c64> zfRef = wantZf
            ? keel::MutArrayRef<keel::c64>(zfv.complexDataMut(), stateLen * zfCols)
            : keel::MutArrayRef<keel::c64>{};
        (void)stem::signal::filter_df2t_batch(
            b.viewComplex(scratch), a.viewComplex(scratch), x.viewComplex(scratch),
            sigLen, nSig, ziRef,
            {rc.complexDataMut(), nx}, zfRef,
            scratch.allocator());
        outs[0] = keel::move(rc);
        if (wantZf) outs[1] = keel::move(zfv);
        return;
    }

    Value r = (nx > 0u) ? ops::createLikeUninit(x, ValueType::DOUBLE, mr)
                        : ops::createLike(x, ValueType::DOUBLE, mr);
    Value zfv = wantZf
        ? ((stateLen > 0u && zfCols > 0u) ? Value::matrixUninit(stateLen, zfCols, ValueType::DOUBLE, mr)
                                          : Value::matrix(stateLen, zfCols, ValueType::DOUBLE, mr))
        : Value();
    const keel::ArrayRef<keel::f64> ziRef = hasZi ? zi.viewDouble(scratch)
                                                  : keel::ArrayRef<keel::f64>{};
    keel::MutArrayRef<keel::f64> zfRef = wantZf
        ? keel::MutArrayRef<keel::f64>(zfv.doubleDataMut(), stateLen * zfCols)
        : keel::MutArrayRef<keel::f64>{};
    (void)stem::signal::filter_df2t_batch(
        b.viewDouble(scratch), a.viewDouble(scratch), x.viewDouble(scratch),
        sigLen, nSig, ziRef,
        {r.doubleDataMut(), nx}, zfRef,
        scratch.allocator());
    outs[0] = keel::move(r);
    if (wantZf) outs[1] = keel::move(zfv);
}

Value filter(const Value &b, const Value &a, const Value &x, const Value &zi, const Value &dim,
             keel::Allocator *mr)
{
    Value y;
    filter(keel::MutArrayRef<Value>(&y, 1u), b, a, x, zi, dim, mr);
    return y;
}

Value filtfilt(const Value &b, const Value &a, const Value &x, keel::Allocator *mr)
{
    detail::requireNumericOrLogical(b, "filtfilt", "b", 1);
    detail::requireNumericOrLogical(a, "filtfilt", "a", 2);
    detail::requireNumericOrLogical(x, "filtfilt", "x", 3);

    if (x.isComplex()) {
        const keel::usize nx = x.numel();
        Value xRe = Value::matrixUninit(x.dims().rows(), x.dims().cols(), ValueType::DOUBLE, mr);
        Value xIm = Value::matrixUninit(x.dims().rows(), x.dims().cols(), ValueType::DOUBLE, mr);
        keel::vmath::unpack_complex(x.complexData(), xRe.doubleDataMut(), xIm.doubleDataMut(), nx);
        Value yRe = filtfilt(b, a, xRe, mr);
        Value yIm = filtfilt(b, a, xIm, mr);
        Value out = Value::matrixUninit(x.dims().rows(), x.dims().cols(), ValueType::COMPLEX, mr);
        keel::vmath::pack_complex(yRe.doubleData(), yIm.doubleData(), out.complexDataMut(), nx);
        return out;
    }

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto bv = b.viewDouble(scratch);
    const auto av = a.viewDouble(scratch);
    const auto xv = x.viewDouble(scratch);

    if (av.empty() || av[0] == 0.0)
        throw Error("filtfilt: a(1) must be nonzero", 0, 0, "filtfilt", "", "numkit:filtfilt:zeroLead");

    Value r = ops::createLikeUninit(x, ValueType::DOUBLE, mr);
    if (xv.empty()) return r;

    const keel::Error err = stem::signal::filtfilt(
        bv, av, xv, {r.doubleDataMut(), xv.size()}, scratch.allocator());
    if (err.code == keel::ErrorCode::Singular)
        throw Error("filtfilt: a(1) must be nonzero", 0, 0, "filtfilt", "", "numkit:filtfilt:zeroLead");
    if (!err.is_ok())
        throw Error("filtfilt: input signal too short for filter order",
                    0, 0, "filtfilt", "", "numkit:filtfilt:tooShort");
    return r;
}

} // namespace numkit::dsp
