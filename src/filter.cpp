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
#include <numkit/value/argcheck.hpp>
#include <numkit/value/error.hpp>
#include <numkit/value/value.hpp>
#include <numkit/value/value_factory.hpp>
#include <numkit/value/value_type.hpp>

namespace numkit::dsp {

void filter(const Value &b, const Value &a, const Value &x, const Value &zi,
            const Value & /*dim*/, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    argcheck::checkNargout(outs.size(), 2u, "filter");
    argcheck::ArgVoice fv;
    fv.badClass = "inputType";
    argcheck::requireNumericOrLogical(b, "filter", "b", 1, argcheck::Attr::None, fv);
    argcheck::requireNumericOrLogical(a, "filter", "a", 2, argcheck::Attr::None, fv);
    argcheck::requireNumericOrLogical(x, "filter", "x", 3, argcheck::Attr::None, fv);
    const bool hasZi = (!zi.isUnset() && !zi.isEmpty() && !zi.isText());
    if (hasZi)
        argcheck::requireNumericOrLogical(zi, "filter", "zi", 4, argcheck::Attr::None, fv);

    if (!b.isNonEmptyVector() || !a.isNonEmptyVector()) {
        const Value &bad = b.isNonEmptyVector() ? a : b;
        const char *name = b.isNonEmptyVector() ? "a" : "b";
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
    const keel::usize sigLen = (nx == 0) ? 0 : x.dims().firstNonSingletonExtent();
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
        Value rc = (nx > 0u) ? numkit::createLikeUninit(x, ValueType::COMPLEX, mr)
                             : numkit::createLike(x, ValueType::COMPLEX, mr);
        Value zfv = wantZf
            ? ((stateLen > 0u && zfCols > 0u) ? Value::matrixUninit(stateLen, zfCols, ValueType::COMPLEX, mr)
                                              : Value::matrix(stateLen, zfCols, ValueType::COMPLEX, mr))
            : Value();
        const keel::ArrayRef<keel::c64> ziRef = hasZi ? zi.viewComplex(scratch)
                                                      : keel::ArrayRef<keel::c64>{};
        keel::MutArrayRef<keel::c64> zfRef = wantZf
            ? keel::MutArrayRef<keel::c64>(zfv.complexDataMut(), stateLen * zfCols)
            : keel::MutArrayRef<keel::c64>{};
        keel::discard(stem::signal::filter_df2t_batch(
            b.viewComplex(scratch), a.viewComplex(scratch), x.viewComplex(scratch),
            sigLen, nSig, ziRef,
            {rc.complexDataMut(), nx}, zfRef,
            scratch.allocator()));
        outs[0] = keel::move(rc);
        if (wantZf) outs[1] = keel::move(zfv);
        return;
    }

    Value r = (nx > 0u) ? numkit::createLikeUninit(x, ValueType::DOUBLE, mr)
                        : numkit::createLike(x, ValueType::DOUBLE, mr);
    Value zfv = wantZf
        ? ((stateLen > 0u && zfCols > 0u) ? Value::matrixUninit(stateLen, zfCols, ValueType::DOUBLE, mr)
                                          : Value::matrix(stateLen, zfCols, ValueType::DOUBLE, mr))
        : Value();
    const keel::ArrayRef<keel::f64> ziRef = hasZi ? zi.viewDouble(scratch)
                                                  : keel::ArrayRef<keel::f64>{};
    keel::MutArrayRef<keel::f64> zfRef = wantZf
        ? keel::MutArrayRef<keel::f64>(zfv.doubleDataMut(), stateLen * zfCols)
        : keel::MutArrayRef<keel::f64>{};
    keel::discard(stem::signal::filter_df2t_batch(
        b.viewDouble(scratch), a.viewDouble(scratch), x.viewDouble(scratch),
        sigLen, nSig, ziRef,
        {r.doubleDataMut(), nx}, zfRef,
        scratch.allocator()));
    outs[0] = keel::move(r);
    if (wantZf) outs[1] = keel::move(zfv);
}

Value filter(const Value &b, const Value &a, const Value &x, const Value &zi, const Value &dim,
             keel::Allocator *mr)
{
    Value y;
    filter(b, a, x, zi, dim, keel::MutArrayRef<Value>(&y, 1u), mr);
    return y;
}

Value filtfilt(const Value &b, const Value &a, const Value &x, keel::Allocator *mr)
{
    argcheck::requireNumericOrLogical(b, "filtfilt", "b", 1);
    argcheck::requireNumericOrLogical(a, "filtfilt", "a", 2);
    argcheck::requireNumericOrLogical(x, "filtfilt", "x", 3);

    if (x.isComplex()) {
        const keel::usize nx = x.numel();
        Value xRe = Value::matrixUninit(x.dims().rows(), x.dims().cols(), ValueType::DOUBLE, mr);
        Value xIm = Value::matrixUninit(x.dims().rows(), x.dims().cols(), ValueType::DOUBLE, mr);
        keel::ArenaTemp scratch = keel::get_scratch(mr);
        const auto xv = x.viewComplex(scratch);
        keel::vmath::unpack_complex(xv.data(), xRe.doubleDataMut(), xIm.doubleDataMut(), nx);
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

    Value r = numkit::createLikeUninit(x, ValueType::DOUBLE, mr);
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
