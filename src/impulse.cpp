#include <keel/algo.h>
#include <keel/arena.h>
#include <keel/core.h>
#include <keel/ref.h>
#include <stem/signal.h>

#include <numkit/dsp.hpp>
#include <numkit/value/argcheck.hpp>
#include <numkit/value/error.hpp>
#include <numkit/value/value.hpp>
#include <numkit/value/coercions.hpp>

#include "dsp_internal.hpp"

namespace numkit::dsp {

namespace {

Value impulseImpl(const Value &b, const Value &a, const Value &t, keel::Allocator *mr)
{
    argcheck::requireNumericOrLogical(b, "impulse", "b", 1);
    argcheck::requireNumericOrLogical(a, "impulse", "a", 2);
    if (!b.dims().isVector() && !b.isScalar()) {
        throw Error("impulse: numerator B must be a vector",
                    0, 0, "impulse", "", "numkit:impulse:notVector");
    }
    if (!a.dims().isVector() && !a.isScalar()) {
        throw Error("impulse: denominator A must be a vector",
                    0, 0, "impulse", "", "numkit:impulse:notVector");
    }
    if (a.isEmpty()) {
        throw Error("impulse: denominator A must not be empty",
                    0, 0, "impulse", "", "numkit:impulse:emptyDen");
    }

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::ArrayRef<keel::f64> tRef{};
    keel::Array<keel::f64> defaultT(scratch.allocator());
    if (t.isUnset()) {
        const keel::usize nDef = 201u;
        defaultT.resize(nDef);
        keel::iota(defaultT.as_mut_ref(), 0.0);
        keel::transform(defaultT.as_ref(), [](keel::f64 k) { return 0.05 * k; }, defaultT.as_mut_ref());
        tRef = defaultT.as_ref();
    } else {
        argcheck::requireNumericOrLogical(t, "impulse", "t", 3, argcheck::Attr::Real);
        tRef = coerce::viewDouble(t, scratch);
    }

    const keel::usize nT = tRef.size();
    if (nT == 0u) {
        return Value::matrix(0u, 1u, (!b.isComplex() && !a.isComplex()) ? ValueType::DOUBLE : ValueType::COMPLEX, mr);
    }

    if (!b.isComplex() && !a.isComplex()) {
        Value h = Value::matrixUninit(nT, 1u, ValueType::DOUBLE, mr);
        const keel::Error err = stem::signal::analog_impulse_response(
            coerce::viewDouble(b, scratch), coerce::viewDouble(a, scratch), tRef,
            keel::MutArrayRef<keel::f64>(h.dataMut<keel::f64>(), nT), scratch.allocator());
        if (!err.is_ok()) {
            throw Error("impulse: invalid transfer function denominator",
                        0, 0, "impulse", "", "numkit:impulse:failed");
        }
        return h;
    }

    Value h = Value::matrixUninit(nT, 1u, ValueType::COMPLEX, mr);
    const keel::Error err = stem::signal::analog_impulse_response(
        coerce::viewComplex(b, scratch), coerce::viewComplex(a, scratch), tRef, false,
        keel::MutArrayRef<keel::c64>(h.dataMut<keel::c64>(), nT), scratch.allocator());
    if (!err.is_ok()) {
        throw Error("impulse: invalid transfer function denominator",
                    0, 0, "impulse", "", "numkit:impulse:failed");
    }
    return h;
}

} // namespace

void impulse(const Value &b,
             const Value &a,
             const Value &t,
             keel::MutArrayRef<Value> outs,
             keel::Allocator *mr)
{
    if (outs.size() > 3u) {
        throw Error("impulse: too many output arguments",
                    0, 0, "impulse", "", "numkit:impulse:tooManyOutputs");
    }
    Value h = impulseImpl(b, a, t, mr);
    if (outs.size() >= 1u) outs[0] = keel::move(h);
    if (outs.size() >= 2u) outs[1] = Value::matrix(0u, 0u, ValueType::DOUBLE, mr);
    if (outs.size() >= 3u) outs[2] = Value::matrix(0u, 0u, ValueType::DOUBLE, mr);
}

Value impulse(const Value &b,
              const Value &a,
              const Value &t,
              keel::Allocator *mr)
{
    Value out;
    impulse(b, a, t, keel::MutArrayRef<Value>(&out, 1u), mr);
    return out;
}

} // namespace numkit::dsp
