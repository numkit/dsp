// toolboxes/signal/src/digital_filtering/filter.cpp
//
// Thin Value wrappers for DF2T IIR filter and zero-phase filtfilt delegating to stem::signal.

#include <keel/arena.h>
#include <keel/array.h>
#include <keel/complex.h>
#include <keel/core.h>
#include <keel/format.h>
#include <keel/math.h>
#include <keel/memory.h>
#include <keel/vmath.h>
#include <stem/signal.h>

#include <numkit/dsp/filter.hpp>
#include <numkit/ops/helpers.hpp>
#include <numkit/value/error.hpp>
#include <numkit/value/value.hpp>
#include <numkit/value/value_type.hpp>
#include "filter_detail.hpp"

namespace numkit::signal {

keel::Array<keel::c64> toComplexBuf(const Value &v, keel::usize n, keel::Allocator *mr)
{
    keel::Array<keel::c64> out(n, mr);
    v.copyAsComplex({out.data(), n});
    return out;
}

keel::usize firstNonSingletonExtent(const Value &x)
{
    const Dims &d = x.dims();
    for (keel::i32 k = 0; k < d.ndim(); ++k)
        if (d.dim(k) != 1) return d.dim(k);
    return x.numel();
}

namespace {

bool isVectorValue(const Value &v)
{
    if (v.numel() == 0) return false;
    const Dims &d = v.dims();
    return d.ndim() <= 2 && (d.dim(0) == 1 || d.dim(1) == 1);
}

void requireNumericOrLogical(const Value &v, const char *name)
{
    if (!v.isNumeric() && !v.isLogical())
        throw Error(keel::format("filter: {} must be numeric or logical (type is {}).",
                                 name, mtypeName(v.type())),
                    0, 0, "filter", "", "numkit:filter:inputType");
}

} // namespace

FilterPlan filter_argcheck(const Value &b, const Value &a, const Value &x, const Value &zi)
{
    requireNumericOrLogical(b, "b");
    requireNumericOrLogical(a, "a");
    requireNumericOrLogical(x, "x");
    const bool hasZi = zi.numel() > 0;
    if (hasZi) requireNumericOrLogical(zi, "zi");

    if (!isVectorValue(b) || !isVectorValue(a)) {
        const Value &bad = isVectorValue(b) ? a : b;
        const char *name = isVectorValue(b) ? "a" : "b";
        const Dims &d = bad.dims();
        throw Error(keel::format("filter: b and a must be non-empty vectors ({} is {}x{}).",
                                 name, d.dim(0), d.dim(1)),
                    0, 0, "filter", "", "numkit:filter:notVector");
    }

    if (a.elemAsComplex(0) == keel::c64(0.0, 0.0))
        throw Error("filter: first denominator coefficient a(1) must be non-zero (got 0).",
                    0, 0, "filter", "", "numkit:filter:zeroLead");

    FilterPlan p;
    p.nb = b.numel();
    p.na = a.numel();
    p.nx = x.numel();
    p.complex = b.isComplex() || a.isComplex() || x.isComplex() || (hasZi && zi.isComplex());
    p.sigLen = (p.nx == 0) ? 0 : firstNonSingletonExtent(x);
    p.nSig = (p.sigLen > 0) ? p.nx / p.sigLen : 0;
    p.stateLen = keel::max(p.nb, p.na) - 1;

    if (hasZi) {
        const keel::usize ziLen = zi.numel();
        const bool perSignal = p.nSig > 1 && ziLen == p.stateLen * p.nSig;
        if (!(ziLen == p.stateLen || perSignal))
            throw Error(keel::format("filter: zi must have max(length(a),length(b))-1 = {} elements per signal (got {}).",
                                     p.stateLen, ziLen),
                        0, 0, "filter", "", "numkit:filter:invalidInitialConditions");
    }
    return p;
}

static FilterState runFilter(const FilterPlan &p, const Value &b, const Value &a,
                             const Value &x, const Value &zi, keel::Allocator *mr)
{
    const bool hasZi = zi.numel() > 0;
    const keel::usize zfCols = (p.nSig > 0) ? p.nSig : 1;
    keel::ArenaTemp scratch = keel::get_scratch(mr);

    if (p.complex) {
        Value rc = ops::createLike(x, ValueType::COMPLEX, mr);
        Value zfv = Value::matrix(p.stateLen, zfCols, ValueType::COMPLEX, mr);
        const keel::ArrayRef<keel::c64> ziRef = hasZi ? zi.viewComplex(scratch) : keel::ArrayRef<keel::c64>{};
        (void)stem::signal::filter_df2t_batch(
            b.viewComplex(scratch), a.viewComplex(scratch), x.viewComplex(scratch),
            p.sigLen, p.nSig, ziRef,
            {rc.complexDataMut(), p.nx}, {zfv.complexDataMut(), p.stateLen * zfCols},
            scratch.allocator());
        return {keel::move(rc), keel::move(zfv)};
    }

    Value r = ops::createLike(x, ValueType::DOUBLE, mr);
    Value zfv = Value::matrix(p.stateLen, zfCols, ValueType::DOUBLE, mr);
    const keel::ArrayRef<keel::f64> ziRef = hasZi ? zi.viewDouble(scratch) : keel::ArrayRef<keel::f64>{};
    (void)stem::signal::filter_df2t_batch(
        b.viewDouble(scratch), a.viewDouble(scratch), x.viewDouble(scratch),
        p.sigLen, p.nSig, ziRef,
        {r.doubleDataMut(), p.nx}, {zfv.doubleDataMut(), p.stateLen * zfCols},
        scratch.allocator());
    return {keel::move(r), keel::move(zfv)};
}

Value filter(const Value &b, const Value &a, const Value &x, keel::Allocator *mr)
{
    const FilterPlan p = filter_argcheck(b, a, x, Value());
    return runFilter(p, b, a, x, Value(), mr).y;
}

FilterState filter(const Value &b, const Value &a, const Value &x, const Value &zi, keel::Allocator *mr)
{
    const FilterPlan p = filter_argcheck(b, a, x, zi);
    return runFilter(p, b, a, x, zi, mr);
}

Value filtfilt(const Value &b, const Value &a, const Value &x, keel::Allocator *mr)
{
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
    const keel::usize nb = b.numel(), na = a.numel(), nx = x.numel();
    const keel::f64 *bd = b.doubleData();
    const keel::f64 *ad = a.doubleData();
    const keel::f64 *xd = x.doubleData();

    if (na == 0 || ad[0] == 0.0)
        throw Error("filtfilt: a(1) must be nonzero", 0, 0, "filtfilt", "", "numkit:filtfilt:zeroLead");

    auto r = ops::createLike(x, ValueType::DOUBLE, mr);
    if (nx == 0) return r;
    const keel::Error err = stem::signal::filtfilt(
        {bd, nb}, {ad, na}, {xd, nx}, {r.doubleDataMut(), nx}, mr);
    if (err.code == keel::ErrorCode::Singular)
        throw Error("filtfilt: a(1) must be nonzero", 0, 0, "filtfilt", "", "numkit:filtfilt:zeroLead");
    return r;
}

} // namespace numkit::signal
