// toolboxes/signal/src/digital_filtering/filter.cpp

#include <keel/core.h>
#include <keel/algo.h>
#include <keel/format.h>
#include <keel/memory.h>
#include <keel/arena.h>
#include <keel/array.h>
#include <keel/complex.h>
#include <keel/linalg.h>
#include <keel/math.h>
#include <keel/vmath.h>
#include <stem/signal.h>
#include <numkit/dsp/filter.hpp>

#include <numkit/value/value.hpp>
#include <numkit/value/value_type.hpp>
#include <numkit/value/error.hpp>

#include <numkit/ops/helpers.hpp>
#include "filter_detail.hpp"


namespace numkit::signal {

// Gather a Value into a Complex buffer (real element -> Complex(v, 0)).
keel::Array<keel::c64> toComplexBuf(const Value &v, keel::usize n, keel::Allocator *mr)
{
    keel::Array<keel::c64> out(n, mr);
    v.copyAsComplex(out.data());
    return out;
}

// MATLAB filter() operates along the first array dimension of x whose size
// is not 1. Because the data is stored column-major, every "signal" along
// that dimension is a contiguous run of `L` samples (all lower dimensions
// have size 1, so their combined stride is 1) and the whole buffer splits
// cleanly into numel/L such runs. Returns L; for a scalar/empty input it
// returns numel (a single — possibly empty — run).
keel::usize firstNonSingletonExtent(const Value &x)
{
    const Dims &d = x.dims();
    const keel::i32 nd = d.ndim();
    for (keel::i32 k = 0; k < nd; ++k)
        if (d.dim(k) != 1) return d.dim(k);
    return x.numel();
}

// [Phase 2b] end promoted filter kernels

// ── filter ────────────────────────────────────────────────────────────
// filter_argcheck: the checker + dispatch-plan resolver. The rejection
// behavior (which inputs fail, which argument is blamed) is validated
// against the reference engine; the strings are numkit-voiced and carry the
// received value/shape (user rule 2026-09-17).

namespace {

// A "vector": at most 2D with one singleton extent — and non-empty
// (empty b or a is rejected as not-a-vector, like the reference).
bool isVectorValue(const Value &v)
{
    if (v.numel() == 0)
        return false;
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

FilterPlan filter_argcheck(const Value &b, const Value &a, const Value &x,
                           const Value &zi)
{
    requireNumericOrLogical(b, "b");
    requireNumericOrLogical(a, "a");
    requireNumericOrLogical(x, "x");
    const bool hasZi = zi.numel() > 0;
    if (hasZi)
        requireNumericOrLogical(zi, "zi");

    if (!isVectorValue(b) || !isVectorValue(a)) {
        const Value &bad = isVectorValue(b) ? a : b;
        const char *name = isVectorValue(b) ? "a" : "b";
        const Dims &d = bad.dims();
        throw Error(keel::format("filter: b and a must be non-empty vectors ({} is {}x{}).",
                                 name, d.dim(0), d.dim(1)),
                    0, 0, "filter", "", "numkit:filter:notVector");
    }

    // a(1) != 0 — complex inputs report through the complex view.
    if (a.isComplex()) {
        if (a.complexData()[0] == keel::c64(0.0, 0.0))
            throw Error("filter: first denominator coefficient a(1) must "
                        "be non-zero (got 0).",
                        0, 0, "filter", "", "numkit:filter:zeroLead");
    } else if (a.elemAsDouble(0) == 0.0) {
        throw Error("filter: first denominator coefficient a(1) must be "
                    "non-zero (got 0).",
                    0, 0, "filter", "", "numkit:filter:zeroLead");
    }

    FilterPlan p;
    p.nb = b.numel();
    p.na = a.numel();
    p.nx = x.numel();
    p.complex = b.isComplex() || a.isComplex() || x.isComplex()
                || (hasZi && zi.isComplex());
    p.sigLen = (p.nx == 0) ? 0 : firstNonSingletonExtent(x);
    p.nSig = (p.sigLen > 0) ? p.nx / p.sigLen : 0;
    p.stateLen = keel::max(p.nb, p.na) - 1;

    if (hasZi) {
        const keel::usize ziLen = zi.numel();
        const bool perSignal = p.nSig > 1 && ziLen == p.stateLen * p.nSig;
        if (!(ziLen == p.stateLen || perSignal))
            throw Error(
                keel::format("filter: zi must have max(length(a),length(b))-1 = {} elements per signal (got {}).",
                             p.stateLen, ziLen),
                0, 0, "filter", "", "numkit:filter:invalidInitialConditions");
    }
    return p;
}

// Shared DF2T driver for both public forms. All dispatch decisions come
// from the plan — nothing is re-derived here (this is the code the
// [y,zf] tail in filter_reg used to duplicate). zi == empty Value means
// zero initial state; zf is always produced (the plain form just drops
// it — its cost is one write per state element).
static FilterState runFilter(const FilterPlan &p, const Value &b,
                             const Value &a, const Value &x, const Value &zi,
                             keel::Allocator *mr)
{
    const bool hasZi = zi.numel() > 0;
    const keel::usize zfCols = (p.nSig > 0) ? p.nSig : 1;

    if (p.complex) {
        keel::ArenaTemp cs = keel::get_scratch(mr);
        auto bc = toComplexBuf(b, p.nb, cs.allocator());
        auto ac = toComplexBuf(a, p.na, cs.allocator());
        auto xc = toComplexBuf(x, p.nx, cs.allocator());
        const keel::c64 a0 = ac[0];
        for (keel::usize i = 0; i < p.nb; ++i) bc[i] /= a0;
        for (keel::usize i = 0; i < p.na; ++i) ac[i] /= a0;
        keel::Array<keel::c64> zic = hasZi ? toComplexBuf(zi, zi.numel(), cs.allocator())
                                        : keel::Array<keel::c64>(0, cs.allocator());
        const keel::c64 *ziPtr = hasZi ? zic.data() : nullptr;
        const keel::usize ziLen = hasZi ? zi.numel() : 0;
        const bool ziPerSig = hasZi && p.stateLen > 0 && p.nSig > 1
                              && ziLen == p.stateLen * p.nSig;

        Value rc = createLike(x, ValueType::COMPLEX, mr);
        keel::c64 *yc = rc.complexDataMut();
        Value zfv = Value::matrix(p.stateLen, zfCols, ValueType::COMPLEX, mr);
        keel::c64 *zfData = zfv.complexDataMut();
        for (keel::usize i = 0; i < p.stateLen * zfCols; ++i)
            zfData[i] = keel::c64(0.0, 0.0);
        // Empty input: the "final state" is just the seed zi (or zeros).
        if (p.nSig == 0 && hasZi && p.stateLen)
            for (keel::usize i = 0; i < p.stateLen && i < ziLen; ++i)
                zfData[i] = ziPtr[i];
        for (keel::usize s = 0; s < p.nSig; ++s) {
            const keel::c64 *ziRun = nullptr;
            keel::usize ziRunLen = 0;
            if (hasZi) {
                ziRun    = ziPerSig ? ziPtr + s * p.stateLen : ziPtr;
                ziRunLen = ziPerSig ? p.stateLen : ziLen;
            }
            keel::Array<keel::c64> zf(p.stateLen, cs.allocator());
            auto out = applyFilterDf2tComplex(bc.data(), p.nb, ac.data(),
                                              p.na, xc.data() + s * p.sigLen,
                                              p.sigLen, ziRun, ziRunLen,
                                              p.stateLen ? zf.data() : nullptr, cs.allocator());
            for (keel::usize i = 0; i < p.sigLen; ++i)
                yc[s * p.sigLen + i] = out[i];
            if (p.stateLen)
                for (keel::usize i = 0; i < p.stateLen; ++i)
                    zfData[s * p.stateLen + i] = zf[i];
        }
        return {keel::move(rc), keel::move(zfv)};
    }

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    auto bn = keel::Array<keel::f64>(p.nb, scratch.allocator());
    auto an = keel::Array<keel::f64>(p.na, scratch.allocator());
    b.copyAsDouble(bn.data());
    a.copyAsDouble(an.data());
    const keel::f64 invA0 = 1.0 / an[0];
    keel::linalg::blas::scal(p.nb, invA0, bn.data());
    keel::linalg::blas::scal(p.na, invA0, an.data());

    const keel::ArrayRef<keel::f64> xView = x.viewDouble(scratch);
    const keel::f64 *xd = xView.data();
    keel::ArrayRef<keel::f64> ziView;
    const keel::f64 *ziPtr = nullptr;
    keel::usize ziLen = 0;
    if (hasZi) {
        ziView = zi.viewDouble(scratch);
        ziLen = ziView.size();
        ziPtr = ziView.data();
    }
    const bool ziPerSig = hasZi && p.stateLen > 0 && p.nSig > 1
                          && ziLen == p.stateLen * p.nSig;

    Value r = createLike(x, ValueType::DOUBLE, mr);
    keel::f64 *y = r.doubleDataMut();
    Value zfv = Value::matrix(p.stateLen, zfCols, ValueType::DOUBLE, mr);
    keel::f64 *zfData = zfv.doubleDataMut();
    keel::fill_n(zfData, p.stateLen * zfCols, 0.0);
    if (p.nSig == 0 && hasZi && p.stateLen)
        keel::copy_n(ziPtr, keel::min(p.stateLen, ziLen), zfData);
    for (keel::usize s = 0; s < p.nSig; ++s) {
        const keel::f64 *ziRun = nullptr;
        keel::usize ziRunLen = 0;
        if (hasZi) {
            ziRun    = ziPerSig ? ziPtr + s * p.stateLen : ziPtr;
            ziRunLen = ziPerSig ? p.stateLen : ziLen;
        }
        keel::Array<keel::f64> zf(p.stateLen, scratch.allocator());
        auto out = applyFilterDf2t(bn.data(), p.nb, an.data(), p.na,
                                   xd + s * p.sigLen, p.sigLen,
                                   ziRun, ziRunLen,
                                   p.stateLen ? zf.data() : nullptr, scratch.allocator());
        keel::copy_n(out.data(), p.sigLen, y + s * p.sigLen);
        if (p.stateLen)
            keel::copy_n(zf.data(), p.stateLen, zfData + s * p.stateLen);
    }
    return {keel::move(r), keel::move(zfv)};
}

Value filter(const Value &b, const Value &a, const Value &x,
             keel::Allocator *mr)
{
    const FilterPlan p = filter_argcheck(b, a, x, Value());
    return runFilter(p, b, a, x, Value(), mr).y;
}

FilterState filter(const Value &b, const Value &a, const Value &x,
                   const Value &zi, keel::Allocator *mr)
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
        throw Error("filtfilt: a(1) must be nonzero",
                     0, 0, "filtfilt", "", "numkit:filtfilt:zeroLead");

    auto r = createLike(x, ValueType::DOUBLE, mr);
    if (nx == 0) return r;
    const keel::Error err = stem::signal::filtfilt(
        keel::ArrayRef<keel::f64>(bd, nb), keel::ArrayRef<keel::f64>(ad, na),
        keel::ArrayRef<keel::f64>(xd, nx), keel::MutArrayRef<keel::f64>(r.doubleDataMut(), nx), mr);
    if (err.code == keel::ErrorCode::Singular)
        throw Error("filtfilt: a(1) must be nonzero",
                     0, 0, "filtfilt", "", "numkit:filtfilt:zeroLead");
    return r;
}

} // namespace numkit::signal
