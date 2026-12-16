// modules/dsp/src/filter.cpp
//
// DF2T rational IIR/FIR filter and zero-phase forward-backward filtfilt.

#include "dsp_internal.hpp"

#include <keel/algo.h>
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
#include <numkit/value/coercions.hpp>
#include <numkit/value/error.hpp>
#include <numkit/value/reductions.hpp>
#include <numkit/value/value.hpp>
#include <numkit/value/value_factory.hpp>
#include <numkit/value/value_type.hpp>

namespace numkit::dsp {

void filter(const Value &b, const Value &a, const Value &x, const Value &zi,
            const Value &dim, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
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

    keel::i32 dimVal = 0;
    if (!dim.isUnset() && !dim.isEmpty()) {
        dimVal = argcheck::dimArg(dim, "filter");
    }

    if (!b.isNonEmptyVector() || !a.isNonEmptyVector()) {
        const Value &bad = b.isNonEmptyVector() ? a : b;
        const keel::StringRef name = b.isNonEmptyVector() ? "a" : "b";
        const Dims &d = bad.dims();
        throw Error(keel::format("filter: b and a must be non-empty vectors ({} is {}x{}).",
                                 name, d.dim(0), d.dim(1)),
                    0, 0, "filter", "", "numkit:filter:notVector");
    }

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    if (coerce::viewComplex(a, scratch)[0] == keel::c64(0.0, 0.0)) {
        throw Error("filter: first denominator coefficient a(1) must be non-zero (got 0).",
                    0, 0, "filter", "", "numkit:filter:zeroLead");
    }

    const keel::usize nb = b.numel(), na = a.numel(), nx = x.numel();
    const bool isCplx = b.isComplex() || a.isComplex() || x.isComplex() || (hasZi && zi.isComplex());
    const bool wantSingle = (b.type() == ValueType::SINGLE || b.type() == ValueType::COMPLEX_SINGLE
                             || a.type() == ValueType::SINGLE || a.type() == ValueType::COMPLEX_SINGLE
                             || x.type() == ValueType::SINGLE || x.type() == ValueType::COMPLEX_SINGLE
                             || (hasZi && (zi.type() == ValueType::SINGLE || zi.type() == ValueType::COMPLEX_SINGLE)));
    const keel::i32 opDim = (dimVal > 0) ? dimVal : x.dims().firstNonSingletonDim();
    const numkit::BnoExtent bno = numkit::bnoExtentForDim(x.dims(), opDim);
    const keel::usize B = bno.B, sigLen = bno.N, O = bno.O;
    const keel::usize nSig = B * O;
    const keel::usize stateLen = keel::max(nb, na) - 1u;

    if (hasZi) {
        const keel::usize ziLen = zi.numel();
        const bool perSignal = nSig > 1u && ziLen == stateLen * nSig;
        if (!(ziLen == stateLen || perSignal)) {
            throw Error(keel::format("filter: zi must have max(length(a),length(b))-1 = {} elements per signal (got {}).",
                                     stateLen, ziLen),
                        0, 0, "filter", "", "numkit:filter:invalidInitialConditions");
        }
    }

    const keel::usize zfCols = (nSig > 0u) ? nSig : 1u;
    const bool wantZf = (outs.size() > 1u);
    auto makeZf = [&](ValueType vt) -> Value {
        if (!wantZf) return Value();
        if (x.dims().ndim() >= 3 && stateLen > 0u && nSig > 0u) {
            keel::usize zDims[Dims::kMaxRank];
            zDims[0] = stateLen;
            keel::i32 ziIdx = 1;
            const keel::i32 nd = x.dims().ndim();
            keel::Array<keel::i32> axIdx(keel::as<keel::usize>(nd), scratch.allocator());
            keel::iota(axIdx.begin(), axIdx.end(), keel::i32{0});
            keel::for_each(axIdx.as_ref(), [&](keel::i32 k) {
                if (k + 1 != opDim) zDims[ziIdx++] = x.dims().dim(k);
            });
            return Value::matrixNDUninit(zDims, keel::max<keel::i32>(2, ziIdx), vt, mr);
        }
        return (stateLen > 0u && zfCols > 0u) ? Value::matrixUninit(stateLen, zfCols, vt, mr)
                                             : Value::matrix(stateLen, zfCols, vt, mr);
    };

    auto runScalarType = [&](auto tag, ValueType outVt,
                             auto bv, auto av, auto xv, auto ziRef) {
        using T = decltype(tag);
        Value r = (nx > 0u) ? numkit::createLikeUninit(x, outVt, mr)
                            : numkit::createLike(x, outVt, mr);
        Value zfv = makeZf(outVt);
        T *dst = r.dataMut<T>();
        keel::MutArrayRef<T> zfRef = wantZf
            ? keel::MutArrayRef<T>(zfv.dataMut<T>(), stateLen * zfCols)
            : keel::MutArrayRef<T>{};

        keel::discard(stem::signal::filter_df2t_bno(
            bv, av, xv, B, sigLen, O, ziRef,
            keel::MutArrayRef<T>(dst, nx), zfRef, scratch.allocator()));
        outs[0] = numkit::coerce::narrowDoubleToSingleIf(keel::move(r), wantSingle, mr);
        if (wantZf) outs[1] = numkit::coerce::narrowDoubleToSingleIf(keel::move(zfv), wantSingle, mr);
    };

    if (isCplx) {
        const keel::ArrayRef<keel::c64> ziRef = hasZi ? coerce::viewComplex(zi, scratch)
                                                      : keel::ArrayRef<keel::c64>{};
        runScalarType(keel::c64{}, ValueType::COMPLEX, coerce::viewComplex(b, scratch),
                      coerce::viewComplex(a, scratch), coerce::viewComplex(x, scratch), ziRef);
        return;
    }

    const keel::ArrayRef<keel::f64> ziRef = hasZi ? coerce::viewDouble(zi, scratch)
                                                  : keel::ArrayRef<keel::f64>{};
    runScalarType(keel::f64{}, ValueType::DOUBLE, coerce::viewDouble(b, scratch),
                  coerce::viewDouble(a, scratch), coerce::viewDouble(x, scratch), ziRef);
}

Value filter(const Value &b, const Value &a, const Value &x, const Value &zi, const Value &dim,
             keel::Allocator *mr)
{
    Value y;
    filter(b, a, x, zi, dim, keel::MutArrayRef<Value>(&y, 1u), mr);
    return y;
}

namespace {

Value filtfiltRealDouble(const Value &b, const Value &a, const Value &x, keel::Allocator *mr)
{
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto xv = coerce::viewDouble(x, scratch);
    Value r = numkit::createLikeUninit(x, ValueType::DOUBLE, mr);
    if (xv.empty()) return r;

    const bool isVec = x.dims().isVector();
    const keel::usize sigLen = isVec ? x.numel() : x.dims().rows();
    const keel::usize nSig = (sigLen > 0u) ? (x.numel() / sigLen) : 0u;
    keel::MatRef<keel::f64> xMat(xv, sigLen, nSig);
    keel::MutMatRef<keel::f64> yMat({r.dataMut<keel::f64>(), x.numel()}, sigLen, nSig);

    const bool isSos = (b.dims().ndim() == 2u && b.dims().cols() == 6u && b.dims().rows() > 1u);
    if (isSos) {
        const keel::usize lSec = b.dims().rows();
        const auto sosView = coerce::viewDouble(b, scratch);
        keel::Array<keel::f64> gVec(scratch.allocator());
        if (a.isScalar()) {
            gVec.push_back(a.toScalar());
        } else if (!a.isEmpty()) {
            const auto gv = coerce::viewDouble(a, scratch);
            gVec = keel::Array<keel::f64>::from(gv, scratch.allocator());
        }
        const keel::Error err = stem::signal::filtfilt_sos_cols(
            keel::MatRef<keel::f64>(sosView, lSec, 6u), gVec.as_ref(), xMat, yMat,
            scratch.allocator());
        if (!err.is_ok()) {
            throw Error("filtfilt: input signal too short or invalid SOS filter",
                        0, 0, "filtfilt", "", "numkit:filtfilt:tooShort");
        }
        return r;
    }

    const auto bv = coerce::viewDouble(b, scratch);
    const auto av = coerce::viewDouble(a, scratch);
    if (av.empty() || av[0] == 0.0)
        throw Error("filtfilt: a(1) must be nonzero", 0, 0, "filtfilt", "", "numkit:filtfilt:zeroLead");

    const keel::Error err = stem::signal::filtfilt_cols(
        bv, av, xMat, yMat, /*strict_len=*/true, scratch.allocator());
    if (err.code == keel::ErrorCode::Singular)
        throw Error("filtfilt: a(1) must be nonzero", 0, 0, "filtfilt", "", "numkit:filtfilt:zeroLead");
    if (!err.is_ok())
        throw Error("filtfilt: input signal too short for filter order",
                    0, 0, "filtfilt", "", "numkit:filtfilt:tooShort");
    return r;
}

} // namespace

Value filtfilt(const Value &b, const Value &a, const Value &x, keel::Allocator *mr)
{
    argcheck::requireNumericOrLogical(b, "filtfilt", "b", 1);
    argcheck::requireNumericOrLogical(a, "filtfilt", "a", 2);
    argcheck::requireNumericOrLogical(x, "filtfilt", "x", 3);

    const bool wantSingle = (b.type() == ValueType::SINGLE || a.type() == ValueType::SINGLE
                             || x.type() == ValueType::SINGLE || x.type() == ValueType::COMPLEX_SINGLE);

    if (x.isComplex()) {
        const keel::usize nx = x.numel();
        Value xRe = Value::matrixUninit(x.dims().rows(), x.dims().cols(), ValueType::DOUBLE, mr);
        Value xIm = Value::matrixUninit(x.dims().rows(), x.dims().cols(), ValueType::DOUBLE, mr);
        keel::ArenaTemp scratch = keel::get_scratch(mr);
        const auto xv = coerce::viewComplex(x, scratch);
        keel::vmath::unpack_complex(xv.data(), xRe.dataMut<keel::f64>(), xIm.dataMut<keel::f64>(), nx);
        Value yRe = filtfiltRealDouble(b, a, xRe, scratch.allocator());
        Value yIm = filtfiltRealDouble(b, a, xIm, scratch.allocator());
        Value out = numkit::createLikeUninit(x, ValueType::COMPLEX, mr);
        keel::vmath::pack_complex(yRe.data<keel::f64>(), yIm.data<keel::f64>(), out.dataMut<keel::c64>(), nx);
        return numkit::coerce::narrowDoubleToSingleIf(keel::move(out), wantSingle, mr);
    }

    Value r = filtfiltRealDouble(b, a, x, mr);
    return numkit::coerce::narrowDoubleToSingleIf(keel::move(r), wantSingle, mr);
}

} // namespace numkit::dsp
