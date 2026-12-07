// modules/dsp/src/dsp_internal.hpp
//
// Private helpers shared across the flat modules/dsp translation units.

#pragma once

#include <keel/arena.h>
#include <keel/complex.h>
#include <keel/core.h>
#include <keel/format.h>
#include <keel/math.h>
#include <keel/memory.h>
#include <keel/ref.h>
#include <keel/string.h>
#include <stem/signal.h>

#include <numkit/value/error.hpp>
#include <numkit/value/value.hpp>
#include <numkit/value/value_type.hpp>

namespace numkit::dsp::detail {

[[noreturn]] inline void throwInputType(const Value &v, keel::StringRef fn,
                           keel::StringRef argName, keel::i32 argNum,
                           keel::StringRef expectation)
{
    throw Error(keel::format("{}: input {} ({}) must be {} (got a {} {} array).",
                             fn, argNum, argName, expectation, v.shapeString(),
                             mtypeName(v.type())),
                0, 0, fn, "",
                keel::format("numkit:{}:inputType", fn));
}

inline void requireNumericOrLogical(const Value &v, keel::StringRef fn,
                                    keel::StringRef argName = "x",
                                    keel::i32 argNum = 1)
{
    if (v.isNumeric() || v.isLogical())
        return;
    throwInputType(v, fn, argName, argNum, "numeric or logical");
}

inline void requireFloatInput(const Value &v, keel::StringRef fn,
                              keel::StringRef argName = "x",
                              keel::i32 argNum = 1)
{
    const ValueType t = v.type();
    if (t == ValueType::DOUBLE || t == ValueType::SINGLE ||
        t == ValueType::COMPLEX || t == ValueType::EMPTY)
        return;
    throwInputType(v, fn, argName, argNum, "a double or single array");
}

inline void requireVectorInput(const Value &v, keel::StringRef fn,
                               keel::StringRef argName = "x",
                               keel::i32 argNum = 1)
{
    if (!v.dims().isVector() || v.numel() == 0)
        throw Error(keel::format("{}: input {} ({}) must be a non-empty row or column vector (got a {} {} array).",
                                 fn, argNum, argName, v.shapeString(), mtypeName(v.type())),
                    0, 0, fn, "",
                    keel::format("numkit:{}:notVector", fn));
}

inline stem::signal::ConvShape parseConvShape(const Value &v,
                                              keel::StringRef defaultShape,
                                              const char *fn)
{
    keel::String shape = keel::String::from(defaultShape);
    if (!v.isUnset() && !v.isEmpty()) {
        if (!v.isChar() && !v.isString()) {
            throw Error(keel::format("{}: shape option must be 'full', 'same', or 'valid' (got a non-string argument)",
                                     fn),
                        0, 0, fn, "", keel::format("numkit:{}:badShape", fn));
        }
        shape = v.toString();
    }
    if (shape == "full") return stem::signal::ConvShape::Full;
    if (shape == "same") return stem::signal::ConvShape::Same;
    if (shape == "valid") return stem::signal::ConvShape::Valid;
    throw Error(keel::format("{}: shape option must be 'full', 'same', or 'valid' (got '{}')",
                             fn, shape),
                0, 0, fn, "", keel::format("numkit:{}:badShape", fn));
}

inline keel::i32 resolveDefaultDim(const Value &x) noexcept
{
    const auto &d = x.dims();
    for (keel::i32 k = 0; k < d.ndim(); ++k) {
        if (d.dim(k) > 1u) return k + 1;
    }
    return 1;
}

inline keel::c64 scalarToComplex(const Value &v)
{
    if (v.isComplex())
        return v.complexData()[0];
    return keel::c64(v.toScalar(), 0.0);
}

inline keel::c64 parseScalarComplexArg(const Value &v, keel::i32 argNum,
                                       keel::StringRef argName, keel::StringRef fn,
                                       keel::StringRef errId)
{
    if (v.numel() != 1u) {
        throw Error(keel::format("{}: input {} ({}) must be a scalar", fn, argNum, argName),
                    0, 0, fn, "", errId);
    }
    return scalarToComplex(v);
}

inline bool parseSymmetricOption(const Value &v, const char *fn)
{
    keel::String raw = v.toString();
    keel::String flag = raw.clone();
    flag.to_ascii_lower_in_place();
    if (flag == "symmetric") return true;
    if (flag == "nonsymmetric") return false;
    throw Error(keel::format("{}: unknown option '{}' (expected 'symmetric' or 'nonsymmetric')",
                             fn, raw),
                0, 0, fn, "", keel::format("numkit:{}:badOption", fn));
}

Value downgradeComplexIfAllReal(Value &&result, keel::Allocator *mr);
void fftAlongDimInPlaceComplex(Value &y, keel::i32 dim, keel::i32 dir, keel::Allocator *mr);
Value fftAlongDim(const Value &x_in, keel::usize N_req, keel::i32 dim, keel::i32 dir,
                  keel::Allocator *mr, bool downgradeReal = true);
Value ifftSymmetricImpl(const Value &X, keel::i32 n, keel::i32 dim, keel::Allocator *mr);

} // namespace numkit::dsp::detail
