// dsp/include/numkit/dsp/detail/signal_detail.hpp
//
// Shared argument-validation and precision-coercion helpers for DSP & Signal.

#pragma once

#include <keel/core.h>
#include <keel/format.h>
#include <keel/memory.h>
#include <keel/ref.h>
#include <keel/string.h>
#include <numkit/ops/coercions.hpp>
#include <numkit/value/error.hpp>
#include <numkit/value/value.hpp>
#include <numkit/value/value_type.hpp>

namespace numkit::signal::detail {

inline keel::String shapeOf(const Value &v)
{
    return v.shapeString();
}

inline void throwInputType(const Value &v, keel::StringRef fn,
                           keel::StringRef argName, keel::i32 argNum,
                           keel::StringRef expectation)
{
    throw Error(keel::format("{}: input {} ({}) must be {} (got a {} {} array).",
                             fn, argNum, argName, expectation, v.shapeString(),
                             mtypeName(v.type())),
                0, 0, fn, "",
                keel::format("numkit:{}:inputType", fn));
}

inline void requireNumericOrLogicalInput(const Value &v, keel::StringRef fn,
                                         keel::StringRef argName = "x",
                                         keel::i32 argNum = 1)
{
    if (v.isNumeric() || v.isLogical())
        return;
    throwInputType(v, fn, argName, argNum, "numeric or logical");
}

inline void requireNumericSignalInput(const Value &v, keel::StringRef fn,
                                      keel::StringRef argName = "x",
                                      keel::i32 argNum = 1)
{
    requireNumericOrLogicalInput(v, fn, argName, argNum);
}

inline void requireFloatInput(const Value &v, keel::StringRef fn,
                              keel::StringRef argName = "x", keel::i32 argNum = 1)
{
    const ValueType t = v.type();
    if (t == ValueType::DOUBLE || t == ValueType::SINGLE
        || t == ValueType::COMPLEX || t == ValueType::EMPTY)
        return;
    throwInputType(v, fn, argName, argNum, "a double or single array");
}

inline Value widenSingleToDouble(const Value &v, keel::Allocator *mr)
{
    return ops::widenSingleToDouble(v, mr);
}

inline Value narrowDoubleToSingle(const Value &v, keel::Allocator *mr)
{
    return ops::narrowDoubleToSingle(v, mr);
}

inline Value narrowDoubleToSingleIf(const Value &v, bool wantSingle,
                                    keel::Allocator *mr)
{
    return ops::narrowDoubleToSingleIf(v, wantSingle, mr);
}

inline void requireRealFloatInput(const Value &v, keel::StringRef fn,
                                  keel::StringRef argName = "x",
                                  keel::i32 argNum = 1)
{
    if (v.type() == ValueType::COMPLEX)
        throw Error(keel::format("{}: input {} ({}) must be real (got a {} complex array).",
                                 fn, argNum, argName, v.shapeString()),
                    0, 0, fn, "",
                    keel::format("numkit:{}:inputReal", fn));
    requireFloatInput(v, fn, argName, argNum);
}

inline void requireDoubleNotComplexInput(const Value &v, keel::StringRef fn,
                                         keel::StringRef argName = "x",
                                         keel::i32 argNum = 1)
{
    if (v.type() == ValueType::COMPLEX)
        throw Error(keel::format("{}: input {} ({}): complex inputs are not supported yet (got a {} complex array).",
                                 fn, argNum, argName, v.shapeString()),
                    0, 0, fn, "",
                    keel::format("numkit:{}:complexUnsupported", fn));
    requireFloatInput(v, fn, argName, argNum);
}

inline void requireVectorInput(const Value &v, keel::StringRef fn,
                               keel::StringRef argName = "x", keel::i32 argNum = 1)
{
    if (!v.dims().isVector() || v.numel() == 0)
        throw Error(keel::format("{}: input {} ({}) must be a non-empty row or column vector (got a {} {} array).",
                                 fn, argNum, argName, v.shapeString(), mtypeName(v.type())),
                    0, 0, fn, "",
                    keel::format("numkit:{}:notVector", fn));
}

inline void validateShapeOption(keel::StringRef shape, keel::StringRef fn)
{
    if (shape == "full" || shape == "same" || shape == "valid")
        return;
    throw Error(keel::format("{}: shape option must be 'full', 'same', or 'valid' (got '{}')",
                             fn, shape),
                0, 0, fn, "",
                keel::format("numkit:{}:badShape", fn));
}

} // namespace numkit::signal::detail
