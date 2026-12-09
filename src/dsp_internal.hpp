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

#include <numkit/value/argcheck.hpp>
#include <numkit/value/error.hpp>
#include <numkit/value/value.hpp>
#include <numkit/value/value_type.hpp>

namespace numkit {
class PluginContext;
} // namespace numkit

namespace numkit::dsp::detail {

inline constexpr argcheck::EnumChoice<stem::signal::ConvShape> kConvShapeChoices[] = {
    {"full", stem::signal::ConvShape::Full},
    {"same", stem::signal::ConvShape::Same},
    {"valid", stem::signal::ConvShape::Valid},
};

inline stem::signal::ConvShape parseConvShape(const Value &v,
                                              keel::StringRef defaultShape,
                                              const char *fn)
{
    stem::signal::ConvShape sh = (defaultShape == "same")
        ? stem::signal::ConvShape::Same
        : ((defaultShape == "valid") ? stem::signal::ConvShape::Valid
                                     : stem::signal::ConvShape::Full);
    if (v.isUnset() || v.isEmpty()) return sh;
    argcheck::SlotParser slots(fn, 3u, v);
    slots.consumeTrailingEnum(sh, kConvShapeChoices, "shape", "badShape", false);
    slots.expectEnd("badShape");
    return sh;
}

inline constexpr argcheck::EnumChoice<bool> kSymmetricChoices[] = {
    {"symmetric", true},
    {"nonsymmetric", false},
};

Value downgradeComplexIfAllReal(Value &&result, keel::Allocator *mr);
void fftAlongDimInPlaceComplex(Value &y, keel::i32 dim, keel::i32 dir, keel::Allocator *mr);
Value fftAlongDim(const Value &x_in, keel::usize N_req, keel::i32 dim, keel::i32 dir,
                  keel::Allocator *mr, bool downgradeReal = true, bool preserveSingle = true);
Value ifftSymmetricImpl(const Value &X, keel::i32 n, keel::i32 dim, keel::Allocator *mr);

void registerEmbeddedImpulse(PluginContext &ctx);

} // namespace numkit::dsp::detail
