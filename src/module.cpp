// modules/dsp/src/module.cpp
//
// Global registration of the 15 base-language DSP builtins via compile-time sys::entry.

#include "dsp_internal.hpp"

#include <keel/ref.h>

#include <numkit/dsp.hpp>
#include <numkit/sys/bind.hpp>
#include <numkit/sys/plugin.hpp>

namespace numkit::dsp {

namespace {

using sys::entry;
using sys::entryMulti;

constexpr BuiltinEntry kDspBuiltins[] = {
    entry<"fft",       &fft,       1u>(),
    entry<"ifft",      &ifft,      1u>(),
    entry<"fft2",      &fft2,      1u>(),
    entry<"ifft2",     &ifft2,     1u>(),
    entry<"fftn",      &fftn,      1u>(),
    entry<"ifftn",     &ifftn,     1u>(),
    entry<"nextpow2",  &nextpow2>(),
    entry<"fftshift",  &fftshift,  1u>(),
    entry<"ifftshift", &ifftshift, 1u>(),
    entry<"conv",      &conv,      2u>(),
    entry<"conv2",     &conv2,     2u>(),
    entry<"convn",     &convn,     2u>(),
    entryMulti<"deconv", 2u, 3u, 2u, &deconv>(),
    entryMulti<"filter", 3u, 5u, 2u, &filter>(),
    entry<"filter2",   &filter2,   2u>(),
};

} // namespace

void install(PluginContext &ctx)
{
    ctx.registerFunctions("", keel::ArrayRef<BuiltinEntry>(kDspBuiltins));
    detail::registerEmbeddedImpulse(ctx);
}

} // namespace numkit::dsp
