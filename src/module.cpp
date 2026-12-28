// modules/dsp/src/module.cpp
//
// Global registration of the 15 base-language DSP builtins via compile-time sys::entry.

#include "dsp_aot_paths.hpp"
#include "dsp_internal.hpp"

#include <keel/ref.h>

#include <numkit/dsp.hpp>
#include <numkit/sys/aot_module.hpp>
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
    entryMulti<"impulse", 2u, 3u, 3u, &impulse>(),
};

constexpr BuiltinEntry kDspNsExtras[] = {
    entry<"hann",     &hann,     1u>(),
    entry<"hamming",  &hamming,  1u>(),
    entry<"blackman", &blackman, 1u>(),
    entry<"window",   &window,   2u>(),
    entry<"rms",      &rms,      1u>(),
    entry<"db2mag",   &db2mag,   1u>(),
    entry<"mag2db",   &mag2db,   1u>(),
};

constexpr HelpItem kDspHelp[] = {
    {"fft", "fft(X, [N, DIM])", "1-D Fast Fourier Transform"},
    {"ifft", "ifft(X, [N, DIM])", "1-D Inverse Fast Fourier Transform"},
    {"fft2", "fft2(X, [M, N])", "2-D Fast Fourier Transform"},
    {"ifft2", "ifft2(X, [M, N])", "2-D Inverse Fast Fourier Transform"},
    {"fftn", "fftn(X, [SZ])", "N-D Fast Fourier Transform"},
    {"ifftn", "ifftn(X, [SZ])", "N-D Inverse Fast Fourier Transform"},
    {"fftshift", "fftshift(X, [DIM])", "Shift zero-frequency component to center"},
    {"ifftshift", "ifftshift(X, [DIM])", "Inverse zero-frequency shift"},
    {"conv", "conv(A, B, [SHAPE])", "Convolution and polynomial multiplication"},
    {"conv2", "conv2(A, B, [SHAPE])", "2-D convolution"},
    {"deconv", "[Q, R] = deconv(B, A)", "Deconvolution and polynomial division"},
    {"filter", "filter(B, A, X)", "1-D digital filter"},
    {"filter2", "filter2(B, X, [SHAPE])", "2-D digital filter"},
};

constexpr sys::AotTypeTag kMatRealOrCplxParam[] = {sys::AotTypeTag::MatRealOrComplexF64};
constexpr sys::AotTypeTag kScalarNumParam[] = {sys::AotTypeTag::ScalarNumeric};
constexpr keel::StringRef kDspAotIncludes[] = {"<numkit/dsp/aot.hpp>"};
constexpr keel::StringRef kDspAotIncDirs[] = {
    NUMKIT_DSP_AOT_INCLUDE_DIR,
    NUMKIT_DSP_KEEL_FFT_INCLUDE_DIR,
    NUMKIT_DSP_STEM_SIGNAL_INCLUDE_DIR,
};
constexpr keel::StringRef kDspAotLinkLibs[] = {"stem_signal", "keel_fft"};
constexpr keel::StringRef kDspAotWasiDirs[] = {
    NUMKIT_DSP_KEEL_FFT_INCLUDE_DIR,
    NUMKIT_DSP_STEM_SIGNAL_INCLUDE_DIR,
};
constexpr sys::AotFnView kDspAotFns[] = {
    {"fft",      1, 1, sys::AotTypeTag::MatC64, "numkit::dsp::aot::fft",      0u,   ExportScope::CoreBuiltin,   {}, keel::ArrayRef<sys::AotTypeTag>(kMatRealOrCplxParam)},
    {"ifft",     1, 1, sys::AotTypeTag::MatC64, "numkit::dsp::aot::ifft",     0u,   ExportScope::CoreBuiltin,   {}, keel::ArrayRef<sys::AotTypeTag>(kMatRealOrCplxParam)},
    {"hann",     1, 1, sys::AotTypeTag::MatF64, "numkit::dsp::aot::hann",     0x1u, ExportScope::NamespaceOnly, {}, keel::ArrayRef<sys::AotTypeTag>(kScalarNumParam)},
    {"hamming",  1, 1, sys::AotTypeTag::MatF64, "numkit::dsp::aot::hamming",  0x1u, ExportScope::NamespaceOnly, {}, keel::ArrayRef<sys::AotTypeTag>(kScalarNumParam)},
    {"blackman", 1, 1, sys::AotTypeTag::MatF64, "numkit::dsp::aot::blackman", 0x1u, ExportScope::NamespaceOnly, {}, keel::ArrayRef<sys::AotTypeTag>(kScalarNumParam)},
};
constexpr sys::AotModuleView kDspAotModule{
    "dsp",
    keel::ArrayRef<keel::StringRef>(kDspAotIncludes),
    keel::ArrayRef<keel::StringRef>(kDspAotIncDirs),
    keel::ArrayRef<keel::StringRef>(kDspAotLinkLibs),
    keel::ArrayRef<keel::StringRef>(kDspAotWasiDirs),
    keel::ArrayRef<sys::AotFnView>(kDspAotFns),
};

} // namespace

void install(PluginContext &ctx)
{
    ctx.registerFunctions("dsp", keel::ArrayRef<BuiltinEntry>(kDspBuiltins), ExportScope::CoreBuiltin);
    ctx.registerFunctions("dsp", keel::ArrayRef<BuiltinEntry>(kDspNsExtras));
    ctx.registerHelpTopic("dsp", "Fourier transforms, convolution, and digital filtering.",
                          false, keel::ArrayRef<HelpItem>(kDspHelp));
    ctx.registerAotModule(kDspAotModule);
}

} // namespace numkit::dsp
