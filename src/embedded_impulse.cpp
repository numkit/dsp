// modules/dsp/src/embedded_impulse.cpp
//
// Embedded `.m` analog impulse(b, a, t) helper.

#include "dsp_internal.hpp"

#include <keel/ref.h>
#include <numkit/sys/plugin.hpp>

namespace numkit::dsp::detail {

namespace {

const char *kImpulseMSource = R"NKM(
function [h, tout, x] = impulse(b, a, t)
    % impulse(b, a, t): analog impulse response of b(s)/a(s) on the t
    % grid — the legacy Signals & Systems textbook form (probed vs
    % reference engine R2025b). Repeated poles supported since 2026-09-06:
    % residue returns the partial-fraction coefficients in ascending
    % power order within each repeated group, and the m-loop below
    % turns them into t^(m-1)/(m-1)! * exp(p t) terms. Direct-
    % feedthrough k terms are not representable on a grid — reference engine
    % samples the strictly-proper part only (probed: impulse([1 0],
    % [1 1]) at t=0 gives -e^0, not delta).
    [rk, pk, ~] = residue(b, a);
    n = numel(pk);
    % Reference engine R2025b shape contract (probed): h is a Nx1 COLUMN whatever
    % t's orientation, and tout is EMPTY for the (b,a,t) form.
    tc = t(:);
    h = zeros(numel(t), 1);
    tol = 1e-8;
    for k = 1:n
        m = 1;
        for j = k:-1:1
            if abs(pk(j) - pk(k)) <= tol * (1 + abs(pk(k)))
                m = k - j + 1;
            end
        end
        h = h + rk(k) .* tc.^(m-1) ./ factorial(m-1) .* exp(pk(k) .* tc);
    end
    if isreal(b) && isreal(a)
        h = real(h);
    end
    tout = [];
    x = [];
end
)NKM";

} // namespace

void registerEmbeddedImpulse(PluginContext &ctx)
{
    ctx.registerBuiltinMSource(keel::StringRef(kImpulseMSource));
}

} // namespace numkit::dsp::detail
