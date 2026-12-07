// toolboxes/signal/src/transforms/transform_helpers.cpp
//
// Thin Value wrappers for nextpow2 / fftshift / ifftshift delegating to keel::fft.

#include <keel/arena.h>
#include <keel/complex.h>
#include <keel/core.h>
#include <keel/fft.h>
#include <keel/math.h>
#include <keel/memory.h>
#include <keel/ref.h>

#include <numkit/dsp/transform_helpers.hpp>
#include <numkit/ops/helpers.hpp>
#include <numkit/value/error.hpp>
#include <numkit/value/value.hpp>

namespace numkit::signal {

namespace {

Value cyclicShiftAll(const Value &x, bool inverse, keel::Allocator *mr)
{
    const keel::usize R = x.dims().rows();
    const keel::usize C = x.dims().cols();
    const keel::usize P = x.dims().is3D() ? x.dims().pages() : 1u;
    const bool cplx = x.isComplex();
    auto r = ops::createLike(x, cplx ? ValueType::COMPLEX : ValueType::DOUBLE, mr);
    const keel::usize total = x.numel();
    if (total == 0u) return r;
    if (cplx) {
        (void)keel::fft::fftshift_3d_col_major<keel::c64>(
            {x.complexData(), total}, R, C, P, inverse, {r.complexDataMut(), total}, mr);
    } else {
        (void)keel::fft::fftshift_3d_col_major<keel::f64>(
            {x.doubleData(), total}, R, C, P, inverse, {r.doubleDataMut(), total}, mr);
    }
    return r;
}

Value cyclicShiftOneDim(const Value &x, keel::i32 dim, bool inverse, keel::Allocator *mr)
{
    const keel::usize R = x.dims().rows();
    const keel::usize C = x.dims().cols();
    const keel::usize P = x.dims().is3D() ? x.dims().pages() : 1u;
    const bool cplx = x.isComplex();
    auto r = ops::createLike(x, cplx ? ValueType::COMPLEX : ValueType::DOUBLE, mr);
    const keel::usize total = x.numel();
    if (total == 0u) return r;
    if (dim < 1 || dim > 3) {
        if (cplx) keel::copy_n(x.complexData(), total, r.complexDataMut());
        else keel::copy_n(x.doubleData(), total, r.doubleDataMut());
        return r;
    }
    const keel::u8 axis = keel::as<keel::u8>(dim - 1);
    if (cplx) {
        (void)keel::fft::fftshift_axis_col_major<keel::c64>(
            {x.complexData(), total}, R, C, P, axis, inverse, {r.complexDataMut(), total});
    } else {
        (void)keel::fft::fftshift_axis_col_major<keel::f64>(
            {x.doubleData(), total}, R, C, P, axis, inverse, {r.doubleDataMut(), total});
    }
    return r;
}

inline keel::f64 nextpow2Element(keel::f64 v_abs) noexcept
{
    if (keel::is_nan(v_abs)) return keel::Limits<keel::f64>::quiet_nan();
    if (keel::is_inf(v_abs)) return keel::Limits<keel::f64>::infinity();
    if (v_abs == 0.0) return 0.0;
    return keel::ceil(keel::log2(v_abs));
}

} // namespace

Value nextpow2(keel::f64 n, keel::Allocator *mr)
{
    return Value::scalar(nextpow2Element(keel::abs(n)), mr);
}

Value nextpow2(const Value &x, keel::Allocator *mr)
{
    if (x.isEmpty()) return x;
    if (x.isComplex()) {
        if (x.isScalar())
            return Value::scalar(nextpow2Element(keel::abs(x.complexData()[0])), mr);
        auto out = ops::createLikeUninit(x, ValueType::DOUBLE, mr);
        keel::f64 *dst = out.doubleDataMut();
        const keel::c64 *src = x.complexData();
        const keel::usize n = x.numel();
        for (keel::usize i = 0; i < n; ++i) dst[i] = nextpow2Element(keel::abs(src[i]));
        return out;
    }
    if (x.isScalar()) return Value::scalar(nextpow2Element(keel::abs(x.toScalar())), mr);
    auto out = ops::createLikeUninit(x, ValueType::DOUBLE, mr);
    keel::f64 *dst = out.doubleDataMut();
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const keel::ArrayRef<keel::f64> xv = x.viewDouble(scratch);
    for (keel::usize i = 0; i < xv.size(); ++i) dst[i] = nextpow2Element(keel::abs(xv[i]));
    return out;
}

Value fftshift(const Value &x, keel::Allocator *mr) { return cyclicShiftAll(x, false, mr); }
Value ifftshift(const Value &x, keel::Allocator *mr) { return cyclicShiftAll(x, true, mr); }
Value fftshift(const Value &x, keel::i32 dim, keel::Allocator *mr) { return cyclicShiftOneDim(x, dim, false, mr); }
Value ifftshift(const Value &x, keel::i32 dim, keel::Allocator *mr) { return cyclicShiftOneDim(x, dim, true, mr); }

} // namespace numkit::signal
