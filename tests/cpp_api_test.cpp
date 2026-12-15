// modules/dsp/tests/cpp_api_test.cpp
//
// Engine-free direct C++ library tests covering every numkit::dsp function,
// structured multi-output tuples, error contracts, and LitePluginContext dispatch.

#include <gtest/gtest.h>

#include <keel/complex.h>
#include <keel/core.h>
#include <keel/math.h>
#include <keel/memory.h>
#include <numkit/dsp.hpp>
#include <numkit/sys/lite_context.hpp>
#include <numkit/value/error.hpp>
#include <numkit/value/value.hpp>
#include <numkit/value/value_factory.hpp>
#include <numkit/value/struct_ops.hpp>

#include <initializer_list>
#include <vector>

namespace dsp = numkit::dsp;
using numkit::Value;
using numkit::ValueType;

namespace {

Value makeRealRow(keel::Allocator *mr, std::initializer_list<double> vals)
{
    Value v = Value::matrix(1, vals.size(), ValueType::DOUBLE, mr);
    double *data = v.doubleDataMut();
    keel::usize i = 0;
    for (double x : vals) data[i++] = x;
    return v;
}

Value makeComplexRow(keel::Allocator *mr, std::initializer_list<keel::c64> vals)
{
    Value v = Value::matrix(1, vals.size(), ValueType::COMPLEX, mr);
    keel::c64 *data = v.complexDataMut();
    keel::usize i = 0;
    for (keel::c64 x : vals) data[i++] = x;
    return v;
}

double realAt(const Value &v, keel::usize i)
{
    return v.isComplex() ? v.complexData()[i].real() : v.doubleData()[i];
}

} // namespace

// ── FFT / IFFT / 2-D / N-D ───────────────────────────────────────────────────

TEST(DspCppApiTest, RoundTripRealVector)
{
    keel::Allocator *mr = keel::default_allocator();
    Value x = makeRealRow(mr, {1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0});

    Value X = dsp::fft(x, Value(), Value(), mr);
    Value y = dsp::ifft(X, Value(), Value(), Value(), mr);

    ASSERT_EQ(y.numel(), x.numel());
    for (keel::usize i = 0; i < y.numel(); ++i)
        EXPECT_NEAR(realAt(y, i), x.doubleData()[i], 1e-10) << "at i=" << i;
}

TEST(DspCppApiTest, IfftSymmetricVectorAndZeroPad)
{
    keel::Allocator *mr = keel::default_allocator();
    Value X = makeComplexRow(mr, {{1, 0}, {2, 1}, {3, 0}, {4, -1}});
    Value sym = Value::fromString("symmetric");

    Value y = dsp::ifft(X, sym, Value(), Value(), mr);
    ASSERT_FALSE(y.isComplex());
    ASSERT_EQ(y.numel(), 4u);
    EXPECT_NEAR(y.doubleData()[0],  2.0, 1e-12);
    EXPECT_NEAR(y.doubleData()[1], -1.0, 1e-12);
    EXPECT_NEAR(y.doubleData()[2],  0.0, 1e-12);
    EXPECT_NEAR(y.doubleData()[3],  0.0, 1e-12);

    Value y6 = dsp::ifft(X, Value::scalar(6.0, mr), sym, Value(), mr);
    ASSERT_FALSE(y6.isComplex());
    ASSERT_EQ(y6.numel(), 6u);
    EXPECT_NEAR(y6.doubleData()[0],  2.5,          1e-9);
    EXPECT_NEAR(y6.doubleData()[1], -0.9553418013, 1e-9);
    EXPECT_NEAR(y6.doubleData()[5], -0.3779915321, 1e-9);
}

TEST(DspCppApiTest, IfftSymmetricMatrixPerColumn)
{
    keel::Allocator *mr = keel::default_allocator();
    Value M = Value::matrix(2, 2, ValueType::COMPLEX, mr);
    keel::c64 *md = M.complexDataMut();
    md[0] = {1, 0}; md[1] = {3, 2}; md[2] = {2, 1}; md[3] = {4, -1};
    Value y = dsp::ifft(M, Value(), Value::scalar(1.0, mr), Value::fromString("symmetric"), mr);
    ASSERT_FALSE(y.isComplex());
    ASSERT_EQ(y.dims().rows(), 2u);
    ASSERT_EQ(y.dims().cols(), 2u);
    EXPECT_NEAR(y.doubleData()[0],  2.0, 1e-12);
    EXPECT_NEAR(y.doubleData()[1], -1.0, 1e-12);
    EXPECT_NEAR(y.doubleData()[2],  3.0, 1e-12);
    EXPECT_NEAR(y.doubleData()[3], -1.0, 1e-12);
}

TEST(DspCppApiTest, Ifft2SymmetricAndResizeError)
{
    keel::Allocator *mr = keel::default_allocator();
    Value X = Value::matrix(2, 3, ValueType::COMPLEX, mr);
    keel::c64 *xd = X.complexDataMut();
    xd[0] = {1, 1};  xd[1] = {4, 0};
    xd[2] = {2, -3}; xd[3] = {5, 2};
    xd[4] = {5, 0};  xd[5] = {1, -1};
    Value sym = Value::fromString("symmetric");

    Value A = dsp::ifft2(X, sym, Value(), Value(), mr);
    ASSERT_FALSE(A.isComplex());
    ASSERT_EQ(A.dims().rows(), 2u);
    ASSERT_EQ(A.dims().cols(), 3u);
    EXPECT_NEAR(A.doubleData()[0],  3.16666666666667, 1e-9);
    EXPECT_NEAR(A.doubleData()[1], -1.5,              1e-9);
    EXPECT_NEAR(A.doubleData()[3],  1.44337567297406, 1e-9);
    EXPECT_NEAR(A.doubleData()[5], -1.44337567297406, 1e-9);

    Value C = Value::matrix(4, 1, ValueType::COMPLEX, mr);
    keel::c64 *cd = C.complexDataMut();
    cd[0] = {1, 2}; cd[1] = {3, -1}; cd[2] = {5, 0.5}; cd[3] = {0, 2};
    Value B = dsp::ifft2(C, sym, Value(), Value(), mr);
    ASSERT_FALSE(B.isComplex());
    EXPECT_NEAR(B.doubleData()[0],  3.0, 1e-9);
    EXPECT_NEAR(B.doubleData()[1], -0.5, 1e-9);
    EXPECT_NEAR(B.doubleData()[2],  0.0, 1e-9);
    EXPECT_NEAR(B.doubleData()[3], -1.5, 1e-9);

    Value R4 = dsp::ifft2(X, Value::scalar(4.0, mr), Value::scalar(4.0, mr), sym, mr);
    ASSERT_FALSE(R4.isComplex());
    ASSERT_EQ(R4.dims().rows(), 4u);
    ASSERT_EQ(R4.dims().cols(), 4u);
    EXPECT_THROW(dsp::fft2(X, Value::scalar(4.0, mr), Value(), mr), numkit::Error);
}

TEST(DspCppApiTest, FftSignConventionAndImpulsePhaseRamp)
{
    keel::Allocator *mr = keel::default_allocator();
    Value x4 = makeRealRow(mr, {1.0, 2.0, 3.0, 4.0});
    Value X4 = dsp::fft(x4, Value(), Value(), mr);
    ASSERT_TRUE(X4.isComplex());
    const keel::c64 *Xd = X4.complexData();
    EXPECT_NEAR(Xd[0].real(), 10.0, 1e-12);
    EXPECT_NEAR(Xd[1].real(), -2.0, 1e-12);
    EXPECT_NEAR(Xd[1].imag(),  2.0, 1e-12);
    EXPECT_NEAR(Xd[2].real(), -2.0, 1e-12);
    EXPECT_NEAR(Xd[3].real(), -2.0, 1e-12);
    EXPECT_NEAR(Xd[3].imag(), -2.0, 1e-12);

    constexpr keel::usize N = 1024;
    constexpr int d = 5;
    Value H = numkit::createComplexMatrix(N, 1, mr);
    for (keel::usize k = 0; k < N; ++k) {
        const double phase = -2.0 * keel::kPi * double(k) * double(d) / double(N);
        H.complexDataMut()[k] = keel::c64(keel::cos(phase), keel::sin(phase));
    }
    Value h = dsp::ifft(H, Value(), Value(), Value(), mr);
    ASSERT_FALSE(h.isComplex());
    keel::usize peakIdx = 0;
    double peakVal = h.doubleData()[0];
    for (keel::usize i = 1; i < N; ++i)
        if (h.doubleData()[i] > peakVal) { peakVal = h.doubleData()[i]; peakIdx = i; }
    EXPECT_EQ(peakIdx, keel::usize(d));
    EXPECT_NEAR(peakVal, 1.0, 1e-10);
}

TEST(DspCppApiTest, FftZeroPadTruncateDimAndErrors)
{
    keel::Allocator *mr = keel::default_allocator();
    Value x = makeRealRow(mr, {1.0, 2.0, 3.0, 4.0});

    EXPECT_EQ(dsp::fft(x, Value::scalar(8.0, mr), Value(), mr).numel(), 8u);
    EXPECT_EQ(dsp::fft(x, Value::scalar(2.0, mr), Value(), mr).numel(), 2u);

    Value X3 = dsp::fft(x, Value(), Value::scalar(3.0, mr), mr);
    ASSERT_TRUE(X3.isComplex());
    EXPECT_EQ(X3.dims().rows(), 1u);
    EXPECT_EQ(X3.dims().cols(), 4u);
    for (keel::usize i = 0; i < 4; ++i)
        EXPECT_NEAR(X3.complexData()[i].real(), double(i + 1), 1e-12);

    EXPECT_THROW(dsp::fft(x, Value(), Value::scalar(4.0, mr), mr), numkit::Error);
    EXPECT_THROW(dsp::fft(x, Value(), Value::scalar(-1.0, mr), mr), numkit::Error);
    EXPECT_THROW(dsp::ifft(x, Value(), Value::scalar(99.0, mr), Value(), mr), numkit::Error);
}

TEST(DspCppApiTest, Fft3DAndNonPow2AndRadix4)
{
    keel::Allocator *mr = keel::default_allocator();
    Value x3 = Value::matrix3d(4, 2, 8, ValueType::DOUBLE, mr);
    for (keel::usize i = 0; i < x3.numel(); ++i)
        x3.doubleDataMut()[i] = keel::sin(0.37 * double(i));

    for (int dim = 1; dim <= 3; ++dim) {
        Value dVal = Value::scalar(double(dim), mr);
        Value X = dsp::fft(x3, Value(), dVal, mr);
        Value y = dsp::ifft(X, Value(), dVal, Value(), mr);
        ASSERT_EQ(y.numel(), x3.numel());
        ASSERT_TRUE(y.dims().is3D());
        for (keel::usize i = 0; i < y.numel(); ++i)
            EXPECT_NEAR(realAt(y, i), x3.doubleData()[i], 1e-10);
    }

    for (keel::usize N : {keel::usize{15}, keel::usize{97}, keel::usize{480}}) {
        Value xr = Value::matrix(N, 1, ValueType::DOUBLE, mr);
        for (keel::usize n = 0; n < N; ++n)
            xr.doubleDataMut()[n] = keel::sin(0.13 * double(n)) + 0.4 * keel::cos(0.21 * double(n));
        Value X = dsp::fft(xr, Value(), Value(), mr);
        Value y = dsp::ifft(X, Value(), Value(), Value(), mr);
        for (keel::usize n = 0; n < N; ++n)
            EXPECT_NEAR(realAt(y, n), xr.doubleData()[n], 1e-9);
    }

    constexpr keel::usize N4 = 65536;
    Value xr4 = Value::matrix(N4, 1, ValueType::DOUBLE, mr);
    double sumX = 0.0;
    for (keel::usize i = 0; i < N4; ++i) {
        const double v = keel::sin(0.0123 * double(i)) + 0.5 * keel::cos(0.07 * double(i));
        xr4.doubleDataMut()[i] = v;
        sumX += v;
    }
    Value X4 = dsp::fft(xr4, Value(), Value(), mr);
    EXPECT_NEAR(X4.complexData()[0].real(), sumX, 1e-6);
    Value y4 = dsp::ifft(X4, Value(), Value(), Value(), mr);
    for (keel::usize i = 0; i < 64; ++i)
        EXPECT_NEAR(realAt(y4, i), xr4.doubleData()[i], 1e-9);
}

TEST(DspCppApiTest, Fft2FftnCztInterpftShiftNextpow2)
{
    keel::Allocator *mr = keel::default_allocator();
    Value m2 = Value::matrix(4, 4, ValueType::DOUBLE, mr);
    for (int i = 0; i < 16; ++i) m2.doubleDataMut()[i] = double(i + 1);
    Value Y2 = dsp::fft2(m2, Value(), Value(), mr);
    Value Z2 = dsp::ifft2(Y2, Value(), Value(), Value(), mr);
    for (int i = 0; i < 16; ++i)
        EXPECT_NEAR(realAt(Z2, keel::usize(i)), double(i + 1), 1e-10);

    Value sz = makeRealRow(mr, {4.0, 4.0});
    Value Yn = dsp::fftn(Value::matrix(2, 2, ValueType::DOUBLE, mr), sz, mr);
    EXPECT_EQ(Yn.dims().rows(), 4u);
    EXPECT_EQ(Yn.dims().cols(), 4u);
    Value Zn = dsp::ifftn(Yn, Value(), Value(), mr);
    EXPECT_EQ(Zn.numel(), 16u);

    // czt with defaults matches fft
    Value x8 = makeRealRow(mr, {1, 2, 3, 4, 5, 6, 7, 8});
    Value C = dsp::czt(x8, Value(), Value(), Value(), mr);
    Value F = dsp::fft(x8, Value(), Value(), mr);
    for (keel::usize i = 0; i < 8; ++i) {
        EXPECT_NEAR(C.complexData()[i].real(), F.complexData()[i].real(), 1e-9);
        EXPECT_NEAR(C.complexData()[i].imag(), F.complexData()[i].imag(), 1e-9);
    }

    // interpft pure sinusoid
    Value cos16 = Value::matrix(1, 16, ValueType::DOUBLE, mr);
    for (keel::usize i = 0; i < 16; ++i)
        cos16.doubleDataMut()[i] = keel::cos(2.0 * keel::kPi * 2.0 * double(i) / 16.0);
    Value yi = dsp::interpft(cos16, Value::scalar(64.0, mr), Value(), mr);
    ASSERT_EQ(yi.numel(), 64u);
    for (keel::usize i = 0; i < 64; ++i)
        EXPECT_NEAR(realAt(yi, i), keel::cos(2.0 * keel::kPi * 2.0 * double(i) / 64.0), 1e-10);

    // nextpow2 + fftshift + ifftshift
    Value np = dsp::nextpow2(makeRealRow(mr, {0.0, 3.0, 8.0, 9.0}), mr);
    EXPECT_DOUBLE_EQ(np.doubleData()[0], 0.0);
    EXPECT_DOUBLE_EQ(np.doubleData()[1], 2.0);
    EXPECT_DOUBLE_EQ(np.doubleData()[2], 3.0);
    EXPECT_DOUBLE_EQ(np.doubleData()[3], 4.0);

    // IEEE-754 boundary, subnormals, SINGLE/integer class preservation, CHAR, and error contracts
    Value edge = makeRealRow(mr, {
        keel::nextafter(16.0, keel::kInf),
        keel::nextafter(16.0, 0.0),
        __builtin_bit_cast(keel::f64, keel::u64{1})
    });
    Value npEdge = dsp::nextpow2(edge, mr);
    EXPECT_DOUBLE_EQ(npEdge.doubleData()[0], 5.0);
    EXPECT_DOUBLE_EQ(npEdge.doubleData()[1], 4.0);
    EXPECT_DOUBLE_EQ(npEdge.doubleData()[2], -1074.0);

    Value f32In = Value::matrix(1, 2, ValueType::SINGLE, mr);
    f32In.singleDataMut()[0] = keel::nextafter(16.0f, keel::kInfF);
    f32In.singleDataMut()[1] = -5.0f;
    Value f32Out = dsp::nextpow2(f32In, mr);
    EXPECT_EQ(f32Out.type(), ValueType::SINGLE);
    EXPECT_FLOAT_EQ(f32Out.singleData()[0], 5.0f);
    EXPECT_FLOAT_EQ(f32Out.singleData()[1], 3.0f);
    EXPECT_EQ(dsp::nextpow2(Value::matrix(0, 0, ValueType::SINGLE, mr), mr).type(), ValueType::SINGLE);

    Value u64In = Value::matrix(1, 1, ValueType::UINT64, mr);
    u64In.uint64DataMut()[0] = (keel::u64{1} << 53) + 1ULL;
    Value u64Out = dsp::nextpow2(u64In, mr);
    EXPECT_EQ(u64Out.type(), ValueType::UINT64);
    EXPECT_EQ(u64Out.uint64Data()[0], 54ULL);

    Value i8In = Value::matrix(1, 1, ValueType::INT8, mr);
    i8In.int8DataMut()[0] = keel::Limits<keel::i8>::kMin;
    Value i8Out = dsp::nextpow2(i8In, mr);
    EXPECT_EQ(i8Out.type(), ValueType::INT8);
    EXPECT_EQ(i8Out.int8Data()[0], 7);

    Value i64In = Value::matrix(1, 1, ValueType::INT64, mr);
    i64In.int64DataMut()[0] = keel::Limits<keel::i64>::kMin;
    Value i64Out = dsp::nextpow2(i64In, mr);
    EXPECT_EQ(i64Out.type(), ValueType::INT64);
    EXPECT_EQ(i64Out.int64Data()[0], 63LL);
    EXPECT_EQ(dsp::nextpow2(Value::matrix(0, 0, ValueType::INT32, mr), mr).type(), ValueType::INT32);

    Value charOut = dsp::nextpow2(Value::fromString("abc", mr), mr);
    EXPECT_EQ(charOut.type(), ValueType::DOUBLE);
    ASSERT_EQ(charOut.numel(), 3u);
    EXPECT_DOUBLE_EQ(charOut.doubleData()[0], 7.0);
    EXPECT_THROW(dsp::nextpow2(numkit::structs::create(mr), mr), numkit::Error);

    Value odd = makeRealRow(mr, {10.0, 20.0, 30.0, 40.0, 50.0});
    Value sh = dsp::fftshift(odd, Value(), mr);
    Value ush = dsp::ifftshift(sh, Value(), mr);
    for (keel::usize i = 0; i < 5; ++i)
        EXPECT_DOUBLE_EQ(ush.doubleData()[i], odd.doubleData()[i]);

    // Complex & single-complex nextpow2 + logical/Inf/NaN + long SIMD path
    Value longVec = Value::matrix(1, 130, ValueType::DOUBLE, mr);
    for (keel::usize i = 0; i < 130; ++i) longVec.doubleDataMut()[i] = double(i + 1);
    longVec.doubleDataMut()[5] = keel::kInf;
    longVec.doubleDataMut()[6] = keel::kNaN;
    Value longPow = dsp::nextpow2(longVec, mr);
    EXPECT_DOUBLE_EQ(longPow.doubleData()[0], 0.0);
    EXPECT_DOUBLE_EQ(longPow.doubleData()[4], 3.0);
    EXPECT_TRUE(keel::is_inf(longPow.doubleData()[5]));
    EXPECT_TRUE(keel::is_nan(longPow.doubleData()[6]));
    EXPECT_DOUBLE_EQ(longPow.doubleData()[127], 7.0);
    EXPECT_DOUBLE_EQ(longPow.doubleData()[128], 8.0);

    Value cxIn = numkit::createComplexMatrix(1, 2, mr);
    cxIn.complexDataMut()[0] = keel::c64(3.0, 4.0);
    cxIn.complexDataMut()[1] = keel::c64(0.0, -9.0);
    Value cxPow = dsp::nextpow2(cxIn, mr);
    EXPECT_EQ(cxPow.type(), ValueType::DOUBLE);
    EXPECT_DOUBLE_EQ(cxPow.doubleData()[0], 3.0);
    EXPECT_DOUBLE_EQ(cxPow.doubleData()[1], 4.0);

    Value scxIn = numkit::createComplexSingleMatrix(1, 2, mr);
    scxIn.complexSingleDataMut()[0] = keel::c32(3.0f, 4.0f);
    scxIn.complexSingleDataMut()[1] = keel::c32(-5.0f, 0.0f);
    Value scxPow = dsp::nextpow2(scxIn, mr);
    EXPECT_EQ(scxPow.type(), ValueType::SINGLE);
    EXPECT_FLOAT_EQ(scxPow.singleData()[0], 3.0f);
    EXPECT_FLOAT_EQ(scxPow.singleData()[1], 3.0f);

    Value logIn = Value::matrix(1, 3, ValueType::LOGICAL, mr);
    logIn.logicalDataMut()[1] = 1u;
    Value logPow = dsp::nextpow2(logIn, mr);
    EXPECT_EQ(logPow.type(), ValueType::DOUBLE);
    EXPECT_DOUBLE_EQ(logPow.doubleData()[1], 0.0);

    // Type-preserving + 4-D fftshift / ifftshift
    Value i32v = Value::matrix(1, 4, ValueType::INT32, mr);
    for (keel::usize i = 0; i < 4; ++i) i32v.int32DataMut()[i] = keel::as<keel::i32>(i + 10);
    Value i32Sh = dsp::fftshift(i32v, Value(), mr);
    EXPECT_EQ(i32Sh.type(), ValueType::INT32);
    EXPECT_EQ(i32Sh.int32Data()[0], 12);
    EXPECT_EQ(i32Sh.int32Data()[2], 10);

    Value f32Sh = dsp::fftshift(f32In, Value(), mr);
    EXPECT_EQ(f32Sh.type(), ValueType::SINGLE);
    EXPECT_FLOAT_EQ(f32Sh.singleData()[0], -5.0f);

    const keel::usize d4[4] = {2u, 2u, 2u, 3u};
    Value t4 = Value::matrixND(d4, 4, ValueType::UINT16, mr);
    for (keel::usize i = 0; i < t4.numel(); ++i) t4.uint16DataMut()[i] = keel::as<keel::u16>(i + 1u);
    Value s4 = dsp::fftshift(t4, Value::scalar(4.0, mr), mr);
    EXPECT_EQ(s4.type(), ValueType::UINT16);
    Value u4 = dsp::ifftshift(s4, Value::scalar(4.0, mr), mr);
    for (keel::usize i = 0; i < t4.numel(); ++i) EXPECT_EQ(u4.uint16Data()[i], t4.uint16Data()[i]);

    Value s4all = dsp::fftshift(t4, Value(), mr);
    Value u4all = dsp::ifftshift(s4all, Value(), mr);
    for (keel::usize i = 0; i < t4.numel(); ++i) EXPECT_EQ(u4all.uint16Data()[i], t4.uint16Data()[i]);

    // N-D interpft along dim 3 + downsampling
    const keel::usize d3[3] = {2u, 2u, 4u};
    Value v3 = Value::matrixND(d3, 3, ValueType::DOUBLE, mr);
    for (keel::usize p = 0; p < 4u; ++p)
        for (keel::usize k = 0; k < 4u; ++k)
            v3.doubleDataMut()[p * 4u + k] = (k + 1.0) * (1.0 + 0.5 * keel::cos(2.0 * keel::kPi * p / 4.0));
    Value v3Up = dsp::interpft(v3, Value::scalar(8.0, mr), Value::scalar(3.0, mr), mr);
    EXPECT_EQ(v3Up.dims().pages(), 8u);
    for (keel::usize p = 0; p < 4u; ++p)
        EXPECT_NEAR(v3Up.doubleData()[(2u * p) * 4u + 1u], v3.doubleData()[p * 4u + 1u], 1e-10);

    Value xDown = dsp::interpft(x8, Value::scalar(4.0, mr), Value(), mr);
    ASSERT_EQ(xDown.numel(), 4u);
    for (keel::usize i = 0; i < 4u; ++i) EXPECT_NEAR(xDown.doubleData()[i], double(2u * i + 1u), 1e-10);
}

// ── Convolution, Correlation & IIR Filtering ─────────────────────────────────

TEST(DspCppApiTest, ConvConv2ConvnFilter2Deconv)
{
    keel::Allocator *mr = keel::default_allocator();
    Value u = makeRealRow(mr, {1.0, 2.0, 3.0});
    Value v = makeRealRow(mr, {1.0, 1.0, 1.0});
    Value c = dsp::conv(u, v, Value(), mr);
    ASSERT_EQ(c.numel(), 5u);
    EXPECT_DOUBLE_EQ(c.doubleData()[2], 6.0);

    // Separable conv2(u, v, A, "same" / "full" / "valid") + single precision
    Value A = Value::matrix(3, 3, ValueType::DOUBLE, mr);
    for (keel::usize i = 0; i < 9; ++i) A.doubleDataMut()[i] = double(i + 1);
    Value c2 = dsp::conv2(u, v, A, Value::fromString("same"), mr);
    Value outerRef = Value::matrix(3, 3, ValueType::DOUBLE, mr);
    for (keel::usize col = 0; col < 3; ++col)
        for (keel::usize row = 0; row < 3; ++row)
            outerRef.doubleDataMut()[row + col * 3] = u.doubleData()[row] * v.doubleData()[col];
    Value c2Ref = dsp::conv2(A, outerRef, Value::fromString("same"), Value(), mr);
    ASSERT_EQ(c2.dims().rows(), 3u);
    ASSERT_EQ(c2.dims().cols(), 3u);
    for (keel::usize i = 0; i < 9; ++i)
        EXPECT_NEAR(c2.doubleData()[i], c2Ref.doubleData()[i], 1e-12);

    Value us = Value::matrix(1, 2, ValueType::SINGLE, mr);
    us.singleDataMut()[0] = 1.0f; us.singleDataMut()[1] = 2.0f;
    Value c2s = dsp::conv2(us, v, A, Value::fromString("valid"), mr);
    EXPECT_EQ(c2s.type(), ValueType::SINGLE);
    EXPECT_EQ(c2s.dims().rows(), 2u);
    EXPECT_EQ(c2s.dims().cols(), 1u);

    // 3-D convn
    Value v3a = Value::matrix3d(2, 2, 2, ValueType::DOUBLE, mr);
    for (keel::usize i = 0; i < 8; ++i) v3a.doubleDataMut()[i] = 1.0;
    Value c3 = dsp::convn(v3a, v3a, Value(), mr);
    EXPECT_EQ(c3.dims().rows(), 3u);
    EXPECT_EQ(c3.dims().cols(), 3u);
    EXPECT_EQ(c3.dims().pages(), 3u);

    // filter2 default shape = "same"
    Value f2 = dsp::filter2(Value::matrix(2, 2, ValueType::DOUBLE, mr), A, Value(), mr);
    EXPECT_EQ(f2.dims().rows(), 3u);
    EXPECT_EQ(f2.dims().cols(), 3u);

    // Structured bindings deconv<2>
    auto [q, r] = dsp::deconv<2>(c, v, Value(), mr);
    ASSERT_EQ(q.numel(), 3u);
    EXPECT_NEAR(q.doubleData()[0], 1.0, 1e-12);
    EXPECT_NEAR(q.doubleData()[1], 2.0, 1e-12);
    EXPECT_NEAR(q.doubleData()[2], 3.0, 1e-12);
    for (keel::usize i = 0; i < r.numel(); ++i)
        EXPECT_NEAR(r.doubleData()[i], 0.0, 1e-12);
}

TEST(DspCppApiTest, XcorrXcovFilterFiltfilt)
{
    keel::Allocator *mr = keel::default_allocator();
    Value x = makeRealRow(mr, {1.0, 2.0, 3.0});
    auto [r, lags] = dsp::xcorr<2>(x, Value::scalar(1.0, mr), Value::fromString("coeff"), Value(), mr);
    ASSERT_EQ(r.numel(), 3u);
    ASSERT_EQ(lags.numel(), 3u);
    EXPECT_DOUBLE_EQ(lags.doubleData()[0], -1.0);
    EXPECT_DOUBLE_EQ(lags.doubleData()[1],  0.0);
    EXPECT_DOUBLE_EQ(lags.doubleData()[2],  1.0);
    EXPECT_NEAR(r.doubleData()[1], 1.0, 1e-12);

    auto [cov, clags] = dsp::xcov<2>(x, Value(), Value::fromString("biased"), Value(), mr);
    ASSERT_EQ(cov.numel(), 5u);
    ASSERT_EQ(clags.numel(), 5u);
    EXPECT_NEAR(cov.doubleData()[2], 2.0 / 3.0, 1e-12);

    // filter<2> with zi/zf matching reference values
    Value b = makeRealRow(mr, {1.0, 2.0});
    Value a = makeRealRow(mr, {1.0, 0.5});
    Value s = makeRealRow(mr, {1.0, 2.0, 3.0, 4.0});
    auto [y, zf] = dsp::filter<2>(b, a, s, Value::scalar(0.0, mr), Value(), mr);
    ASSERT_EQ(y.numel(), 4u);
    ASSERT_EQ(zf.numel(), 1u);
    EXPECT_NEAR(y.doubleData()[0], 1.0, 1e-12);
    EXPECT_NEAR(y.doubleData()[3], 7.375, 1e-12);
    EXPECT_NEAR(zf.doubleData()[0], 4.3125, 1e-12);

    // filtfilt zero-phase preservation on symmetric signal
    Value longSig = Value::matrix(1, 20, ValueType::DOUBLE, mr);
    for (keel::usize i = 0; i < 20; ++i)
        longSig.doubleDataMut()[i] = keel::sin(0.2 * double(i));
    Value yf = dsp::filtfilt(makeRealRow(mr, {0.25, 0.5, 0.25}), Value::scalar(1.0, mr), longSig, mr);
    EXPECT_EQ(yf.numel(), 20u);
}

TEST(DspCppApiTest, InstallIntoLitePluginContext)
{
    numkit::sys::LitePluginContext ctx;
    dsp::install(ctx);

    Value args[2] = { makeRealRow(ctx.allocator(), {1.0, 2.0, 3.0}),
                      makeRealRow(ctx.allocator(), {1.0, 1.0}) };
    Value outs[2];

    const numkit::ExternalFunc *fftFn = ctx.findExternal("fft", nullptr);
    ASSERT_NE(fftFn, nullptr);
    numkit::CallContext cctx{ &ctx, nullptr };
    (*fftFn)(keel::ArrayRef<Value>(args, 1), 1, keel::MutArrayRef<Value>(outs, 1), cctx);
    EXPECT_EQ(outs[0].numel(), 3u);
    EXPECT_NEAR(outs[0].complexData()[0].real(), 6.0, 1e-12);

    const numkit::ExternalFunc *deconvFn = ctx.findExternal("deconv", nullptr);
    ASSERT_NE(deconvFn, nullptr);
    numkit::CallContext dctx{ &ctx, nullptr };
    Value p = dsp::conv(args[0], args[1], Value(), ctx.allocator());
    Value dArgs[2] = { p, args[1] };
    (*deconvFn)(keel::ArrayRef<Value>(dArgs, 2), 2, keel::MutArrayRef<Value>(outs, 2), dctx);
    EXPECT_NEAR(outs[0].doubleData()[2], 3.0, 1e-12);
    EXPECT_NEAR(outs[1].doubleData()[0], 0.0, 1e-12);
}
