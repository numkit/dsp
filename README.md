# numkit/dsp

[![License: 0BSD](https://img.shields.io/badge/License-0BSD-blue.svg)](LICENSE)
[![C++20](https://img.shields.io/badge/C%2B%2B-20-blue.svg)](https://en.wikipedia.org/wiki/C%2B%2B20)

Core digital signal processing module for **[NumKit](https://github.com/numkit/numkit)**, built on `numkit_value`, `stem::signal`, and `keel::fft` with optional Google Highway SIMD acceleration (`NUMKIT_WITH_SIMD`).

---

## SAST Tools

[![PVS-Studio](https://img.shields.io/badge/PVS--Studio-SAST%20Verified-01a8e5?style=for-the-badge)](https://pvs-studio.com/pvs-studio/?utm_source=website&utm_medium=github&utm_campaign=open_source)

[PVS-Studio](https://pvs-studio.com/pvs-studio/?utm_source=website&utm_medium=github&utm_campaign=open_source) - static code analyzer for Enterprise (C, C++, C#, Go, and Java) and Web (JS and TS) development.

---

## Features

- **Fourier Transforms & Spectrum Utilities (`include/numkit/dsp.hpp`)**: `fft`, `ifft`, `fft2`, `ifft2`, `fftn`, `ifftn` (including `"symmetric"` / `"nonsymmetric"` enforcement), `czt`, `interpft`, `nextpow2`, `fftshift`, `ifftshift`.
- **Convolution & Deconvolution**: `conv`, `conv2` (standard and separable vector-matrix form), `convn`, `deconv`, `filter2`.
- **Correlation & Filtering**: `xcorr`, `xcov`, `filter` (Direct-Form II Transposed IIR/FIR with `zi`/`zf` state), and zero-phase `filtfilt`.
- **Runtime Registration**: `numkit::dsp::install(PluginContext&)` registers the 15 base-language DSP builtins (`fft`, `ifft`, `fft2`, `ifft2`, `fftn`, `ifftn`, `nextpow2`, `fftshift`, `ifftshift`, `conv`, `conv2`, `convn`, `deconv`, `filter`, `filter2`) in the bare namespace.

---

## Building & Testing

CMake target: `numkit_dsp` (alias `numkit::dsp`), test binary: `numkit_dsp_test` (`tests/cpp_api_test.cpp`).

```bash
cmake -B build -S . -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release
ctest --test-dir build -C Release --output-on-failure
```

---

## License

This software is released under the **[BSD Zero Clause License (0BSD)](LICENSE)**.
