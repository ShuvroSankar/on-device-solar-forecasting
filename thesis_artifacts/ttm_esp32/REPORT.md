# TTM on ESP32-C6: Deployment Investigation Report

This report documents the attempted deployment of IBM's Tiny Time Mixer (TTM-R2) on the ESP32-C6.

## Model Details
- **Architecture:** TTM-R2 (70,972 parameters)
- **Context Length:** 52 steps
- **Forecast Length:** 16 steps
- **Conversion:** PyTorch -> ONNX (max abs diff 1e-6) -> TFLite float32 (max abs diff 2e-6).

## Deployment Attempts & Failures

### 1. Float32 (No Quantization)
- **Arena Allocation:** Loads successfully with 160,152 / 245,760 bytes allocated.
- **Execution:** Runs approximately 8 operators, then crashes at the 3rd `GATHER` node with a RISC-V store/AMO access fault (`MCAUSE=0x7`).
- **Root Cause:** The TFLite Micro greedy memory planner suffers a lifetime-tracking bug on TTM's 1,600-tensor graph. The linear planner (which avoids buffer reuse) requires 2.9 MB of activation memory. Since the ESP32-C6 only has 512 KB SRAM, the model physically does not fit without buffer reuse.

### 2. Full Int8 Quantization
- **Status:** Converts, but fails at runtime on 100% of test windows.
- **Error:** `data[i] != 0` at fixed DIV nodes.
- **Root Cause:** TTM's Erf/GELU activation decomposes into a rational approximation. The divisor tensor has a dynamic range of 0 to 7.4, meaning ~77% of its int8 activations collapse to the zero-point. The DIV kernel correctly refuses to divide by zero.

### 3. Int16x8 Quantization
- **Status:** Fails at conversion.
- **Root Cause:** The `freq_token` input is int64, forcing a Cast. The int16 calibrator cannot record min/max for integer-valued Cast outputs.

### 4. Dynamic-Range Quantization
- **Status:** Converts and passes numerical parity (0.49% relative error).
- **Failure:** TFLite Micro does not ship kernels for dynamic-range quantization.

## Kernel Patches
Seven kernel modifications were required just to get the float32 model to execute past allocation:
- Added `SIGN` kernel.
- Added `SELECT` registration.
- Added int64 branches in `Cast`, `Select`, `Add`, and `Gather`.

## Conclusion
TTM does not fit on the ESP32-C6 in its current form. Even in float32, the linear memory footprint (2.9 MB) exceeds the hardware SRAM by a factor of 5.7x.
