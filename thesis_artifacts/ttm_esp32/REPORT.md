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
- **Suspected Mechanism:** The crash is consistent with a lifetime-tracking bug in TFLite Micro's greedy memory planner on TTM's 1,600-tensor graph. 
- **Memory Footprint:** The linear planner (which avoids buffer reuse) requires 2,945,744 B of activation memory. This is **21.6× the RAM actually available** for the tensor arena (136 KB, after WiFi and app overhead) and **5.7× the ESP32-C6's total 512 KB SRAM**. TTM fits at all only because the greedy planner compresses the footprint to 160 KB.
- **Compute:** The ESP32-C6 (RV32IMAC) has no hardware FPU, so float32 inference would be software-emulated even if it fit.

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

## 6. Reproducibility
To reproduce this investigation:
1. Fine-tune the TTM model (`finetune_ttm.py`).
2. Export to ONNX using `export_ttm_onnx.py` (requires `dynamo=True`).
3. Convert to TFLite float32 using `onnx_to_tf_ttm.py`.
4. Patch the `esp-tflite-micro` kernels using the files in `patched_kernels/`.
5. Flash the firmware in `main_ttm.cpp` using ESP-IDF v5.3.1.

## Conclusion
TTM does not fit on the ESP32-C6 in its current form. Even in float32, the linear memory footprint (2.9 MB) exceeds the hardware SRAM by a factor of 5.7x, and the greedy planner required to compress it has an unresolved lifetime-tracking fault.
