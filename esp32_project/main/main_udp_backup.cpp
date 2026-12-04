// Live 24-hour node, UDP-logging variant, v2.
//
// Changes from v1:
//   1. MIN_VALID_SAMPLES lowered 270 -> 150, so records with 50-90 % valid samples
//      still count and the model buffer stays warm overnight.
//   2. A "# reset reason" status line is sent at every boot.
//   3. Each record carries I2C error counts by type, separately for the INA226 and
//      the VEML7700, as six extra CSV columns after f90:
//        i_to,i_nack,i_oth   INA226: timeouts, NACK/transaction failures, other
//        v_to,v_nack,v_oth   VEML7700: same breakdown
//      (counted per I2C call; the INA226 makes two calls per sample)
//
// Everything else is unchanged: Wi-Fi + SNTP -> 1 Hz sampling -> 5-minute records
// aligned to the wall clock -> ring buffer -> SmallTCN int8 forecast -> CSV lines
// sent over UDP (and printed on serial).
//
// Line convention: lines starting with "20" or "timestamp" are CSV data,
// lines starting with "#" are status messages.
//
// Needs main/wifi_secrets.h defining WIFI_SSID, WIFI_PASS, LOG_HOST, LOG_PORT.

#include <stdio.h>
#include <stdarg.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include <sys/time.h>
#include <algorithm>
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "driver/i2c_master.h"
#include "esp_log.h"
#include "esp_system.h"
#include "esp_wifi.h"
#include "esp_event.h"
#include "esp_netif.h"
#include "esp_sntp.h"
#include "nvs_flash.h"
#include "lwip/sockets.h"

// TensorFlow Lite Micro
#include "tensorflow/lite/micro/micro_mutable_op_resolver.h"
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/schema/schema_generated.h"
#include "model_data.h"

#include "wifi_secrets.h"

#ifndef LOG_HOST
#error "Define LOG_HOST (the Mac's IP address) in main/wifi_secrets.h"
#endif
#ifndef LOG_PORT
#error "Define LOG_PORT (e.g. 5005) in main/wifi_secrets.h"
#endif

// --- Hardware / model configuration ---
#define SCL 6
#define SDA 7

#define PANEL_KWP   0.0004f      // 0.4 W panel, in kWp
#define NORM_MEAN   8.908711f    // SmallTCN train-fit stats (from checkpoint)
#define NORM_STD    15.765120f

#define CONTEXT_LEN  36
#define FORECAST_LEN 18
#define N_CH         5

#define ARENA_SIZE (176 * 1024)

#define RECORD_SECONDS     300   // 5-minute records
// A record needs at least this many valid INA226 samples (50 % of 300), otherwise
// it is treated as a gap: logged, but not fed to the model, and the buffer resets.
// (v1 used 270; overnight records at 86-89 % were being discarded.)
#define MIN_VALID_SAMPLES  150

constexpr int kTensorArenaSize = ARENA_SIZE;
alignas(16) static uint8_t tensor_arena[kTensorArenaSize];

static float ring_buffer[CONTEXT_LEN][N_CH];

// ---------------------------------------------------------------- output (serial + UDP)
static int s_sock = -1;
static struct sockaddr_in s_dest;

// Print one line (no trailing newline in `line`) on serial and, once the socket
// exists, send it to the Mac as one UDP datagram.
static void emit_line(const char *line) {
    printf("%s\n", line);
    if (s_sock >= 0) {
        char buf[640];
        int n = snprintf(buf, sizeof(buf), "%s\n", line);
        if (n > 0 && n < (int)sizeof(buf)) {
            sendto(s_sock, buf, n, 0, (struct sockaddr *)&s_dest, sizeof(s_dest));
        }
    }
}

static void emitf(const char *fmt, ...) {
    char line[600];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(line, sizeof(line), fmt, ap);
    va_end(ap);
    emit_line(line);
}

static void init_udp_logger() {
    s_sock = socket(AF_INET, SOCK_DGRAM, IPPROTO_IP);
    if (s_sock < 0) {
        printf("# UDP socket creation failed\n");
        return;
    }
    memset(&s_dest, 0, sizeof(s_dest));
    s_dest.sin_family = AF_INET;
    s_dest.sin_port = htons(LOG_PORT);
    if (inet_pton(AF_INET, LOG_HOST, &s_dest.sin_addr) != 1) {
        printf("# bad LOG_HOST address\n");
        close(s_sock);
        s_sock = -1;
        return;
    }
    emitf("# UDP logging to %s:%d", LOG_HOST, (int)LOG_PORT);
}

[[noreturn]] static void halt(const char *msg) {
    while (1) {
        emitf("# FATAL: %s", msg);
        vTaskDelay(pdMS_TO_TICKS(2000));
    }
}

static const char *reset_reason_name(esp_reset_reason_t r) {
    switch (r) {
        case ESP_RST_POWERON:   return "POWERON (power applied)";
        case ESP_RST_EXT:       return "EXT (reset pin)";
        case ESP_RST_SW:        return "SW (esp_restart)";
        case ESP_RST_PANIC:     return "PANIC (crash)";
        case ESP_RST_INT_WDT:   return "INT_WDT (watchdog)";
        case ESP_RST_TASK_WDT:  return "TASK_WDT (watchdog)";
        case ESP_RST_WDT:       return "WDT (watchdog)";
        case ESP_RST_DEEPSLEEP: return "DEEPSLEEP";
        case ESP_RST_BROWNOUT:  return "BROWNOUT (supply dipped)";
        default:                return "OTHER (see code in esp_system.h, esp_reset_reason_t)";
    }
}

// ---------------------------------------------------------------- Wi-Fi & time
static volatile bool s_sntp_started = false;

static void net_event_handler(void *, esp_event_base_t base, int32_t id, void *data) {
    if (base == WIFI_EVENT && id == WIFI_EVENT_STA_START) {
        esp_wifi_connect();
    } else if (base == WIFI_EVENT && id == WIFI_EVENT_STA_DISCONNECTED) {
        auto *d = (wifi_event_sta_disconnected_t *)data;
        printf("# wifi disconnected (reason %d), retrying\n", (int)d->reason);
        esp_wifi_connect();
    } else if (base == IP_EVENT && id == IP_EVENT_STA_GOT_IP) {
        printf("# wifi connected, got IP\n");
        if (!s_sntp_started) {
            esp_sntp_setoperatingmode(ESP_SNTP_OPMODE_POLL);
            esp_sntp_setservername(0, "pool.ntp.org");
            esp_sntp_init();
            s_sntp_started = true;
        }
    }
}

static void init_wifi_and_time() {
    esp_err_t r = nvs_flash_init();
    if (r == ESP_ERR_NVS_NO_FREE_PAGES || r == ESP_ERR_NVS_NEW_VERSION_FOUND) {
        nvs_flash_erase();
        r = nvs_flash_init();
    }
    if (r != ESP_OK) halt("nvs_flash_init failed");

    if (esp_netif_init() != ESP_OK) halt("esp_netif_init failed");
    if (esp_event_loop_create_default() != ESP_OK) halt("event loop creation failed");
    esp_netif_create_default_wifi_sta();

    wifi_init_config_t cfg = WIFI_INIT_CONFIG_DEFAULT();
    if (esp_wifi_init(&cfg) != ESP_OK) halt("esp_wifi_init failed");
    esp_event_handler_register(WIFI_EVENT, ESP_EVENT_ANY_ID, &net_event_handler, NULL);
    esp_event_handler_register(IP_EVENT, IP_EVENT_STA_GOT_IP, &net_event_handler, NULL);

    wifi_config_t wifi_config = {};
    strncpy((char *)wifi_config.sta.ssid, WIFI_SSID, sizeof(wifi_config.sta.ssid) - 1);
    strncpy((char *)wifi_config.sta.password, WIFI_PASS, sizeof(wifi_config.sta.password) - 1);
    esp_wifi_set_mode(WIFI_MODE_STA);
    esp_wifi_set_config(WIFI_IF_STA, &wifi_config);
    if (esp_wifi_start() != ESP_OK) halt("esp_wifi_start failed");
    printf("# connecting to Wi-Fi...\n");

    // Dhaka = UTC+6. A 6 h offset is a multiple of 300 s, so local 5-minute
    // boundaries coincide with epoch multiples of 300.
    setenv("TZ", "<+06>-6", 1);
    tzset();

    printf("# waiting for SNTP sync (max 120 s)...\n");
    for (int i = 0; i < 60; i++) {
        time_t t = time(NULL);
        if (t > 1767225600) {   // 2026-01-01 00:00:00 UTC: clock has been set
            struct tm tmv = {};
            localtime_r(&t, &tmv);
            char buf[32];
            strftime(buf, sizeof(buf), "%Y-%m-%d %H:%M:%S", &tmv);
            printf("# time synced: %s (Dhaka)\n", buf);
            return;
        }
        vTaskDelay(pdMS_TO_TICKS(2000));
    }
    halt("Wi-Fi/SNTP failed: check SSID, password, 2.4 GHz network, internet access");
}

// ---------------------------------------------------------------- I2C helpers
// INA226: big-endian on the wire.
static esp_err_t ina_write16(i2c_master_dev_handle_t dev, uint8_t reg, uint16_t val) {
    uint8_t buf[3] = {reg, (uint8_t)(val >> 8), (uint8_t)(val & 0xFF)};
    return i2c_master_transmit(dev, buf, 3, 100);
}
static esp_err_t ina_read16(i2c_master_dev_handle_t dev, uint8_t reg, uint16_t *val) {
    uint8_t buf[2] = {0, 0};
    esp_err_t err = i2c_master_transmit_receive(dev, &reg, 1, buf, 2, 100);
    if (err == ESP_OK) *val = ((uint16_t)buf[0] << 8) | buf[1];
    return err;
}
// VEML7700: little-endian (low byte first).
static esp_err_t veml_write16(i2c_master_dev_handle_t dev, uint8_t reg, uint16_t val) {
    uint8_t buf[3] = {reg, (uint8_t)(val & 0xFF), (uint8_t)(val >> 8)};
    return i2c_master_transmit(dev, buf, 3, 100);
}
static esp_err_t veml_read16(i2c_master_dev_handle_t dev, uint8_t reg, uint16_t *val) {
    uint8_t buf[2] = {0, 0};
    esp_err_t err = i2c_master_transmit_receive(dev, &reg, 1, buf, 2, 100);
    if (err == ESP_OK) *val = ((uint16_t)buf[1] << 8) | buf[0];
    return err;
}

// Classify an I2C result: timeout, NACK/transaction failure (ESP_FAIL), or other.
// Remembers the most recent "other" error code so it can be reported.
static void count_err(esp_err_t e, int &to, int &nack, int &oth, esp_err_t &last_oth) {
    if (e == ESP_OK) return;
    if (e == ESP_ERR_TIMEOUT) {
        to++;
    } else if (e == ESP_FAIL) {
        nack++;
    } else {
        oth++;
        last_oth = e;
    }
}

// ---------------------------------------------------------------- main task
static void live_task(void *) {
    vTaskDelay(pdMS_TO_TICKS(2000));
    printf("# === SmallTCN 24-hour live node v2 (UDP logging) ===\n");

    init_wifi_and_time();
    init_udp_logger();
    esp_reset_reason_t rr = esp_reset_reason();
    emitf("# reset reason: %s, code %d", reset_reason_name(rr), (int)rr);
    emitf("# boot: clock synced, logging started (min valid samples %d)", MIN_VALID_SAMPLES);

    // ---- 1. I2C ----
    i2c_master_bus_config_t bus_cfg = {};
    bus_cfg.clk_source = I2C_CLK_SRC_DEFAULT;
    bus_cfg.i2c_port = I2C_NUM_0;
    bus_cfg.scl_io_num = (gpio_num_t)SCL;
    bus_cfg.sda_io_num = (gpio_num_t)SDA;
    bus_cfg.glitch_ignore_cnt = 7;
    bus_cfg.flags.enable_internal_pullup = true;
    i2c_master_bus_handle_t bus_handle;
    if (i2c_new_master_bus(&bus_cfg, &bus_handle) != ESP_OK) halt("i2c_new_master_bus failed");

    emitf("# I2C probe: INA226 (0x40) %s, VEML7700 (0x10) %s",
          i2c_master_probe(bus_handle, 0x40, 100) == ESP_OK ? "FOUND" : "NOT FOUND",
          i2c_master_probe(bus_handle, 0x10, 100) == ESP_OK ? "FOUND" : "NOT FOUND");

    i2c_device_config_t dev_cfg = {};
    dev_cfg.dev_addr_length = I2C_ADDR_BIT_LEN_7;
    dev_cfg.scl_speed_hz = 100000;

    i2c_master_dev_handle_t ina226, veml7700;
    dev_cfg.device_address = 0x40;
    if (i2c_master_bus_add_device(bus_handle, &dev_cfg, &ina226) != ESP_OK) halt("add INA226 failed");
    dev_cfg.device_address = 0x10;
    if (i2c_master_bus_add_device(bus_handle, &dev_cfg, &veml7700) != ESP_OK) halt("add VEML7700 failed");

    // INA226: 16x averaging (0x4527), calibration 5120 (10 uA/LSB, 0.1 ohm shunt).
    esp_err_t e1 = ina_write16(ina226, 0x00, 0x4527);
    esp_err_t e2 = ina_write16(ina226, 0x05, 5120);
    // VEML7700: gain 1/8, 25 ms integration, power on (1.8432 lux/count).
    esp_err_t e3 = veml_write16(veml7700, 0x00, 0x1300);
    emitf("# sensor config: INA226 %s/%s, VEML7700 %s",
          esp_err_to_name(e1), esp_err_to_name(e2), esp_err_to_name(e3));
    if (e1 != ESP_OK || e2 != ESP_OK) halt("INA226 configuration failed");

    // ---- 2. Model ----
    const tflite::Model *model = tflite::GetModel(g_model_data);
    if (model->version() != 3) halt("model schema version mismatch");

    static tflite::MicroMutableOpResolver<24> resolver;
    resolver.AddConv2D();
    resolver.AddFullyConnected();
    resolver.AddAdd();
    resolver.AddSub();
    resolver.AddMul();
    resolver.AddReshape();
    resolver.AddPad();
    resolver.AddPadV2();
    resolver.AddStridedSlice();
    resolver.AddSlice();
    resolver.AddExpandDims();
    resolver.AddSqueeze();
    resolver.AddTranspose();
    resolver.AddConcatenation();
    resolver.AddRelu();
    resolver.AddQuantize();
    resolver.AddDequantize();
    resolver.AddMean();

    static tflite::MicroInterpreter static_interpreter(
        model, resolver, tensor_arena, kTensorArenaSize,
        nullptr, nullptr, /*preserve_all_tensors=*/true);

    if (static_interpreter.AllocateTensors() != kTfLiteOk) halt("AllocateTensors() failed");

    TfLiteTensor *input = static_interpreter.input(0);
    TfLiteTensor *output = static_interpreter.output(0);
    if (input->type != kTfLiteInt8 || input->bytes != (size_t)(CONTEXT_LEN * N_CH))
        halt("unexpected input tensor type/size");
    if (output->type != kTfLiteInt8 || output->bytes < (size_t)FORECAST_LEN)
        halt("unexpected output tensor type/size");

    const float in_scale = input->params.scale;
    const int in_zero = input->params.zero_point;
    const float out_scale = output->params.scale;
    const int out_zero = output->params.zero_point;
    emitf("# arena used %u of %d bytes, free heap %u (min %u)",
          (unsigned)static_interpreter.arena_used_bytes(), kTensorArenaSize,
          (unsigned)esp_get_free_heap_size(), (unsigned)esp_get_minimum_free_heap_size());

    // ---- 3. Record loop, aligned to wall-clock 5-minute boundaries ----
    int buf_idx = 0;
    int samples_collected = 0;
    time_t prev_record_t = 0;       // end time of the previous valid record
    uint32_t rec_count = 0;

    time_t window_end = (time(NULL) / RECORD_SECONDS + 1) * RECORD_SECONDS;
    emitf("# aligning: first (partial, discarded) window ends in %ld s",
          (long)(window_end - time(NULL)));
    emit_line("timestamp,mean_v,mean_i_mA,mean_lux,energy_wh,n_ok,"
              "f05,f10,f15,f20,f25,f30,f35,f40,f45,f50,f55,f60,f65,f70,f75,f80,f85,f90,"
              "i_to,i_nack,i_oth,v_to,v_nack,v_oth");

    TickType_t last_wake = xTaskGetTickCount();

    while (1) {
        // ---- A. 1 Hz sampling until the window ends ----
        float sum_v = 0, sum_i = 0, sum_p = 0, sum_lux = 0;
        int n_ok = 0, n_lux = 0;
        int i_to = 0, i_nack = 0, i_oth = 0;     // INA226 error counts this record
        int v_to = 0, v_nack = 0, v_oth = 0;     // VEML7700 error counts this record
        esp_err_t last_oth = ESP_OK;

        while (time(NULL) < window_end) {
            uint16_t bv = 0, ci = 0, lx = 0;
            esp_err_t rv = ina_read16(ina226, 0x02, &bv);
            esp_err_t ri = ina_read16(ina226, 0x04, &ci);
            esp_err_t rl = veml_read16(veml7700, 0x04, &lx);
            count_err(rv, i_to, i_nack, i_oth, last_oth);
            count_err(ri, i_to, i_nack, i_oth, last_oth);
            count_err(rl, v_to, v_nack, v_oth, last_oth);

            if (rv == ESP_OK && ri == ESP_OK) {
                float v = bv * 0.00125f;                  // 1.25 mV/LSB
                float i_mA = (int16_t)ci * 0.01f;         // 10 uA/LSB
                sum_v += v;
                sum_i += i_mA;
                sum_p += fmaxf(0.0f, v * i_mA / 1000.0f); // per-sample power, W
                n_ok++;
            }
            if (rl == ESP_OK) {
                sum_lux += lx * 1.8432f;
                n_lux++;
            }
            vTaskDelayUntil(&last_wake, pdMS_TO_TICKS(1000));
        }

        time_t rec_t = window_end;
        window_end += RECORD_SECONDS;
        time_t now_t = time(NULL);
        if (now_t >= window_end) {   // clock jumped or we fell far behind: re-align
            window_end = (now_t / RECORD_SECONDS + 1) * RECORD_SECONDS;
        }

        float mean_v = n_ok ? sum_v / n_ok : 0.0f;
        float mean_i = n_ok ? sum_i / n_ok : 0.0f;
        float mean_p = n_ok ? sum_p / n_ok : 0.0f;
        float mean_lux = n_lux ? sum_lux / n_lux : 0.0f;
        float gen_Wh = mean_p * (RECORD_SECONDS / 3600.0f);
        float gen_norm = (gen_Wh / PANEL_KWP - NORM_MEAN) / NORM_STD;

        bool valid = (n_ok >= MIN_VALID_SAMPLES);
        bool contiguous = (prev_record_t != 0) && (rec_t - prev_record_t == RECORD_SECONDS);
        if (!valid || !contiguous) {     // never form a window across a gap
            samples_collected = 0;
            buf_idx = 0;
        }
        prev_record_t = valid ? rec_t : 0;

        struct tm ti = {};
        localtime_r(&rec_t, &ti);
        char ts[24];
        strftime(ts, sizeof(ts), "%Y-%m-%d %H:%M:%S", &ti);

        if (valid) {
            float hour = ti.tm_hour + ti.tm_min / 60.0f;
            float hour_rad = (hour / 24.0f) * 2.0f * (float)M_PI;
            int doy = ti.tm_yday + 1;
            // CHECK: must match _doy_sin_cos() in solar_data_pipeline.py (365 vs 365.25).
            float doy_rad = ((float)doy / 365.25f) * 2.0f * (float)M_PI;

            ring_buffer[buf_idx][0] = gen_norm;
            ring_buffer[buf_idx][1] = sinf(hour_rad);
            ring_buffer[buf_idx][2] = cosf(hour_rad);
            ring_buffer[buf_idx][3] = sinf(doy_rad);
            ring_buffer[buf_idx][4] = cosf(doy_rad);
            buf_idx = (buf_idx + 1) % CONTEXT_LEN;
            if (samples_collected < CONTEXT_LEN) samples_collected++;
        }

        // ---- Build the CSV row ----
        char row[600];
        int n = snprintf(row, sizeof(row), "%s,%.3f,%.2f,%.0f,%.5f,%d",
                         ts, mean_v, mean_i, mean_lux, gen_Wh, n_ok);

        // ---- D. Inference (only with a full, gap-free window) ----
        bool forecast_done = false;
        if (valid && samples_collected == CONTEXT_LEN) {
            for (int i = 0; i < CONTEXT_LEN; i++) {
                int idx = (buf_idx + i) % CONTEXT_LEN;   // oldest -> newest
                for (int c = 0; c < N_CH; c++) {
                    int q = (int)roundf(ring_buffer[idx][c] / in_scale) + in_zero;
                    if (q > 127) q = 127;
                    else if (q < -128) q = -128;
                    input->data.int8[i * N_CH + c] = (int8_t)q;
                }
            }
            if (static_interpreter.Invoke() == kTfLiteOk) {
                for (int h = 0; h < FORECAST_LEN && n < (int)sizeof(row) - 16; h++) {
                    float y_norm = ((int)output->data.int8[h] - out_zero) * out_scale;
                    float y_Wh = (y_norm * NORM_STD + NORM_MEAN) * PANEL_KWP;
                    if (y_Wh < 0) y_Wh = 0;
                    n += snprintf(row + n, sizeof(row) - n, ",%.5f", y_Wh);
                }
            } else {
                // keep the column count constant: one marker, then blanks
                n += snprintf(row + n, sizeof(row) - n, ",INVOKE_FAILED");
                for (int h = 1; h < FORECAST_LEN && n < (int)sizeof(row) - 4; h++) {
                    n += snprintf(row + n, sizeof(row) - n, ",");
                }
            }
            forecast_done = true;
        }
        if (!forecast_done) {                 // warm-up / gap: blank forecast fields
            for (int h = 0; h < FORECAST_LEN && n < (int)sizeof(row) - 4; h++) {
                n += snprintf(row + n, sizeof(row) - n, ",");
            }
        }
        // I2C error counts for this record
        snprintf(row + n, sizeof(row) - n, ",%d,%d,%d,%d,%d,%d",
                 i_to, i_nack, i_oth, v_to, v_nack, v_oth);
        emit_line(row);

        if (last_oth != ESP_OK) emitf("# %s i2c other-error code: %s", ts, esp_err_to_name(last_oth));
        if (!valid) emitf("# record %s skipped for the model (n_ok=%d < %d)", ts, n_ok, MIN_VALID_SAMPLES);
        rec_count++;
        if (rec_count % 12 == 0) {
            emitf("# heap free %u, min %u", (unsigned)esp_get_free_heap_size(),
                  (unsigned)esp_get_minimum_free_heap_size());
        }
    }
}

extern "C" void app_main(void) {
    xTaskCreate(live_task, "live", 16 * 1024, nullptr, 5, nullptr);
}
