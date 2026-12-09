#pragma once
// The trained model file, compiled into the firmware so it lives in flash.
//
// The assembly below copies the file's bytes into the program (.incbin) and
// starts them on a 16-byte boundary (.balign 16). binnet reads the weights
// straight from these bytes as 32-bit words, and the ESP32 can only read
// 32-bit words from flash at addresses that are multiples of 4. ESP-IDF's
// EMBED_FILES doesn't guarantee that, so we embed the file ourselves.
//
// MODEL_FILE (the path to the .bnn file) is set in main/CMakeLists.txt.
// Include this header from one .cpp file only.

#include <cstdint>

asm(".section .rodata.binnet_model, \"a\"\n"
    ".balign 16\n"
    ".global model_start\n"
    "model_start:\n"
    ".incbin \"" MODEL_FILE "\"\n"
    ".global model_end\n"
    "model_end:\n"
    ".previous\n");

// First byte of the model, and one past the last byte.
extern "C" const uint8_t model_start[];
extern "C" const uint8_t model_end[];
