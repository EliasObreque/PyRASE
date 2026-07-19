/* main.ino - ESP32 entry point. Runs the drag and SRP test suites once,
 * printing per-seed final state, mean/std, and us/step over Serial. */
#include <Arduino.h>
#include "src/drag.h"
#include "src/srp.h"
#include "src/statistic.h"
    
extern "C" unsigned long mlp_now_us(void) { return micros(); }

void setup() {
    Serial.begin(115200);
    delay(500);
    Serial.println("MLP surrogate propagation harness");
    run_statistic();
    run_drag();
    run_srp();
    Serial.println("\nDone.");
}

void loop() { }
