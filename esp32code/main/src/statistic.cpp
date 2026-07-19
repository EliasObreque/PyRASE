/* statistic.c - measures single-inference latency of each network.
 * Runs before the propagation suites. No density, no RK4, no orbit:
 * only the cost of one mlp_predict call. Prints per-seed mean/std and
 * a per-perturbation global mean over its five seeds. */
#include <Arduino.h>
#include <math.h>
#include "statistic.h"
#include "nets.h"

/* Wall-clock time budget spent measuring each network. */
#define STAT_MS_PER_NET 1500UL

/* Sink for the output so the compiler cannot elide the inference. */
static volatile float g_sink = 0.0f;

/* Times one network for STAT_MS_PER_NET; returns mean and std in us. */
static void time_net(const MLPNet *net, double *mean_us, double *std_us)
{
    static const float dir[MLP_IN] = {1.0f, 0.0f, 0.0f};
    float out[MLP_OUT];
    double sum = 0.0, sum2 = 0.0;
    unsigned long n = 0;
    unsigned long t_end = millis() + STAT_MS_PER_NET;

    while (millis() < t_end) {
        unsigned long t0 = micros();
        mlp_predict(net, dir, out);
        unsigned long dt = micros() - t0;
        g_sink += out[0];
        sum += (double)dt;
        sum2 += (double)dt * (double)dt;
        n++;
    }

    if (n == 0) { *mean_us = 0.0; *std_us = 0.0; return; }
    double mean = sum / (double)n;
    double var = sum2 / (double)n - mean * mean;
    if (var < 0.0) var = 0.0;
    *mean_us = mean;
    *std_us = sqrt(var);
}

/* Times all five seeds of one perturbation, printing each and the global mean. */
static void time_channel(const char *name, const MLPNet *const nets[N_SEEDS])
{
    double mean_us, std_us;
    double mean_sum = 0.0;
    int s;

    Serial.print(name);
    Serial.println(":");
    for (s = 0; s < N_SEEDS; s++) {
        time_net(nets[s], &mean_us, &std_us);
        mean_sum += mean_us;
        Serial.print("  seed ");
        Serial.print(s);
        Serial.print(": mean ");
        Serial.print(mean_us, 2);
        Serial.print(" us, std ");
        Serial.print(std_us, 2);
        Serial.println(" us");
    }
    Serial.print("  GLOBAL mean over ");
    Serial.print(N_SEEDS);
    Serial.print(" seeds: ");
    Serial.print(mean_sum / (double)N_SEEDS, 2);
    Serial.println(" us");
}

void run_statistic(void)
{
    Serial.println("\nInference timing (single mlp_predict, no density/RK4)");
    time_channel("drag force", DRAG_F);
    time_channel("drag torque", DRAG_T);
    time_channel("srp force", SRP_F);
    time_channel("srp torque", SRP_T);
    Serial.print("(sink ");
    Serial.print((double)g_sink, 3);
    Serial.println(")");
}