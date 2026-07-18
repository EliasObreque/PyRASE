/* propagate.h - RK4 propagation manager for the on-device MLP surrogates.
 * Agnostic of perturbation: drivers pass a seed table and a test kind. */
#ifndef PROPAGATE_H
#define PROPAGATE_H

#include "mlp.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Monotonic microsecond counter hook. Arduino defines it as micros();
 * the host test defines it via clock(). */
extern unsigned long mlp_now_us(void);

typedef enum { ORBIT_FORCE, ATTITUDE_TORQUE } test_kind;

/* Propagate every non-NULL seed in nets[] and print, over Serial:
 * per-seed final state, mean/std over the seeds run, and us/step.
 * is_srp selects the physical scaling (0 = drag q_inf, 1 = P_SRP). */
void run_test(const char *name, test_kind kind,
              const MLPNet *const nets[N_SEEDS], int is_srp, double alt_km);

#ifdef __cplusplus
}
#endif

#endif
