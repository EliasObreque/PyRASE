/* srp.c - runs srp force (orbit) and srp torque (attitude) across altitudes. */
#include "srp.h"
#include "propagate.h"
#include "nets.h"

void run_srp(void)
{
    static const double alt[3] = {500.0, 1000.0, 1500.0};
    int i;
    for (i = 0; i < 3; i++)
        run_test("srp force", ORBIT_FORCE, SRP_F, 1, alt[i]);
    for (i = 0; i < 3; i++)
        run_test("srp torque", ATTITUDE_TORQUE, SRP_T, 1, alt[i]);
}
