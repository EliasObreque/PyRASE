/* drag.c - runs drag force (orbit) and drag torque (attitude) across altitudes. */
#include "drag.h"
#include "propagate.h"
#include "nets.h"

void run_drag(void)
{
    static const double alt[3] = {250.0, 350.0, 450.0};
    int i;
    for (i = 0; i < 3; i++)
        run_test("drag force", ORBIT_FORCE, DRAG_F, 0, alt[i]);
    for (i = 0; i < 3; i++)
        run_test("drag torque", ATTITUDE_TORQUE, DRAG_T, 0, alt[i]);
}
