/* propagate.c - RK4 propagation manager.
 *
 * One cadence per test (no coupling, no multi-rate):
 *   ORBIT_FORCE     -> [r(3), v(3)],      dt = DT_ORBIT
 *   ATTITUDE_TORQUE -> [q(4), omega(3)],  dt = DT_ATTITUDE
 *
 * Each test propagates the 5 seeds independently and reports mean/std
 * over the seed trajectories' final states. Physical scaling (q_inf for
 * drag, P_SRP for srp, scale_matrix = I) is applied here, outside the net.
 *
 * Density comes from NRLMSISE-00 (gtd7d, SI). lat = lon = 0, matching the
 * host. ADVANCE_EPOCH selects whether the density epoch advances with time.
 *
 * Portable C99. Depends on <math.h>, <stdio.h>, and nrlmsise-00.h.
 */
#include <stdio.h>
#include <math.h>
#include "propagate.h"
#include "nrlmsise-00.h"

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

/* ---- run configuration ---- */
#define ADVANCE_EPOCH 1     /* 1: density epoch advances with t; 0: frozen (matches current host) */
#define BEST_SEED     0     /* index of best-performing seed (set from Python) */
#define RUN_ONLY_BEST 0     /* 0: run all seeds (default); 1: only BEST_SEED */
#define DT_ORBIT      1.0
#define DT_ATTITUDE   0.1
#ifndef DURATION_S
#define DURATION_S    600.0  /* set to the mission window you validate against */
#endif

/* ---- physics constants ---- */
#define MU_EARTH 3.986004418e14
#define R_EARTH  6378137.0
#define P_SRP    4.56e-6
#define ALT_FLOOR_KM 150.0  /* below this the perturbation is frozen (matches host) */

/* ---- 6U deploy spacecraft (from satellite_geometries.py) ---- */
static const double MASS_KG   = 12.0;
static const double I_DIAG[3] = {0.15093257, 0.14076834, 0.08971690}; /* kg m^2, about CoM */

/* ---- frozen epoch + space weather (2025-10-23T12:00:00, from get_sw_at_mjd) ---- */
#define EPOCH_DOY  296
#define EPOCH_SEC  43200.0
#define SW_F107    129.9
#define SW_F107A   149.9
#define SW_AP      5.0
static const double JD0 = 2460972.0;

typedef struct {
    const MLPNet *net;
    int is_srp;
    double alt_km;
} Ctx;

typedef void (*rhs_fn)(double t, const double *y, double *dy, const Ctx *c);

/* NRLMSISE-00 total mass density [kg/m^3]. lat=lon=0. */
static double air_density(double alt_km, double t)
{
    struct nrlmsise_input in;
    struct nrlmsise_flags fl;
    struct nrlmsise_output out;
    int i;
    double sec = EPOCH_SEC;
    int doy = EPOCH_DOY;

    for (i = 0; i < 24; i++) fl.switches[i] = 1;
    fl.switches[0] = 1;   /* SI output: d[5] in kg/m^3 */

#if ADVANCE_EPOCH
    {
        double tot = EPOCH_SEC + t;
        doy = EPOCH_DOY + (int)floor(tot / 86400.0);
        sec = fmod(tot, 86400.0);
        if (sec < 0.0) { sec += 86400.0; doy -= 1; }
    }
#endif

    in.year = 2025;
    in.doy = doy;
    in.sec = sec;
    in.alt = alt_km;
    in.g_lat = 0.0;
    in.g_long = 0.0;
    in.lst = fmod(sec / 3600.0, 24.0);
    in.f107A = SW_F107A;
    in.f107 = SW_F107;
    in.ap = SW_AP;
    in.ap_a = 0;

    gtd7d(&in, &fl, &out);
    return (out.d[5] > 0.0) ? out.d[5] : 0.0;
}

/* Low-precision Sun unit vector in ECI. */
static void sun_dir_eci(double jd, double s[3])
{
    double T = (jd - 2451545.0) / 36525.0;
    double L0 = fmod(280.46646 + 36000.76983 * T, 360.0);
    double M  = fmod(357.52911 + 35999.05029 * T, 360.0) * M_PI / 180.0;
    double C = (1.914602 - 0.004817 * T) * sin(M)
             + (0.019993 - 0.000101 * T) * sin(2 * M)
             + 0.000289 * sin(3 * M);
    double lon = fmod(L0 + C, 360.0) * M_PI / 180.0;
    double eps = (23.439291 - 0.0130042 * T) * M_PI / 180.0;
    double x = cos(lon), y = cos(eps) * sin(lon), z = sin(eps) * sin(lon);
    double n = sqrt(x*x + y*y + z*z);
    s[0] = x/n; s[1] = y/n; s[2] = z/n;
}

static void mat3_vec(const double R[3][3], const double v[3], double o[3])
{
    for (int i = 0; i < 3; i++)
        o[i] = R[i][0]*v[0] + R[i][1]*v[1] + R[i][2]*v[2];
}

static void quat_to_dcm(const double q[4], double C[3][3])
{
    double n = sqrt(q[0]*q[0]+q[1]*q[1]+q[2]*q[2]+q[3]*q[3]);
    double w=q[0]/n, x=q[1]/n, y=q[2]/n, z=q[3]/n;
    C[0][0]=1-2*(y*y+z*z); C[0][1]=2*(x*y+w*z);   C[0][2]=2*(x*z-w*y);
    C[1][0]=2*(x*y-w*z);   C[1][1]=1-2*(x*x+z*z); C[1][2]=2*(y*z+w*x);
    C[2][0]=2*(x*z+w*y);   C[2][1]=2*(y*z-w*x);   C[2][2]=1-2*(x*x+y*y);
}

static void quat_deriv(const double q[4], const double w[3], double dq[4])
{
    dq[0] = 0.5*(-q[1]*w[0] - q[2]*w[1] - q[3]*w[2]);
    dq[1] = 0.5*( q[0]*w[0] + q[2]*w[2] - q[3]*w[1]);
    dq[2] = 0.5*( q[0]*w[1] - q[1]*w[2] + q[3]*w[0]);
    dq[3] = 0.5*( q[0]*w[2] + q[1]*w[1] - q[2]*w[0]);
}

/* orbit force: y = [r(3), v(3)] */
static void rhs_orbit_force(double t, const double *y, double *dy, const Ctx *c)
{
    const double *r = y, *v = y + 3;
    double rmag = sqrt(r[0]*r[0]+r[1]*r[1]+r[2]*r[2]);
    double alt_km = (rmag - R_EARTH) / 1000.0;
    double a_pert[3] = {0,0,0};
    float fin[3], fout[3];
    int i;

    if (alt_km < ALT_FLOOR_KM) {
        for (i = 0; i < 6; i++) dy[i] = 0.0;
        return;
    }

    if (c->is_srp) {
        double s[3];
        sun_dir_eci(JD0 + t/86400.0, s);
        fin[0]=(float)s[0]; fin[1]=(float)s[1]; fin[2]=(float)s[2];
        mlp_predict(c->net, fin, fout);
        for (i=0;i<3;i++) a_pert[i] = P_SRP * fout[i] / MASS_KG;
    } else {
        double vb[3] = {-v[0], -v[1], -v[2]};
        double vmag = sqrt(vb[0]*vb[0]+vb[1]*vb[1]+vb[2]*vb[2]);
        double q_inf = 0.5 * air_density(alt_km, t) * vmag*vmag;
        fin[0]=(float)vb[0]; fin[1]=(float)vb[1]; fin[2]=(float)vb[2];
        mlp_predict(c->net, fin, fout);
        for (i=0;i<3;i++) a_pert[i] = q_inf * fout[i] / MASS_KG;
    }

    {
        double f2b = -MU_EARTH / (rmag*rmag*rmag);
        dy[0]=v[0]; dy[1]=v[1]; dy[2]=v[2];
        dy[3]=f2b*r[0]+a_pert[0];
        dy[4]=f2b*r[1]+a_pert[1];
        dy[5]=f2b*r[2]+a_pert[2];
    }
}

/* attitude torque on a prescribed circular orbit: y = [q(4), omega(3)] */
static void rhs_attitude_torque(double t, const double *y, double *dy, const Ctx *c)
{
    const double *q = y, *w = y + 4;
    double a = R_EARTH + c->alt_km*1000.0;
    double n_orb = sqrt(MU_EARTH/(a*a*a));
    double v_circ = sqrt(MU_EARTH/a);
    double th = n_orb*t;
    double v_eci[3] = {-v_circ*sin(th), v_circ*cos(th), 0.0};
    double C[3][3];
    double T[3] = {0,0,0};
    float din[3], dout[3];
    int i;

    quat_to_dcm(q, C);

    if (c->is_srp) {
        double s_eci[3], s_body[3];
        sun_dir_eci(JD0 + t/86400.0, s_eci);
        mat3_vec(C, s_eci, s_body);
        din[0]=(float)s_body[0]; din[1]=(float)s_body[1]; din[2]=(float)s_body[2];
        mlp_predict(c->net, din, dout);
        for (i=0;i<3;i++) T[i] = P_SRP * dout[i];
    } else {
        double vb_eci[3] = {-v_eci[0], -v_eci[1], -v_eci[2]};
        double vb[3];
        double q_inf;
        mat3_vec(C, vb_eci, vb);
        q_inf = 0.5 * air_density(c->alt_km, t) * v_circ*v_circ;
        din[0]=(float)vb[0]; din[1]=(float)vb[1]; din[2]=(float)vb[2];
        mlp_predict(c->net, din, dout);
        for (i=0;i<3;i++) T[i] = q_inf * dout[i];
    }

    {
        double Iw[3] = {I_DIAG[0]*w[0], I_DIAG[1]*w[1], I_DIAG[2]*w[2]};
        double wxIw[3] = {
            w[1]*Iw[2]-w[2]*Iw[1],
            w[2]*Iw[0]-w[0]*Iw[2],
            w[0]*Iw[1]-w[1]*Iw[0]
        };
        double dq[4];
        quat_deriv(q, w, dq);
        dy[0]=dq[0]; dy[1]=dq[1]; dy[2]=dq[2]; dy[3]=dq[3];
        dy[4]=(T[0]-wxIw[0])/I_DIAG[0];
        dy[5]=(T[1]-wxIw[1])/I_DIAG[1];
        dy[6]=(T[2]-wxIw[2])/I_DIAG[2];
    }
}

static void rk4_step(rhs_fn f, double t, double *y, int n, double dt,
                     const Ctx *c, int quat_len, int quat_off)
{
    double k1[13], k2[13], k3[13], k4[13], tmp[13];
    int i;
    f(t, y, k1, c);
    for (i=0;i<n;i++) tmp[i]=y[i]+0.5*dt*k1[i];
    f(t+0.5*dt, tmp, k2, c);
    for (i=0;i<n;i++) tmp[i]=y[i]+0.5*dt*k2[i];
    f(t+0.5*dt, tmp, k3, c);
    for (i=0;i<n;i++) tmp[i]=y[i]+dt*k3[i];
    f(t+dt, tmp, k4, c);
    for (i=0;i<n;i++) y[i]+=dt/6.0*(k1[i]+2*k2[i]+2*k3[i]+k4[i]);

    if (quat_len) {
        double nrm=0.0;
        for (i=0;i<quat_len;i++) nrm += y[quat_off+i]*y[quat_off+i];
        nrm = sqrt(nrm);
        for (i=0;i<quat_len;i++) y[quat_off+i] /= nrm;
    }
}

/* circular kepler state, inc=45 deg, raan=30 deg */
static void kepler_state(double alt_km, double y[6])
{
    double inc = 45.0*M_PI/180.0, raan = 30.0*M_PI/180.0;
    double cO=cos(raan), sO=sin(raan), ci=cos(inc), si=sin(inc);
    double a = R_EARTH + alt_km*1000.0;
    double r_pqw[3] = {a, 0, 0};
    double v_pqw[3] = {0, sqrt(MU_EARTH/a), 0};
    double R[3][3] = {
        { cO, -sO*ci,  sO*si},
        { sO,  cO*ci, -cO*si},
        { 0,   si,     ci}
    };
    mat3_vec(R, r_pqw, y);
    mat3_vec(R, v_pqw, y+3);
}

void run_test(const char *name, test_kind kind,
              const MLPNet *const nets[N_SEEDS], int is_srp, double alt_km)
{
    int n        = (kind == ORBIT_FORCE) ? 6 : 7;
    double dt    = (kind == ORBIT_FORCE) ? DT_ORBIT : DT_ATTITUDE;
    int quat_len = (kind == ORBIT_FORCE) ? 0 : 4;
    rhs_fn f     = (kind == ORBIT_FORCE) ? rhs_orbit_force : rhs_attitude_torque;
    long nsteps  = (long)(DURATION_S/dt + 0.5);

    int s0 = RUN_ONLY_BEST ? BEST_SEED : 0;
    int s1 = RUN_ONLY_BEST ? BEST_SEED + 1 : N_SEEDS;

    double y0[13];
    double finals[N_SEEDS][13];
    int ran[N_SEEDS];
    int nrun = 0;
    unsigned long t_us0, t_us1;
    int s, i;
    long k;

    if (kind == ORBIT_FORCE) {
        kepler_state(alt_km, y0);
    } else {
        for (i=0;i<7;i++) y0[i]=0.0;
        y0[0]=1.0;
    }

    t_us0 = mlp_now_us();
    for (s = s0; s < s1; s++) {
        double y[13];
        Ctx c;
        ran[s] = 0;
        if (nets[s] == 0) continue;    /* skip absent seed */
        for (i=0;i<n;i++) y[i]=y0[i];
        c.net = nets[s]; c.is_srp = is_srp; c.alt_km = alt_km;
        double t = 0.0;
        for (k=0;k<nsteps;k++) {
            rk4_step(f, t, y, n, dt, &c, quat_len, 0);
            t = (k+1)*dt;
        }
        for (i=0;i<n;i++) finals[s][i]=y[i];
        ran[s] = 1;
        nrun++;
    }
    t_us1 = mlp_now_us();

    printf("\n== %s @ %.0f km ==  seeds run: %d/%d  dt=%.2fs  steps=%ld\n",
           name, alt_km, nrun, N_SEEDS, dt, nsteps);
    if (nrun == 0) { printf("   no seeds present, skipped\n"); return; }
    {
        double per_step = (double)(t_us1 - t_us0) / (double)(nrun * nsteps);
        printf("   time/step: %.3f us\n", per_step);
    }

    for (s = s0; s < s1; s++) {
        if (!ran[s]) continue;
        printf("   seed %d final:", s);
        for (i=0;i<n;i++) printf(" % .8e", finals[s][i]);
        printf("\n");
    }

    {
        double mean[13]={0}, sd[13]={0};
        for (s=s0;s<s1;s++) if (ran[s]) for (i=0;i<n;i++) mean[i]+=finals[s][i];
        for (i=0;i<n;i++) mean[i]/=nrun;
        if (nrun>1) {
            for (s=s0;s<s1;s++) if (ran[s]) for (i=0;i<n;i++) {
                double d=finals[s][i]-mean[i]; sd[i]+=d*d;
            }
            for (i=0;i<n;i++) sd[i]=sqrt(sd[i]/(nrun-1));
        }
        printf("   mean:");
        for (i=0;i<n;i++) printf(" % .8e", mean[i]);
        printf("\n   std :");
        for (i=0;i<n;i++) printf(" % .3e", sd[i]);
        printf("\n");
    }
}
