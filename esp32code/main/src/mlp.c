/* mlp.c - inference for the fixed 4x8 tanh MLP. */
#include <math.h>
#include "mlp.h"

void mlp_forward(const MLPNet *net, const float in[MLP_IN], float out[MLP_OUT])
{
    float a[MLP_HIDDEN];
    float b[MLP_HIDDEN];
    int i, j;

    for (i = 0; i < MLP_HIDDEN; i++) {
        float acc = net->B0[i];
        for (j = 0; j < MLP_IN; j++) acc += net->W0[i][j] * in[j];
        a[i] = tanhf(acc);
    }
    for (i = 0; i < MLP_HIDDEN; i++) {
        float acc = net->B1[i];
        for (j = 0; j < MLP_HIDDEN; j++) acc += net->W1[i][j] * a[j];
        b[i] = tanhf(acc);
    }
    for (i = 0; i < MLP_HIDDEN; i++) {
        float acc = net->B2[i];
        for (j = 0; j < MLP_HIDDEN; j++) acc += net->W2[i][j] * b[j];
        a[i] = tanhf(acc);
    }
    for (i = 0; i < MLP_HIDDEN; i++) {
        float acc = net->B3[i];
        for (j = 0; j < MLP_HIDDEN; j++) acc += net->W3[i][j] * a[j];
        b[i] = tanhf(acc);
    }
    for (i = 0; i < MLP_OUT; i++) {
        float acc = net->B4[i];
        for (j = 0; j < MLP_HIDDEN; j++) acc += net->W4[i][j] * b[j];
        out[i] = (acc - net->out_min[i]) / net->out_scale[i];
    }
}

void mlp_predict(const MLPNet *net, const float dir[MLP_IN], float out[MLP_OUT])
{
    float n = sqrtf(dir[0]*dir[0] + dir[1]*dir[1] + dir[2]*dir[2]);
    float u[MLP_IN];
    if (n < 1e-12f) { out[0]=out[1]=out[2]=0.0f; return; }
    u[0]=dir[0]/n; u[1]=dir[1]/n; u[2]=dir[2]/n;
    mlp_forward(net, u, out);
}
