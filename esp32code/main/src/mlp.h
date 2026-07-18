/* mlp.h - fixed-architecture MLP surrogate for on-device inference.
 * Architecture (locked to config 7): input 3, output 3,
 * 4 hidden layers of 8 neurons, tanh hidden, linear output.
 * Output denormalization (MinMaxScaler inverse) applied inside mlp_forward.
 * Portable C99. Only dependency: <math.h> (tanhf). */
#ifndef MLP_H
#define MLP_H

#ifdef __cplusplus
extern "C" {
#endif

#define MLP_IN      3
#define MLP_OUT     3
#define MLP_HIDDEN  8
#define MLP_HLAYERS 4
#define N_SEEDS     5

typedef struct {
    float W0[MLP_HIDDEN][MLP_IN];
    float B0[MLP_HIDDEN];
    float W1[MLP_HIDDEN][MLP_HIDDEN];
    float B1[MLP_HIDDEN];
    float W2[MLP_HIDDEN][MLP_HIDDEN];
    float B2[MLP_HIDDEN];
    float W3[MLP_HIDDEN][MLP_HIDDEN];
    float B3[MLP_HIDDEN];
    float W4[MLP_OUT][MLP_HIDDEN];
    float B4[MLP_OUT];
    float out_scale[MLP_OUT];
    float out_min[MLP_OUT];
} MLPNet;

void mlp_forward(const MLPNet *net, const float in[MLP_IN], float out[MLP_OUT]);
void mlp_predict(const MLPNet *net, const float dir[MLP_IN], float out[MLP_OUT]);

#ifdef __cplusplus
}
#endif

#endif
