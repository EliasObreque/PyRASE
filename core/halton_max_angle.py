import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import qmc
from scipy.spatial import cKDTree


def halton_sphere(n_samples, seed=None):
    """
    Generate uniformly distributed points using Halton sequence from scipy.
    """
    sampler = qmc.Halton(d=2, scramble=True, seed=seed)
    sample = sampler.random(n=n_samples)

    u, v = sample[:, 0], sample[:, 1]
    theta = 2 * np.pi * u
    phi = np.arccos(2 * v - 1)

    x = -np.sin(phi) * np.cos(theta)
    y = -np.sin(phi) * np.sin(theta)
    z = -np.cos(phi)

    return np.column_stack([x, y, z])


def nn_angle_stats_deg(points):
    """Max, min and mean nearest-neighbor angular gap [deg] over all points on the unit sphere."""
    tree = cKDTree(points)
    dist, _ = tree.query(points, k=2)              # self (0) + nearest neighbor
    chord = dist[:, 1]                             # chordal distance to nearest neighbor
    ang = np.degrees(2.0 * np.arcsin(np.clip(chord / 2.0, 0.0, 1.0)))
    return ang.max(), ang.min(), ang.mean()


sample_sizes = np.arange(10000, 100001, 10000)
n_rep = 50

means_max = np.empty(len(sample_sizes))
stds_max = np.empty(len(sample_sizes))
means_min = np.empty(len(sample_sizes))
stds_min = np.empty(len(sample_sizes))
means_avg = np.empty(len(sample_sizes))
stds_avg = np.empty(len(sample_sizes))

print(f"{'N':>8} {'mean_max':>10} {'std_max':>9} {'mean_min':>10} {'std_min':>9} {'mean_avg':>10} {'std_avg':>9}")
for i, n in enumerate(sample_sizes):
    maxes = np.empty(n_rep)
    mins = np.empty(n_rep)
    avgs = np.empty(n_rep)
    for r in range(n_rep):
        pts = halton_sphere(int(n), seed=r)
        maxes[r], mins[r], avgs[r] = nn_angle_stats_deg(pts)
    means_max[i] = maxes.mean()
    stds_max[i] = maxes.std()
    means_min[i] = mins.mean()
    stds_min[i] = mins.std()
    means_avg[i] = avgs.mean()
    stds_avg[i] = avgs.std()
    print(f"{n:>8d} {means_max[i]:>10.4f} {stds_max[i]:>9.4f} {means_min[i]:>10.4f} {stds_min[i]:>9.4f} {means_avg[i]:>10.4f} {stds_avg[i]:>9.4f}")

fig, ax = plt.subplots(figsize=(8, 5))
ax.plot(sample_sizes, means_max, marker='o', color='tab:blue', label='mean max NN angle')
ax.fill_between(sample_sizes, means_max - stds_max, means_max + stds_max, color='tab:blue',
                alpha=0.25, label='max +/-1 std')
ax.plot(sample_sizes, means_avg, marker='^', color='tab:green', label='mean avg NN angle')
ax.fill_between(sample_sizes, means_avg - stds_avg, means_avg + stds_avg, color='tab:green',
                alpha=0.25, label='avg +/-1 std')
ax.plot(sample_sizes, means_min, marker='s', color='tab:red', label='mean min NN angle')
ax.fill_between(sample_sizes, means_min - stds_min, means_min + stds_min, color='tab:red',
                alpha=0.25, label='min +/-1 std')
ax.set_xlabel('Number of samples')
ax.set_ylabel('Nearest-neighbor angle [deg]')
ax.grid(True, alpha=0.3)
ax.legend()
plt.show()