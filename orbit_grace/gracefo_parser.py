"""
GRACE-FO Level-1B Parser
Reads GNV1B (orbit), SCA1B (attitude), ACT1B (accelerometer) files.
"""
import numpy as np
import matplotlib.pyplot as plt
from datetime import datetime, timedelta
from pathlib import Path


# GPS epoch for GRACE-FO: 2000-01-01 12:00:00 UTC
GPS_EPOCH = datetime(2000, 1, 1, 12, 0, 0)
R_EARTH = 6371.0e3  # m


def parse_l1b(filepath):
    """Parse a GRACE-FO Level-1B txt file. Skips YAML header, returns numpy array."""
    lines = []
    header_done = False
    with open(filepath, 'r') as f:
        for line in f:
            if header_done:
                stripped = line.strip()
                if stripped:
                    lines.append(stripped)
            elif '# End of YAML header' in line:
                header_done = True
    return lines


def gps_to_datetime(gps_secs):
    """Convert GRACE-FO GPS seconds to datetime array."""
    return np.array([GPS_EPOCH + timedelta(seconds=float(s)) for s in gps_secs])


def gps_to_hours(gps_secs):
    """Convert GPS seconds to hours since start of day."""
    t0 = gps_secs[0]
    return (gps_secs - t0) / 3600.0


def load_gnv1b(filepath):
    """Load GNV1B (navigation/orbit) data."""
    lines = parse_l1b(filepath)
    n = len(lines)
    data = {
        'gps_time': np.zeros(n),
        'x': np.zeros(n), 'y': np.zeros(n), 'z': np.zeros(n),
        'vx': np.zeros(n), 'vy': np.zeros(n), 'vz': np.zeros(n),
    }
    for i, line in enumerate(lines):
        cols = line.split()
        data['gps_time'][i] = float(cols[0])
        data['x'][i] = float(cols[3])
        data['y'][i] = float(cols[4])
        data['z'][i] = float(cols[5])
        data['vx'][i] = float(cols[9])
        data['vy'][i] = float(cols[10])
        data['vz'][i] = float(cols[11])

    data['r'] = np.sqrt(data['x']**2 + data['y']**2 + data['z']**2)
    data['alt_km'] = (data['r'] - R_EARTH) / 1e3
    data['v_mag'] = np.sqrt(data['vx']**2 + data['vy']**2 + data['vz']**2)
    data['hours'] = gps_to_hours(data['gps_time'])
    return data


def load_sca1b(filepath):
    """Load SCA1B (star camera attitude) data."""
    lines = parse_l1b(filepath)
    n = len(lines)
    data = {
        'gps_time': np.zeros(n),
        'q0': np.zeros(n), 'q1': np.zeros(n),
        'q2': np.zeros(n), 'q3': np.zeros(n),
    }
    for i, line in enumerate(lines):
        cols = line.split()
        data['gps_time'][i] = float(cols[0])
        data['q0'][i] = float(cols[3])  # cos(theta/2)
        data['q1'][i] = float(cols[4])  # i
        data['q2'][i] = float(cols[5])  # j
        data['q3'][i] = float(cols[6])  # k

    data['hours'] = gps_to_hours(data['gps_time'])
    return data


def load_act1b(filepath):
    """Load ACT1B (calibrated accelerometer) data."""
    lines = parse_l1b(filepath)
    n = len(lines)
    data = {
        'gps_time': np.zeros(n),
        'ax': np.zeros(n), 'ay': np.zeros(n), 'az': np.zeros(n),
    }
    for i, line in enumerate(lines):
        cols = line.split()
        data['gps_time'][i] = float(cols[0])
        data['ax'][i] = float(cols[2])  # lin_accl_x
        data['ay'][i] = float(cols[3])  # lin_accl_y
        data['az'][i] = float(cols[4])  # lin_accl_z

    data['a_mag'] = np.sqrt(data['ax']**2 + data['ay']**2 + data['az']**2)
    data['hours'] = gps_to_hours(data['gps_time'])
    return data


def plot_dashboard(gnv, sca, act, title="GRACE-FO C — 2023-03-01"):
    """Plot 4-panel dashboard of orbit, velocity, attitude, acceleration."""
    fig, axes = plt.subplots(4, 1, figsize=(14, 12), sharex=True)

    # 1. Altitude
    axes[0].plot(gnv['hours'], gnv['alt_km'], linewidth=0.5)
    axes[0].set_ylabel('Altitude (km)')
    axes[0].grid(True, alpha=0.3)

    # 2. Orbital velocity
    axes[1].plot(gnv['hours'], gnv['v_mag'], linewidth=0.5)
    axes[1].set_ylabel('Velocity (m/s)')
    axes[1].grid(True, alpha=0.3)

    # 3. Quaternions
    axes[2].plot(sca['hours'], sca['q0'], linewidth=0.4, label='q0')
    axes[2].plot(sca['hours'], sca['q1'], linewidth=0.4, label='q1')
    axes[2].plot(sca['hours'], sca['q2'], linewidth=0.4, label='q2')
    axes[2].plot(sca['hours'], sca['q3'], linewidth=0.4, label='q3')
    axes[2].set_ylabel('Quaternion (-)')
    axes[2].legend(loc='right', fontsize=8)
    axes[2].grid(True, alpha=0.3)

    # 4. Non-gravitational acceleration (body frame)
    axes[3].plot(act['hours'], act['ax'] * 1e6, linewidth=0.4, label='$a_x$')
    axes[3].plot(act['hours'], act['ay'] * 1e6, linewidth=0.4, label='$a_y$')
    axes[3].plot(act['hours'], act['az'] * 1e6, linewidth=0.4, label='$a_z$')
    axes[3].set_ylabel('Acceleration (μm/s²)')
    axes[3].set_xlabel('Hours since start of day')
    axes[3].legend(loc='right', fontsize=8)
    axes[3].grid(True, alpha=0.3)

    fig.suptitle(title, fontsize=14)
    fig.tight_layout()
    return fig


if __name__ == "__main__":
    import sys

    # Default paths — adjust to your local directory
    data_dir = Path("gracefo_1B_2023-03-01_RL04.ascii.noLRI") #Path(sys.argv[1]) if len(sys.argv) > 1 else Path(".")
    date_str = "2023-03-01"
    sat = "C"
    ver = "04"

    gnv_file = data_dir / f"GNV1B_{date_str}_{sat}_{ver}.txt"
    sca_file = data_dir / f"SCA1B_{date_str}_{sat}_{ver}.txt"
    act_file = data_dir / f"ACT1B_{date_str}_{sat}_{ver}.txt"

    print(f"Loading GNV1B: {gnv_file}")
    gnv = load_gnv1b(gnv_file)
    print(f"  Records: {len(gnv['gps_time'])}, Alt range: {gnv['alt_km'].min():.1f} - {gnv['alt_km'].max():.1f} km")

    print(f"Loading SCA1B: {sca_file}")
    sca = load_sca1b(sca_file)
    print(f"  Records: {len(sca['gps_time'])}")

    print(f"Loading ACT1B: {act_file}")
    act = load_act1b(act_file)
    print(f"  Records: {len(act['gps_time'])}, a_x range: {act['ax'].min():.3e} - {act['ax'].max():.3e} m/s²")

    fig = plot_dashboard(gnv, sca, act, title=f"GRACE-FO {sat} — {date_str}")
    fig.savefig(data_dir / f"gracefo_{sat}_{date_str}_dashboard.png", dpi=150, bbox_inches="tight")
    plt.show()
    print("Done.")
