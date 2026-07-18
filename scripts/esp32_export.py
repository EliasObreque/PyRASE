#!/usr/bin/env python3
"""
Convert ESP32 ANN weight dumps (.txt) into Arduino-compatible C sources.

Discovers seed dumps under results/optimization/<data>/<state>/config_<config>/
and writes W_*.c weight files plus nets.c / nets.h into esp32code/main/src/.
Creates mlp.h only if it is missing. Never touches mlp.c or main.ino.

Usage:
    python scripts/esp32_export.py --config 7 --data cubesat_6u_deploy_data_500_sample_50000
"""

import argparse
import glob
import os
import re
from datetime import datetime

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
OPT_BASE = os.path.join(ROOT, 'results', 'optimization')
SRC_DIR = os.path.join(ROOT, 'esp32code', 'main', 'src')

STATES = ['drag_f', 'drag_t', 'srp_f', 'srp_t']
N_SEEDS = 5

# Declared array shapes (row-major). output_data_* are ignored.
ARRAY_SHAPES = {
    'W0': (8, 3),
    'B0': (8,),
    'W1': (8, 8),
    'B1': (8,),
    'W2': (8, 8),
    'B2': (8,),
    'W3': (8, 8),
    'B3': (8,),
    'W4': (3, 8),
    'B4': (3,),
    'output_scale': (3,),
    'output_min': (3,),
}

FLOAT_RE = re.compile(
    r'[+-]?(?:(?:\d+\.\d*|\.\d+)(?:[eE][+-]?\d+)?|\d+(?:\.\d*)?[eE][+-]?\d+|\d+)'
)

MLP_H_CONTENT = """\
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
"""


def state_subdir(state):
    return 'drag' if state.startswith('drag') else 'srp'


def symbol_name(state, seed):
    return f'{state.upper()}_S{seed}'


def weight_path(state, seed):
    return os.path.join(SRC_DIR, state_subdir(state), f'W_{state}_s{seed}.c')


def shape_count(shape):
    n = 1
    for d in shape:
        n *= d
    return n


def format_c_float(value):
    """Format a float32-safe C float literal with required '.'/'e' and 'f' suffix."""
    token = f'{float(value):.9g}'
    if 'e' not in token.lower() and '.' not in token:
        token += '.0'
    return token + 'f'


def extract_brace_block(text, start_brace):
    """Return text between matching braces starting at start_brace index."""
    depth = 0
    for i in range(start_brace, len(text)):
        ch = text[i]
        if ch == '{':
            depth += 1
        elif ch == '}':
            depth -= 1
            if depth == 0:
                return text[start_brace + 1:i]
    raise ValueError('unbalanced braces in weight dump')


def parse_named_array(text, name):
    """Parse float NAME[...] = { ... }; into (declared_shape, values)."""
    pat = re.compile(
        rf'float\s+{re.escape(name)}\s*((?:\[[^\]]*\])+)\s*=\s*\{{',
        re.MULTILINE,
    )
    m = pat.search(text)
    if m is None:
        raise ValueError(f'missing array declaration for {name}')

    dims = tuple(int(d) for d in re.findall(r'\[(\d+)\]', m.group(1)))
    body = extract_brace_block(text, m.end() - 1)
    values = [float(tok) for tok in FLOAT_RE.findall(body)]
    return dims, values


def parse_esp32_txt(path, expected_state):
    """Load and validate one ESP32 dump; return dict of arrays."""
    with open(path, 'r', encoding='utf-8') as f:
        text = f.read()

    m_state = re.search(r'//\s*ANN Model for\s+(\S+)', text)
    if m_state is None:
        raise ValueError(f'{path}: missing "// ANN Model for <state>" header')
    ann_state = m_state.group(1)
    if ann_state != expected_state:
        raise ValueError(
            f'{path}: state mismatch: header has {ann_state!r}, '
            f'folder expects {expected_state!r}'
        )

    m_hl = re.search(r'Hidden layers:\s*(\d+)', text)
    m_nn = re.search(r'Neurons per hidden layer:\s*(\d+)', text)
    m_act = re.search(r'Activation function:\s*(\w+)', text)
    if m_hl is None or m_nn is None or m_act is None:
        raise ValueError(f'{path}: incomplete architecture header')
    n_hidden = int(m_hl.group(1))
    n_neurons = int(m_nn.group(1))
    activation = m_act.group(1).lower()
    if n_hidden != 4 or n_neurons != 8 or activation != 'tanh':
        raise ValueError(
            f'{path}: unsupported architecture '
            f'(hidden={n_hidden}, neurons={n_neurons}, act={activation}); '
            f'expected 4 / 8 / tanh'
        )

    arrays = {}
    for name, expected_shape in ARRAY_SHAPES.items():
        dims, values = parse_named_array(text, name)
        expected_n = shape_count(expected_shape)
        if dims != expected_shape:
            raise ValueError(
                f'{path}: {name} declared shape {dims} != expected {expected_shape}'
            )
        if len(values) != expected_n:
            raise ValueError(
                f'{path}: {name} has {len(values)} values, expected {expected_n}'
            )
        arrays[name] = values

    if len(arrays['output_scale']) != 3 or len(arrays['output_min']) != 3:
        raise ValueError(f'{path}: output_scale/output_min must each have 3 elements')

    return arrays


def find_dump_txt(seed_dir):
    """Return the single dump path, or None after printing an error."""
    prefer = sorted(glob.glob(os.path.join(seed_dir, '*esp32*.txt')))
    candidates = prefer if prefer else sorted(glob.glob(os.path.join(seed_dir, '*.txt')))
    if len(candidates) == 1:
        return candidates[0]
    print(
        f'ERROR: expected exactly one .txt dump in {seed_dir}, '
        f'found {len(candidates)}; skipping seed'
    )
    return None


def discover_seeds(config_dir):
    seeds = []
    for name in sorted(os.listdir(config_dir)):
        m = re.match(r'seed_(\d+)$', name)
        if m and os.path.isdir(os.path.join(config_dir, name)):
            seeds.append(int(m.group(1)))
    return seeds


def format_1d(values):
    return ', '.join(format_c_float(v) for v in values)


def format_2d(values, nrows, ncols):
    rows = []
    for r in range(nrows):
        row = values[r * ncols:(r + 1) * ncols]
        rows.append('{ ' + format_1d(row) + ' }')
    return ', '.join(rows)


def write_weight_c(path, state, seed, config_id, arrays):
    """Write one const MLPNet weight file."""
    sym = symbol_name(state, seed)
    stamp = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    lines = [
        f'/* W_{state}_s{seed}.c - generated by esp32_export.py; do not edit.',
        f' * source: {state} seed {seed} config {config_id} | generated {stamp} */',
        '#include "../mlp.h"',
        '',
        f'const MLPNet {sym} = {{',
        f'    .W0 = {{ {format_2d(arrays["W0"], 8, 3)} }},',
        f'    .B0 = {{ {format_1d(arrays["B0"])} }},',
        f'    .W1 = {{ {format_2d(arrays["W1"], 8, 8)} }},',
        f'    .B1 = {{ {format_1d(arrays["B1"])} }},',
        f'    .W2 = {{ {format_2d(arrays["W2"], 8, 8)} }},',
        f'    .B2 = {{ {format_1d(arrays["B2"])} }},',
        f'    .W3 = {{ {format_2d(arrays["W3"], 8, 8)} }},',
        f'    .B3 = {{ {format_1d(arrays["B3"])} }},',
        f'    .W4 = {{ {format_2d(arrays["W4"], 3, 8)} }},',
        f'    .B4 = {{ {format_1d(arrays["B4"])} }},',
        f'    .out_scale = {{ {format_1d(arrays["output_scale"])} }},',
        f'    .out_min = {{ {format_1d(arrays["output_min"])} }},',
        '};',
        '',
    ]
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w', encoding='utf-8', newline='\n') as f:
        f.write('\n'.join(lines))


def scan_present_nets():
    """Map state -> set of seed indices present as W_*.c under src/."""
    present = {s: set() for s in STATES}
    for state in STATES:
        folder = os.path.join(SRC_DIR, state_subdir(state))
        if not os.path.isdir(folder):
            continue
        for path in glob.glob(os.path.join(folder, f'W_{state}_s*.c')):
            m = re.search(rf'W_{re.escape(state)}_s(\d+)\.c$', os.path.basename(path))
            if not m:
                continue
            seed = int(m.group(1))
            if seed >= N_SEEDS:
                print(
                    f'WARNING: seed {seed} for {state} >= N_SEEDS ({N_SEEDS}); '
                    f'omitted from tables'
                )
                continue
            present[state].add(seed)
    return present


def write_nets_h():
    path = os.path.join(SRC_DIR, 'nets.h')
    content = """\
/* nets.h - generated by esp32_export.py; do not edit. */
#ifndef NETS_H
#define NETS_H
#include "mlp.h"
#ifdef __cplusplus
extern "C" {
#endif
extern const MLPNet *DRAG_F[N_SEEDS];
extern const MLPNet *DRAG_T[N_SEEDS];
extern const MLPNet *SRP_F[N_SEEDS];
extern const MLPNet *SRP_T[N_SEEDS];
#ifdef __cplusplus
}
#endif
#endif
"""
    with open(path, 'w', encoding='utf-8', newline='\n') as f:
        f.write(content)
    return path


def write_nets_c(present):
    path = os.path.join(SRC_DIR, 'nets.c')
    lines = [
        '/* nets.c - generated by esp32_export.py; do not edit. */',
        '#include "nets.h"',
        '',
    ]

    externs = []
    for state in STATES:
        for seed in sorted(present[state]):
            externs.append(f'extern const MLPNet {symbol_name(state, seed)};')
    if externs:
        lines.extend(externs)
        lines.append('')

    for state in STATES:
        entries = []
        for seed in range(N_SEEDS):
            if seed in present[state]:
                entries.append(f'&{symbol_name(state, seed)}')
            else:
                entries.append('NULL')
        name = state.upper()
        if name == 'SRP_F':
            lines.append(f'const MLPNet *{name}[N_SEEDS]  = {{ {", ".join(entries)} }};')
        else:
            lines.append(f'const MLPNet *{name}[N_SEEDS] = {{ {", ".join(entries)} }};')
    lines.append('')

    with open(path, 'w', encoding='utf-8', newline='\n') as f:
        f.write('\n'.join(lines))
    return path


def ensure_mlp_h():
    path = os.path.join(SRC_DIR, 'mlp.h')
    if os.path.isfile(path):
        return path, False
    os.makedirs(SRC_DIR, exist_ok=True)
    with open(path, 'w', encoding='utf-8', newline='\n') as f:
        f.write(MLP_H_CONTENT)
    return path, True


def convert_state(state, data, config_id):
    """Convert all valid seeds for one state. Returns list of converted seed indices."""
    config_dir = os.path.join(OPT_BASE, data, state, f'config_{config_id}')
    if not os.path.isdir(config_dir):
        print(f'WARNING: missing config directory: {config_dir}')
        return []

    converted = []
    for seed in discover_seeds(config_dir):
        seed_dir = os.path.join(config_dir, f'seed_{seed}')
        dump = find_dump_txt(seed_dir)
        if dump is None:
            continue
        try:
            arrays = parse_esp32_txt(dump, state)
        except ValueError as exc:
            print(f'ERROR: {exc}')
            raise SystemExit(1) from exc

        out_path = weight_path(state, seed)
        if seed >= N_SEEDS:
            print(
                f'WARNING: converting {state} seed {seed} to {out_path}, '
                f'but seed >= N_SEEDS ({N_SEEDS}) so it will not appear in nets tables'
            )
        write_weight_c(out_path, state, seed, config_id, arrays)
        print(f'Wrote {out_path}')
        converted.append(seed)
    return converted


def print_summary(converted, present):
    total = 0
    print('\n=== Export summary ===')
    for state in STATES:
        seeds = sorted(converted.get(state, []))
        nulls = [i for i in range(N_SEEDS) if i not in present[state]]
        n = len(present[state])
        total += n
        print(
            f'{state}: converted seeds {seeds if seeds else "[]"}; '
            f'table NULL slots {nulls if nulls else "[]"}; present={n}'
        )
    print(f'Total networks in tables: {total}')


def main():
    parser = argparse.ArgumentParser(
        description='Export ESP32 ANN weight dumps to Arduino C sources'
    )
    parser.add_argument('--config', type=int, required=True,
                        help='Configuration ID (e.g. 7)')
    parser.add_argument('--data', type=str, required=True,
                        help='Dataset folder name under results/optimization/')
    args = parser.parse_args()

    config_id = args.config
    data = args.data

    os.makedirs(os.path.join(SRC_DIR, 'drag'), exist_ok=True)
    os.makedirs(os.path.join(SRC_DIR, 'srp'), exist_ok=True)

    mlp_path, created = ensure_mlp_h()
    if created:
        print(f'Created {mlp_path}')
    else:
        print(f'Keeping existing {mlp_path}')

    converted = {}
    for state in STATES:
        converted[state] = convert_state(state, data, config_id)

    present = scan_present_nets()
    nets_h = write_nets_h()
    nets_c = write_nets_c(present)
    print(f'Wrote {nets_h}')
    print(f'Wrote {nets_c}')

    print_summary(converted, present)


if __name__ == '__main__':
    main()
