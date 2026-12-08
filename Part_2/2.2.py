from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import signal

# ============================================================
# 1. SETTINGS
# ============================================================
ROOT = Path(__file__).resolve().parent
CSV = ROOT / 'MSD2026_Plant_Coefficients.csv'
OUT = ROOT / 'Q2_2_results'
OUT.mkdir(exist_ok=True)

data = pd.read_csv("MSD2026_Plant_Coefficients.csv")


fc_target = 500.0   # Hz; initial tuning reference, not achieved bandwidth
kp_factor = 4.2    # relative to the original lecture-based gain
fi = 102.0         # Hz, provisional value from Experiment 2
fd = 500.0         # Hz, selected in Experiment 3
ft = 1500.0        # Hz, replace with your actual Experiment 4 selection

# (centre frequency [Hz], zero damping, pole damping)
notch1 = (485.0, 0.04, 0.20)
notch2 = (2144.0, 0.02, 0.10)
use_notch1 = True
use_notch2 = True  # True to investigate the second notch

run_gain_sweep = True
# Relative to the CURRENT kp (not the initial lecture gain)
gain_factors = [1, 1.25, 1.5, 2, 3, 4, 5, 8, 10]

# ============================================================
# 2. LOAD PLANT AND FREQUENCY RESPONSE
# ============================================================
data = pd.read_csv("MSD2026_Plant_Coefficients.csv")
data = data.sort_values("s_power", ascending=False)
num = np.trim_zeros(data['numerator'].to_numpy(dtype=float), 'f')
den = data['denominator'].to_numpy(dtype=float)
if not len(num) or den[0] == 0:
    raise ValueError('Invalid plant numerator or denominator.')
num, den = num / den[0], den / den[0]
Td = float(data['input_delay_s'].iloc[0])
Ts = float(data['sample_time_s'].iloc[0])
if Ts != 0:
    raise ValueError('This script assumes a continuous-time plant (Ts = 0).')
P = signal.TransferFunction(num, den)
plant_poles = np.roots(den)
if np.any(np.abs(plant_poles.real) < 1e-8):
    raise ValueError('Plant has imaginary-axis poles; adapt Nyquist contour.')
P_rhp = int(np.sum(plant_poles.real > 0))

f = np.logspace(-1, 5, 50000)
w = 2 * np.pi * f
s = 1j * w

def plant_response(q):
    return np.polyval(num, q) / np.polyval(den, q) * np.exp(-Td * q)

H_total = plant_response(s)
plant_magnitude = abs(plant_response(1j * 2 * np.pi * fc_target))
kp_initial = 1 / (3 * plant_magnitude)
kp = kp_factor * kp_initial

# ============================================================
# 3. CORE CONTROLLER -- PID AND NOTCH FILTERS
# ============================================================
def notch_response(q, fn, zeta_z, zeta_p):
    if not (fn > 0 and 0 < zeta_z <= zeta_p):
        raise ValueError('Notch requires fn > 0 and 0 < zeta_z <= zeta_p.')
    wn = 2 * np.pi * fn
    return ((q**2 + 2*zeta_z*wn*q + wn**2) /
            (q**2 + 2*zeta_p*wn*q + wn**2))


def controller_response(q, gain, notches=()):
    wi, wd, wt = 2 * np.pi * np.array([fi, fd, ft])
    C = gain * (1 + wi/q) * (1 + q/wd) / (1 + q/wt)
    for params in notches:
        C = C * notch_response(q, *params)
    return C

active_notches = tuple(n for enabled, n in
                       [(use_notch1, notch1), (use_notch2, notch2)] if enabled)

# The main controller and every main plot use the selected notch filters.
C_PID = controller_response(s, kp)
C = controller_response(s, kp, active_notches)
L = H_total * C
T = L / (1 + L)
S = 1 / (1 + L)

# ============================================================
# 4. SHARED ANALYSIS FUNCTIONS
# ============================================================
def find_crossings(frequency, y, target=0, downward=False):
    """Interpolate crossings in log frequency, including exact grid hits."""
    y = np.asarray(y) - target
    if downward:
        ids = np.flatnonzero((y[:-1] > 0) & (y[1:] <= 0))
    else:
        ids = np.flatnonzero(((y[:-1] > 0) & (y[1:] <= 0)) |
                             ((y[:-1] < 0) & (y[1:] >= 0)))
    logf = np.log10(frequency)
    frac = -y[ids] / (y[ids+1] - y[ids])
    return 10**(logf[ids] + frac * (logf[ids+1] - logf[ids]))


def analyse(loop):
    """Sampled margins; conservative minimum signed margin over crossings."""
    mag = 20 * np.log10(np.abs(loop))
    phase = np.unwrap(np.angle(loop)) * 180 / np.pi
    gc = find_crossings(f, mag)
    gc_down = find_crossings(f, mag, downward=True)
    phase_at_gc = np.interp(np.log10(gc), np.log10(f), phase)
    # Signed distance in angle from the negative real axis, in [-180, 180).
    pm = (phase_at_gc + 360) % 360 - 180
    # All odd multiples of 180 degrees in the sampled phase range.
    k_min = int(np.ceil((phase.min() - 180) / 360))
    k_max = int(np.floor((phase.max() - 180) / 360))
    pc = np.sort(np.concatenate([find_crossings(f, phase, 180 + 360*k)
                                  for k in range(k_min, k_max+1)])) if k_max >= k_min else np.array([])
    gm = -np.interp(np.log10(pc), np.log10(f), mag)
    distance = np.abs(1 + loop)
    idx = np.argmin(distance)
    MM = distance[idx]
    Ms_db = -20*np.log10(MM)
    T_db = 20*np.log10(np.abs(loop/(1+loop)))
    # Integral action gives T(0)=1, so use -3 dB relative to DC.
    bw = find_crossings(f, T_db, -3, downward=True)
    GM = float(np.min(gm)) if gm.size else np.inf
    PM = float(np.min(pm)) if pm.size else np.nan
    return {'BW (Hz)': float(bw[0]) if bw.size else np.nan,
            'First crossover (Hz)': float(gc_down[0]) if gc_down.size else np.nan,
            'GM (dB)': GM, 'PM (deg)': PM, 'MM': MM,
            'Ms (dB)': Ms_db, 'Worst frequency (Hz)': f[idx],
            'GM pass': GM >= 6, 'PM pass': PM >= 30, 'MM pass': Ms_db <= 6,
            'Gain crossings': gc, 'PM values': pm,
            'Phase crossings': pc, 'GM values': gm}


def nyquist_check(gain, notches, n_arc=2000):
    """Numerical argument principle on clockwise RHP contour.
    Indent to the right of the integrator pole at zero; it is excluded.
    Returns closed-loop RHP zero count and numerical confidence flag.
    """
    eps = 2*np.pi*1e-6
    R = w[-1]
    ww = np.r_[np.geomspace(eps, w[0], 500, endpoint=False), w]
    negative = -1j*ww[::-1]
    indent = eps*np.exp(1j*np.linspace(-np.pi/2, np.pi/2, n_arc))
    positive = 1j*ww
    outer = R*np.exp(1j*np.linspace(np.pi/2, -np.pi/2, n_arc))
    contour = np.concatenate([negative, indent, positive, outer])
    F = 1 + plant_response(contour)*controller_response(contour, gain, notches)
    # Close contour explicitly. For clockwise orientation, winding = P - Z.
    F = np.r_[F, F[0]]
    delta = np.angle(F[1:] / F[:-1])
    winding = np.sum(delta)/(2*np.pi)
    Z = P_rhp - int(np.rint(winding))
    confident = (np.all(np.isfinite(F)) and np.min(np.abs(F)) > 1e-7
                 and np.max(np.abs(delta)) < np.pi/2
                 and abs(winding - np.rint(winding)) < 1e-5
                 and np.max(np.abs(F[-n_arc-1:-1] - 1)) < 0.1)
    return Z, bool(confident)


def evaluate(gain, notches, loop=None):
    if loop is None:
        loop = H_total * controller_response(s, gain, notches)
    m = analyse(loop)
    Z, checked = nyquist_check(gain, notches)
    m['RHP roots'] = Z
    m['Nyquist'] = 'PASS' if checked and Z == 0 else ('FAIL' if checked else 'CHECK')
    m['Overall'] = ('PASS' if m['GM pass'] and m['PM pass'] and m['MM pass']
                    and m['Nyquist'] == 'PASS' else 'FAIL')
    return m


def table_row(m):
    return {k: v for k, v in m.items() if not isinstance(v, np.ndarray)}

# ============================================================
# 5. CURRENT CONTROLLER AND BASELINE COMPARISON
# ============================================================
m = evaluate(kp, active_notches, L)
print('\nCURRENT CONTROLLER')
print(f'kp = {kp:.8f}, fi = {fi:g} Hz, fd = {fd:g} Hz, ft = {ft:g} Hz')
print(f'Active notches: {active_notches}')
print(f'Input delay = {Td:g} s; open-loop RHP plant poles = {P_rhp}')
print(f'Gain crossovers (Hz): {m["Gain crossings"]}')
print(f'Phase margins (deg): {m["PM values"]}')
for key, value in table_row(m).items():
    print(f'{key}: {value:.4f}' if isinstance(value, (float, np.floating)) else f'{key}: {value}')

cases = [('PID only', ()), ('PID + notch 1', (notch1,)),
         ('PID + both notches', (notch1, notch2))]
rows = []
for name, notches in cases:
    rows.append({'Controller': name, **table_row(evaluate(kp, notches))})
comparison = pd.DataFrame(rows)
print('\nNOTCH COMPARISON (same PID parameters)')
print(comparison.to_string(index=False, float_format=lambda x: f'{x:.3f}'))
comparison.to_csv(OUT/'Notch_comparison.csv', index=False)

# ============================================================
# 6. MAIN BODE, NYQUIST AND CLOSED-LOOP PLOTS
# ============================================================
fig, ax = plt.subplots(2, 1, figsize=(10, 7), sharex=True)
ax[0].semilogx(f, 20*np.log10(np.abs(L)), label='Selected controller')
ax[0].axhline(0, color='r', linestyle='--')
ax[0].set_ylabel('Magnitude [dB]')
ax[0].set_title('Open-loop Bode plot')
ax[1].semilogx(f, np.unwrap(np.angle(L))*180/np.pi)
ax[1].axhline(-180, color='r', linestyle='--')
ax[1].set_ylabel('Phase [deg]')
ax[1].set_xlabel('Frequency [Hz]')
for a in ax:
    a.set_xlim(0.1, 10000)
    a.grid(True, which='both')
for gc in m['Gain crossings']:
    for a in ax:
        a.axvline(gc, color='gray', linestyle=':', alpha=.6)
fig.tight_layout()
fig.savefig(OUT/'Bode_Open_Loop.png', dpi=300)

fig, ax = plt.subplots(1, 2, figsize=(12, 5))
for a in ax:
    a.plot(L.real, L.imag, label='Positive frequencies')
    a.plot(L.real, -L.imag, '--', label='Negative frequencies')
    a.plot(-1, 0, 'rx', label='Critical point')
    a.axhline(0, color='gray', linewidth=.6)
    a.axvline(0, color='gray', linewidth=.6)
    a.set_aspect('equal', adjustable='box')
    a.set_xlabel('Real'); a.set_ylabel('Imaginary'); a.grid(True)
closest = L[np.argmin(np.abs(1+L))]
ax[1].plot(closest.real, closest.imag, 'go', label='Closest sampled point')
ax[1].add_patch(plt.Circle((-1, 0), 10**(-6/20), fill=False,
                           color='red', linestyle=':', label='6 dB limit'))
ax[1].add_patch(plt.Circle((-1, 0), m['MM'], fill=False,
                           color='green', linestyle='--', label='Achieved MM'))
ax[1].set_xlim(-2.2, 0.7); ax[1].set_ylim(-1.5, 1.5)
ax[0].set_title('Nyquist frequency branches')
ax[1].set_title('Critical-point zoom')
ax[0].legend(); ax[1].legend(fontsize=8)
fig.tight_layout()
fig.savefig(OUT/'Nyquist_Q2_2.png', dpi=300)

fig, ax = plt.subplots(3, 1, figsize=(10, 9), sharex=True)
for name, notches in cases:
    loop = H_total*controller_response(s, kp, notches)
    ax[0].semilogx(f, 20*np.log10(np.abs(loop)), label=name)
    ax[1].semilogx(f, 20*np.log10(np.abs(loop/(1+loop))), label=name)
    ax[2].semilogx(f, -20*np.log10(np.abs(1+loop)), label=name)
for a, title, level in zip(ax, ['Open-loop magnitude', 'Closed-loop magnitude',
                              'Sensitivity function'], [0, -3, 6]):
    a.set_title(title); a.set_ylabel('Magnitude [dB]')
    a.axhline(level, color='r', linestyle='--')
    a.set_xlim(.1, 10000); a.grid(True, which='both'); a.legend()
ax[2].set_xlabel('Frequency [Hz]')
fig.tight_layout()
fig.savefig(OUT/'Notch_comparison.png', dpi=300)

# ============================================================
# 7. OPTIONAL EXPERIMENT 6A -- GAIN WITH ACTIVE NOTCHES
# ============================================================
if run_gain_sweep:
    rows = []
    fig, ax = plt.subplots(figsize=(10, 6))
    for factor in gain_factors:
        gain = kp*factor
        loop = L*factor
        metrics = evaluate(gain, active_notches, loop)
        rows.append({'Factor': factor, 'kp': gain, **table_row(metrics)})
        ax.semilogx(f, 20*np.log10(np.abs(loop/(1+loop))),
                    label=f'kp={gain:.4f} ({metrics["Overall"]})')
    results = pd.DataFrame(rows)
    print('\nEXPERIMENT 6A: GAIN WITH ACTIVE NOTCHES')
    print(results.to_string(index=False, float_format=lambda x: f'{x:.3f}'))
    results.to_csv(OUT/'Experiment_6A.csv', index=False)
    valid = results[results['Overall'] == 'PASS'].dropna(subset=['BW (Hz)'])
    if not valid.empty:
        best = valid.loc[valid['BW (Hz)'].idxmax()]
        print('\nBEST TESTED DESIGN (not automatically applied)')
        print(best.to_string())
        print(f'New kp_factor to use in section 1: {kp_factor*best["Factor"]:.8f}')
    else:
        print('\nNo tested gain meets all numerical checks.')
    ax.axhline(-3, color='r', linestyle='--')
    ax.set(xlim=(.1, 10000), xlabel='Frequency [Hz]', ylabel='Magnitude [dB]',
           title='Experiment 6A: gain optimisation with notches')
    ax.grid(True, which='both'); ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT/'Experiment_6A_Gain_Notch.png', dpi=300)

print(f'\nSaved plots and tables to {OUT}')
print('Numerical checks use a finite grid; refine near active limits before final reporting.')
plt.show()
