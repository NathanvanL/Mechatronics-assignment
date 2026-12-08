from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# ============================================================
# 1. SETTINGS -- change parameters here
# ============================================================

ROOT = Path(__file__).resolve().parent
CSV = ROOT / "MSD2026_Plant_Coefficients.csv"
OUT = ROOT / "Integrator_Lead_results"

# ============================================================
# 1. OPTIMISED CONTROLLER SETTINGS
# ============================================================

fc_target = 485.0

# Lead filter
fz = 26.0
fp = 12000.0

# Enable notch filters
use_notch = True

# First notch filter
notch = (498.0, 0.115, 3.78)

# Second notch filter
notch2 = (2118.0, 0.024, 0.112)

use_notch2 = True

# Crossover frequency sweep
run_sweep = True

fc_values = [
    400, 425, 450, 460, 470,
    475, 480, 485, 487, 490, 500
]

# ============================================================
# 2. PLANT -- exact continuous-time delay
# ============================================================
data = pd.read_csv(CSV).sort_values("s_power", ascending=False)
num = np.trim_zeros(data["numerator"].to_numpy(float), "f")
den = data["denominator"].to_numpy(float)
num, den = num / den[0], den / den[0]
Td = float(data["input_delay_s"].iloc[0])
Ts = float(data["sample_time_s"].iloc[0])
if Ts != 0:
    raise ValueError("This script requires a continuous-time plant (Ts = 0).")
if not (0 < fz < fp and fc_target > 0):
    raise ValueError("Require 0 < fz < fp and a positive crossover target.")
plant_poles = np.roots(den)
if np.any(np.abs(plant_poles.real) < 1e-8):
    raise ValueError("Plant has imaginary-axis poles; adapt Nyquist contour.")
P_rhp = int(np.sum(plant_poles.real > 0))

def plant(s):
    return np.polyval(num, s) / np.polyval(den, s) * np.exp(-Td*s)

f = np.geomspace(0.01, 100000, 100000)
s = 2j*np.pi*f
H = plant(s)

# ============================================================
# 3. CONTROLLER -- pure integrator, lead, optional notch
# ============================================================
# ============================================================
# NOTCH FILTERS
# ============================================================

def single_notch(s, parameters):

    fn, zz, zp = parameters

    wn = 2 * np.pi * fn

    q = s / wn

    return (
        q**2 + 2 * zz * q + 1
    ) / (
        q**2 + 2 * zp * q + 1
    )


def notch_filter(s):

    # First notch filter
    N1 = single_notch(s, notch)

    # Optional second notch filter
    if use_notch2:
        N2 = single_notch(s, notch2)
    else:
        N2 = 1.0

    return N1 * N2

def controller(s, Ki, with_notch):
    integrator = Ki / s
    lead = (1 + s/(2*np.pi*fz)) / (1 + s/(2*np.pi*fp))
    return integrator * lead * (notch_filter(s) if with_notch else 1)

def gain_for_target(fc, with_notch):
    # Enforce |P(j*wc) C(j*wc)| = 1 at the requested frequency.
    # This alone does NOT guarantee a first downward crossover or stability.
    sc = 2j*np.pi*fc
    return 1 / abs(plant(sc)*controller(sc, 1.0, with_notch))

# ============================================================
# 4. ANALYSIS -- GM, PM, modulus margin and both bandwidths
# ============================================================
def crossings(y, level=0, downward=False):
    a = y[:-1] - level
    b = y[1:] - level
    mask = (a > 0) & (b <= 0)
    if not downward:
        mask |= (a < 0) & (b >= 0)
    i = np.flatnonzero(mask)
    return np.exp(np.log(f[i]) + a[i]/(a[i]-b[i])*np.log(f[i+1]/f[i]))

def db(x):
    return 20*np.log10(np.maximum(np.abs(x), 1e-300))

def nyquist_count(Ki, with_notch, low_hz=1e-6, high_hz=1e5, n=50000):
    # Clockwise RHP contour, excluding the integrator pole by a right indent.
    # Winding of 1+L is P-Z. Use the exact delay, not a Pade approximation.
    eps, R = 2*np.pi*np.array([low_hz, high_hz])
    w = np.geomspace(eps, R, n)
    indent = eps*np.exp(1j*np.linspace(-np.pi/2, np.pi/2, 1000))
    outer = R*np.exp(1j*np.linspace(np.pi/2, -np.pi/2, 1000))
    contour = np.r_[-1j*w[::-1], indent, 1j*w, outer]
    F = 1 + plant(contour)*controller(contour, Ki, with_notch)
    F = np.r_[F, F[0]]
    delta = np.angle(F[1:]/F[:-1])
    winding = np.sum(delta)/(2*np.pi)
    Z = P_rhp - int(np.rint(winding))
    resolved = (np.all(np.isfinite(F)) and np.min(abs(F)) > 1e-7
                and np.max(abs(delta)) < np.pi/2
                and abs(winding - np.rint(winding)) < 1e-5
                and np.max(abs(F[-1001:-1]-1)) < 0.1)
    return Z, resolved

def evaluate(fc, with_notch, verify=False):
    Ki = gain_for_target(fc, with_notch)
    L = H*controller(s, Ki, with_notch)
    T, S = L/(1+L), 1/(1+L)
    mag = db(L)
    phase = np.unwrap(np.angle(L))*180/np.pi
    gc = crossings(mag)
    gc_down = crossings(mag, downward=True)
    phase_gc = np.interp(np.log(gc), np.log(f), phase)
    # Conservative minimum signed PM at all gain crossings.
    pms = (phase_gc + 360) % 360 - 180
    # Evaluate all odd multiples of 180 degrees for gain margins.
    k0 = int(np.ceil((phase.min()-180)/360))
    k1 = int(np.floor((phase.max()-180)/360))
    gms = []
    for k in range(k0, k1+1):
        pc = crossings(phase, 180+360*k)
        gms.extend(-np.interp(np.log(pc), np.log(f), mag))
    GM = min(gms, default=np.inf)
    PM = min(pms, default=np.nan)
    distance = abs(1+L)
    MM = distance.min()
    Ms_db = -20*np.log10(MM)
    bw = crossings(db(T), -3, downward=True)
    fc_actual = gc_down[0] if len(gc_down) else np.nan
    bw_actual = bw[0] if len(bw) else np.nan
    Z, resolved = nyquist_count(Ki, with_notch)
    if verify:
        Z2, resolved2 = nyquist_count(Ki, with_notch, 1e-7, 2e5, 100000)
        resolved = resolved and resolved2 and Z == Z2
    stable = resolved and Z == 0
    passes = stable and GM >= 6 and PM >= 30 and Ms_db <= 6
    result = {"Target (Hz)": fc, "Ki": Ki, "Crossover (Hz)": fc_actual,
              "BW -3dB (Hz)": bw_actual, "GM (dB)": GM, "PM (deg)": PM,
              "MM": MM, "Ms (dB)": Ms_db, "Worst f (Hz)": f[distance.argmin()],
              "T peak (dB)": db(T).max(), "RHP roots": Z,
              "Nyquist": "PASS" if stable else ("FAIL" if resolved else "CHECK"),
              "Overall": "PASS" if passes else "FAIL"}
    return result, L, T, S, gc, pms

# ============================================================
# 5. MAIN DESIGN AND OPTIONAL TARGET SWEEP
# ============================================================
OUT.mkdir(exist_ok=True)
main, L, T, S, gc, pms = evaluate(fc_target, use_notch, verify=True)
print("\nINTEGRATOR + LEAD CONTROLLER")
print(f"fz = {fz:g} Hz; fp = {fp:g} Hz; exact delay = {Td:g} s")
print(f"Notch: {notch if use_notch else 'disabled'}")
print(f"Open-loop RHP plant poles: {P_rhp}")
for key, value in main.items():
    print(f"{key:20}: {value:.5g}" if isinstance(value, (float, np.floating)) else f"{key:20}: {value}")
print("All gain crossings [Hz]:", gc)
print("All signed phase margins [deg]:", pms)
print("300 Hz crossover goal:", "MET" if main['Overall']=='PASS' and main['Crossover (Hz)'] >= 300-1e-3 else "NOT MET")
print("300 Hz tracking bandwidth goal:", "MET" if main['Overall']=='PASS' and main['BW -3dB (Hz)'] >= 300 else "NOT MET")
pd.DataFrame([main]).to_csv(OUT/'Main_design.csv', index=False)

comparison = []
for enabled in [False, True]:
    m, *_ = evaluate(fc_target, enabled, verify=True)
    comparison.append({"Controller": "Integrator + lead + notch" if enabled else "Integrator + lead", **m})
print("\nCOMPARISON (each gain normalized to the same target)")
print(pd.DataFrame(comparison).to_string(index=False, float_format=lambda x: f"{x:.3f}"))
pd.DataFrame(comparison).to_csv(OUT/'Comparison.csv', index=False)

if run_sweep:
    rows = [evaluate(fc, use_notch)[0] for fc in fc_values]
    sweep = pd.DataFrame(rows)
    print("\nTARGET SWEEP (fixed lead and notch parameters)")
    print(sweep.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    sweep.to_csv(OUT/'Target_sweep.csv', index=False)
    feasible = sweep[sweep['Overall']=='PASS'].dropna(subset=['Crossover (Hz)'])
    if not feasible.empty:
        best = feasible.loc[feasible['Crossover (Hz)'].idxmax()]
        checked, *_ = evaluate(float(best['Target (Hz)']), use_notch, verify=True)
        print("\nBest sampled crossover candidate (rechecked):")
        print(pd.Series(checked).to_string())
    # Main plots always use fc_target, not the best sweep candidate.

# ============================================================
# 6. PLOTS -- main design, not an unstable sweep candidate
# ============================================================
fig, ax = plt.subplots(2, 1, figsize=(10, 7), sharex=True)
ax[0].semilogx(f, db(L)); ax[0].axhline(0, color='r', ls='--')
ax[0].set_ylabel('Magnitude [dB]'); ax[0].set_title('Open-loop Bode plot')
ax[1].semilogx(f, np.unwrap(np.angle(L))*180/np.pi)
ax[1].axhline(-180, color='r', ls='--'); ax[1].set_ylim(-540, 30)
ax[1].set_ylabel('Phase [deg]'); ax[1].set_xlabel('Frequency [Hz]')
for a in ax:
    for fc in gc:
        a.axvline(fc, color='gray', ls=':', alpha=.7)
    a.set_xlim(1, 10000); a.grid(True, which='both', alpha=.4)
fig.tight_layout(); fig.savefig(OUT/'Bode.png', dpi=300)

fig, ax = plt.subplots(figsize=(7, 6))
ax.plot(L.real, L.imag, label='Positive frequencies')
ax.plot(L.real, -L.imag, '--', label='Negative frequencies')
ax.plot(-1, 0, 'rx', label='Critical point')
closest = L[np.argmin(abs(1+L))]
ax.plot(closest.real, closest.imag, 'go', label='Closest point')
ax.add_patch(plt.Circle((-1,0), 10**(-6/20), fill=False, color='r', ls=':', label='6 dB limit'))
ax.add_patch(plt.Circle((-1,0), main['MM'], fill=False, color='g', ls='--', label='Achieved MM'))
ax.set(xlim=(-2,1.5), ylim=(-1.8,1.8), xlabel='Real', ylabel='Imaginary', title='Nyquist -- critical-point zoom')
ax.set_aspect('equal'); ax.grid(True); ax.legend(); fig.tight_layout()
fig.savefig(OUT/'Nyquist.png', dpi=300)

fig, ax = plt.subplots(2, 1, figsize=(10, 7), sharex=True)
ax[0].semilogx(f, db(T), label='T = L/(1+L)'); ax[0].axhline(-3, color='r', ls='--')
ax[0].set_ylabel('Tracking [dB]'); ax[0].set_title('Closed-loop response and sensitivity')
ax[1].semilogx(f, db(S), label='S = 1/(1+L)'); ax[1].axhline(6, color='r', ls='--')
ax[1].set_ylabel('Sensitivity [dB]'); ax[1].set_xlabel('Frequency [Hz]')
for a in ax:
    a.axvline(fc_target, color='gray', ls=':', label='Target crossover')
    a.set_xlim(1,10000); a.grid(True, which='both', alpha=.4); a.legend()
fig.tight_layout(); fig.savefig(OUT/'Closed_loop.png', dpi=300)
plt.show()
