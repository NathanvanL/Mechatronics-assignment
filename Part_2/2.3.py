from pathlib import Path
from math import factorial
import numpy as np
import pandas as pd
from scipy import signal
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
CSV = ROOT / 'MSD2026_Plant_Coefficients.csv'
OUT = ROOT / 'Q2_3_results'
OUT.mkdir(exist_ok=True)

fc = 485.0                    # desired crossover [Hz]
fz, fp = 26.0, 12000.0        # lead zero and pole [Hz]
notches = [(498.0, 0.115, 3.78), (2118.0, 0.024, 0.112)]
pade_order = 8
orders_to_compare = [4, 6, 8, 10]
t = np.linspace(0, 0.050, 50001)  # 50 ms, 1 us increments


# %% 2. Load the plant
# Coefficients are in descending powers of s.
data = pd.read_csv(CSV).sort_values('s_power', ascending=False)
num = np.trim_zeros(data['numerator'].to_numpy(float), 'f')
den = data['denominator'].to_numpy(float)
Td = float(data['input_delay_s'].iloc[0])
Ts = float(data['sample_time_s'].iloc[0])
if Ts != 0:
    raise ValueError('This script assumes a continuous-time plant.')

# Use x = s / scale internally, to avoid very large polynomial coefficients.
# This is a numerical change of units, not a change to the physical model.
scale = 2 * np.pi * 1000

def scaled_poly(coeff):
    return coeff * scale**np.arange(len(coeff)-1, -1, -1, dtype=float)

pn, pdn = scaled_poly(num), scaled_poly(den)
pn, pdn = pn / pdn[0], pdn / pdn[0]

# %% 3. Construct the final controller from Q2.2
# C(s) = Ki/s * (1+s/wz)/(1+s/wp) * N1(s) * N2(s)
# Each polynomial below is expressed in x = s/scale.
# First construct C0 (unit integral gain).
cn = np.array([scale/(2*np.pi*fz), 1.0])
cd = scale * np.array([scale/(2*np.pi*fp), 1.0, 0.0])

for fn, zz, zp in notches:
    r = 2*np.pi*fn / scale
    cn = np.polymul(cn, [1.0, 2*zz*r, r*r])
    cd = np.polymul(cd, [1.0, 2*zp*r, r*r])

# Exact delay for the frequency-domain gain calculation.
xc = 2j*np.pi*fc / scale
P_at_fc = np.polyval(pn, xc)/np.polyval(pdn, xc)*np.exp(-Td*scale*xc)
C0_at_fc = np.polyval(cn, xc)/np.polyval(cd, xc)
Ki = 1/abs(P_at_fc*C0_at_fc)
cn = Ki*cn
print(f'Integral gain Ki = {Ki:.6f}')

# %% 4. Approximate the input delay for the time-domain simulation
# A diagonal [n/n] Pade approximation of exp(-s*Td).
# D(x) = sum(a_k*(-x)^k)/sum(a_k*x^k), with x = s/scale.
# The exact delay was retained in Q2.2 frequency-domain calculations.
def pade_delay(order):
    a = np.array([
        factorial(2*order-k)*factorial(order)
        / (factorial(2*order)*factorial(k)*factorial(order-k))
        * (Td*scale)**k for k in range(order+1)
    ])
    return (a*(-1.0)**np.arange(order+1))[::-1], a[::-1]

# %% 5. Construct the closed loop and simulate a unit step
# L = P*C = ln/ld; T = L/(1+L) = ln/(ld+ln).
def step_response(order):
    delay_num, delay_den = pade_delay(order)
    ln = np.polymul(np.polymul(pn, cn), delay_num)
    ld = np.polymul(np.polymul(pdn, cd), delay_den)
    tn, td = ln, np.polyadd(ld, ln)
    poles = np.roots(td)*scale
    if np.any(poles.real >= 0):
        raise ValueError(f'Pade order {order}: unstable closed-loop approximation.')
    T = signal.TransferFunction(tn, td)
    # The transfer function uses x, so simulate in scaled time t*scale.
    _, y = signal.step(T, T=t*scale)
    return y, poles

y, poles = step_response(pade_order)

# %% 6. Extract performance indicators
# Final value = 1 because of integral action and stable unity feedback.
def first_crossing(y, level):
    indices = np.flatnonzero((y[:-1] < level) & (y[1:] >= level))
    if not len(indices):
        return np.nan
    i = indices[0]
    return np.interp(level, y[i:i+2], t[i:i+2])

def metrics(y):
    t10 = first_crossing(y, 0.10)
    t90 = first_crossing(y, 0.90)
    ipeak = np.argmax(y)
    err = np.abs(y-1.0)
    outside = np.flatnonzero(err > 0.02)
    if not len(outside):
        settling = 0.0
    elif outside[-1] == len(t)-1:
        settling = np.nan  # increase simulation duration if this occurs
    else:
        i = outside[-1]
        settling = t[i] + (err[i]-0.02)/(err[i]-err[i+1])*(t[i+1]-t[i])
    return {'Rise time (ms)': (t90-t10)*1000,
            'Overshoot (%)': max(0.0, (y[ipeak]-1)*100),
            'Settling time (ms)': settling*1000,
            'Peak time (ms)': t[ipeak]*1000,
            'Peak output': y[ipeak],
            'Final sampled output': y[-1]}, t10, t90

result, t10, t90 = metrics(y)
print('\nQ2.3 STEP RESPONSE')
for key, value in result.items():
    print(f'{key:25s}: {value:.6f}')
print(f'Largest closed-loop pole real part [1/s]: {poles.real.max():.4f}')

# %% 7. Check convergence of the Pade approximation
rows = []
for order in orders_to_compare:
    y_test, _ = step_response(order)
    m, _, _ = metrics(y_test)
    rows.append({'Pade order': order, **m})
comparison = pd.DataFrame(rows)
print('\nPADE ORDER COMPARISON')
print(comparison.to_string(index=False, float_format=lambda x: f'{x:.6f}'))
comparison.to_csv(OUT/'Pade_convergence.csv', index=False)
pd.DataFrame([result]).to_csv(OUT/'Step_metrics.csv', index=False)

# %% 8. Plot the response, showing early rise and longer settling
fig, ax = plt.subplots(1, 2, figsize=(10, 4), layout='constrained')
for a in ax:
    a.axhspan(.98, 1.02, color='tab:green', alpha=.12, label='2% settling band')
    a.axhline(1, color='black', ls='--', lw=1, label='Unit reference')
    a.plot(t*1000, y, color='tab:blue', lw=1.6, label='Output')
    a.set_xlabel('Time [ms]')
    a.grid(True, alpha=.25)
ax[0].set(xlim=(0, 2.5), ylim=(-.08, 1.32), ylabel='Output', title='Initial response')
ax[0].plot([t10*1000, t90*1000], [.1,.9], 'o', color='tab:orange', ms=4, label='10% and 90%')
ax[0].plot(result['Peak time (ms)'], result['Peak output'], 'o', color='tab:red', ms=4)
ax[0].annotate(f"Overshoot {result['Overshoot (%)']:.1f}%", (result['Peak time (ms)'], result['Peak output']), xytext=(1.15,1.26), fontsize=9, arrowprops={'arrowstyle':'-', 'lw':.7})
ax[0].legend(loc='lower right', fontsize=8)
ax[1].set(xlim=(0, 25), ylim=(-.08,1.32), title='Settling behaviour')
ax[1].axvline(result['Settling time (ms)'], color='tab:green', ls=':', label=f"Settling: {result['Settling time (ms)']:.2f} ms")
ax[1].legend(loc='lower right', fontsize=8)
fig.savefig(OUT/'Q23_Step_response.png', dpi=300)
plt.show()
