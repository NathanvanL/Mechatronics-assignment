import numpy as np
import scipy.signal
import scipy.io
import matplotlib.pyplot as plt
from pathlib import Path

# Load measured data
mat_file = Path(__file__).resolve().parent / "MSD2026_Signals_for_CLSysID.mat"
data = scipy.io.loadmat(mat_file)

r = data["r"].ravel()
y = data["y"].ravel()
e = data["e"].ravel()
u = data["u"].ravel()

fs = 1 / (30e-6)

outputs = {
    "r to e": e,
    "r to u": u,
    "r to y": y
}

segment_lengths = (2048, 4096)
results = {}

# ==========================================
# Question 1.3 - Frequency response estimation
# ==========================================

for nperseg in segment_lengths:

    frequencies, P_rr = scipy.signal.welch(
        r,
        fs=fs,
        window="boxcar",
        nperseg=nperseg,
        noverlap=nperseg // 2
    )

    responses = {}
    coherences = {}

    for label, output in outputs.items():

        _, P_routput = scipy.signal.csd(
            r,
            output,
            fs=fs,
            window="boxcar",
            nperseg=nperseg,
            noverlap=nperseg // 2
        )

        # Complex frequency response
        responses[label] = P_routput / P_rr

        # Coherence
        _, coherence = scipy.signal.coherence(
            r,
            output,
            fs=fs,
            window="boxcar",
            nperseg=nperseg,
            noverlap=nperseg // 2
        )

        coherences[label] = coherence

    # ==========================================
    # Question 1.4 - Plant and controller
    # ==========================================

    H_re = responses["r to e"]
    H_ru = responses["r to u"]
    H_ry = responses["r to y"]

    # Estimate plant and controller
    P = H_ry / H_ru
    C = H_ru / H_re

    # Store results for comparison
    results[nperseg] = {
        "frequencies": frequencies,
        "responses": responses,
        "coherences": coherences,
        "P_rr": P_rr,
        "P": P,
        "C": C
    }


# ==========================================
# Magnitude and phase calculation
# ==========================================

def magnitude_db(response):
    with np.errstate(divide="ignore"):
        return 20 * np.log10(np.abs(response))


def calculate_phase(response):
    return np.unwrap(np.angle(response)) * 180 / np.pi


# ==========================================
# Figure 1 - Closed-loop frequency responses
# ==========================================

fig, axes = plt.subplots(
    2, 3, sharex=True, figsize=(13, 7)
)

for nperseg in segment_lengths:

    result = results[nperseg]
    frequencies = result["frequencies"]

    # Remove DC component
    mask = frequencies > 0
    f = frequencies[mask]

    for i, label in enumerate(outputs):

        H = result["responses"][label][mask]

        # Magnitude in dB
        axes[0, i].semilogx(
            f, magnitude_db(H),
            label=f"{nperseg} samples"
        )

        # Phase in degrees
        axes[1, i].semilogx(
            f, calculate_phase(H),
            label=f"{nperseg} samples"
        )

        axes[0, i].set_title(label)
        axes[0, i].set_ylabel("Magnitude [dB]")

        axes[1, i].set_ylabel("Phase [degrees]")
        axes[1, i].set_xlabel("Frequency [Hz]")

for ax in axes.flat:
    ax.grid(True, which="both", alpha=0.4)
    ax.legend()

fig.suptitle("Closed-loop frequency responses")
fig.tight_layout()


# ==========================================
# Figure 2 - Estimated plant and controller
# ==========================================

fig, axes = plt.subplots(
    2, 2, sharex=True, figsize=(11, 8)
)

for nperseg in segment_lengths:

    result = results[nperseg]
    frequencies = result["frequencies"]

    mask = frequencies > 0
    f = frequencies[mask]

    P = result["P"][mask]
    C = result["C"][mask]

    # Calculate phase
    phase_P = calculate_phase(P)
    phase_C = calculate_phase(C)

    # Align controller phase around 5 kHz
    index = np.argmin(np.abs(f - 5000))

    phase_C = phase_C - 360 * np.round(
        phase_C[index] / 360
    )

    # Plant magnitude in dB
    axes[0, 0].semilogx(
        f, magnitude_db(P),
        label=f"{nperseg} samples"
    )

    # Plant phase
    axes[1, 0].semilogx(
        f, phase_P,
        label=f"{nperseg} samples"
    )

    # Controller magnitude in dB
    axes[0, 1].semilogx(
        f, magnitude_db(C),
        label=f"{nperseg} samples"
    )

    # Controller phase
    axes[1, 1].semilogx(
        f, phase_C,
        label=f"{nperseg} samples"
    )

axes[0, 0].set_title("Estimated plant P")
axes[0, 1].set_title("Estimated controller C")

axes[0, 0].set_ylabel("Magnitude [dB]")
axes[0, 1].set_ylabel("Magnitude [dB]")

axes[1, 0].set_ylabel("Phase [degrees]")
axes[1, 1].set_ylabel("Phase [degrees]")

axes[1, 0].set_xlabel("Frequency [Hz]")
axes[1, 1].set_xlabel("Frequency [Hz]")

for ax in axes.flat:
    ax.grid(True, which="both", alpha=0.4)
    ax.legend()

fig.suptitle("Comparison of estimated plant and controller")
fig.tight_layout()


# ==========================================
# Figure 3 - Coherence comparison
# ==========================================

fig, axes = plt.subplots(
    3, 1, sharex=True, figsize=(10, 9)
)

for nperseg in segment_lengths:

    result = results[nperseg]
    frequencies = result["frequencies"]

    mask = frequencies > 0
    f = frequencies[mask]

    for i, label in enumerate(outputs):

        coherence = result["coherences"][label][mask]

        axes[i].semilogx(
            f, coherence,
            label=f"{nperseg} samples"
        )

        axes[i].set_title(label)
        axes[i].set_ylabel("Coherence")
        axes[i].set_ylim(0, 1.05)

        axes[i].grid(
            True, which="both", alpha=0.4
        )

        axes[i].legend()

axes[-1].set_xlabel("Frequency [Hz]")

fig.suptitle("Coherence comparison")
fig.tight_layout()


# ==========================================
# Figure 4 - Reference power spectral density
# ==========================================

plt.figure(figsize=(10, 5))

for nperseg in segment_lengths:

    result = results[nperseg]
    frequencies = result["frequencies"]

    mask = frequencies > 0
    f = frequencies[mask]

    P_rr = result["P_rr"][mask]

    # Convert power spectral density to dB
    with np.errstate(divide="ignore"):
        P_rr_db = 10 * np.log10(P_rr)

    plt.semilogx(
        f, P_rr_db,
        label=f"{nperseg} samples"
    )

plt.xlabel("Frequency [Hz]")
plt.ylabel("Power spectral density [dB re 1 signal unit²/Hz]")
plt.title("Reference signal power spectral density")
plt.grid(True, which="both", alpha=0.4)
plt.legend()
plt.tight_layout()

plt.show()