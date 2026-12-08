import numpy as np
import scipy.signal
import scipy.io
import matplotlib.pyplot as plt
from pathlib import Path
mat_file = Path(__file__).resolve().parent / "MSD2026_Signals_for_CLSysID.mat"
data = scipy.io.loadmat(mat_file)

# MATLAB stores these signals as (number_of_samples, 1) column arrays.
# Convert them to one-dimensional arrays before calculating the CSD.
r = data["r"].ravel()
y = data["y"].ravel()
e = data["e"].ravel()
u = data["u"].ravel()
fs = 1 / (30e-6)

outputs = {"r to e": e, "r to u": u, "r to y": y}

for nperseg in (256, 512, 1024):
    frequencies, P_rr = scipy.signal.welch(
        r, fs=fs, window="boxcar", nperseg=nperseg)
    fig, (ax_magnitude, ax_phase) = plt.subplots(2, 1, sharex=True)

    for label, output in outputs.items():
        _, P_routput = scipy.signal.csd(
            r, output, fs=fs, window="boxcar", nperseg=nperseg
        )
        response = P_routput / P_rr
        ax_magnitude.semilogy(frequencies, np.abs(response), label=label)
        ax_phase.plot(
            frequencies, np.unwrap(np.angle(response)) * 180 / np.pi,
            label=label,
        )

    ax_magnitude.set_ylabel("Magnitude")
    ax_magnitude.grid(True)
    ax_magnitude.legend()
    ax_phase.set_xlabel("Frequency [Hz]")
    ax_phase.set_ylabel("Phase [degrees]")
    ax_phase.grid(True)
    fig.suptitle(f"Closed-loop frequency responses (nperseg={nperseg})")
    fig.tight_layout()
    plt.show()
