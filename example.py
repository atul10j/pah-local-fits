"""Fit synthetic spectra with known 3.4/3.3 ratio and 16.4 micron flux."""
import numpy as np

import pah_local_fits as lf


def spectrum_3um(ratio=0.10, noise=1e-5, seed=1, resolution=2700):
    """Rest wavelength (micron) and flux density (Jy); ``ratio`` is F(3.4)/F(3.3)."""
    x = np.arange(3.05, 3.80, 0.000665)
    unit = lf._fluxes_3um([0, 0, 1.0, 1.0, 1.0, 0, 0, 3.29, 3.40])
    peaks = 12.0, 12.0 * unit[0] * ratio / unit[1], 1.0
    y = lf._model_3um(resolution)(x, 20.0, 4.0, *peaks, 1.5, 0.8, 3.29, 3.40) * 1e-3
    return x, y + np.random.default_rng(seed).normal(0, noise, len(x))


def spectrum_16um(peak=6.0, noise=1e-4, seed=2):
    """Rest wavelength (micron) and flux density (Jy) with ``peak`` mJy in the 16.45 micron feature."""
    x = np.arange(15.4, 18.0, 0.0025)
    y = 100 + 30 * (x - 16.6)
    for (_, c, w), a in zip(lf.FEATURES, (4.0, peak, 9.0, 4.0, 2.0)):
        y = y + a * lf.drude(x, c, w)
    y = y + 25 * lf.gauss(x, lf.H2_S1, 0.010)
    return x, y * 1e-3 + np.random.default_rng(seed).normal(0, noise, len(x))


if __name__ == "__main__":
    np.savetxt("example_3um.dat", np.array(spectrum_3um()).T)
    np.savetxt("example_16um.dat", np.array(spectrum_16um()).T)
    print("3 micron, input 3.4/3.3 = 0.100")
    lf.main(["3um", "example_3um.dat", "--draws", "100", "--plot", "example_3um.png"])
    print("\n16 micron")
    lf.main(["16um", "example_16um.dat", "--draws", "50", "--plot", "example_16um.png"])
