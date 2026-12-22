"""Local fits of two PAH complexes with Monte Carlo errors.

  3um   3.2-3.6 micron: the 3.3 (aromatic) and 3.4 micron (aliphatic) features
  16um  15.6-17.6 micron: the 16.4 micron feature and the 17 micron plateau next to it

Command line
  python pah_local_fits.py 3um SPECTRUM --z 0.005 [--resolution 2700] [--draws 200]
  python pah_local_fits.py 16um SPECTRUM --z 0.005 [--max-wave 17.9] [--features FILE] [--draws 200]

SPECTRUM is a text file: observed wavelength (micron), flux density (Jy). Fluxes are in W m^-2
and are not corrected for extinction.
"""
import argparse

import numpy as np
from scipy.integrate import trapezoid
from scipy.optimize import curve_fit, lsq_linear

C_UM = 2.99792458e14
SIGMA = 1 / 2.35482                                  # sigma / FWHM of a Gaussian


def drude(x, centre, fwhm):
    g = fwhm / centre
    return g**2 / ((x / centre - centre / x)**2 + g**2)


def gauss(x, centre, fwhm):
    return np.exp(-0.5 * ((x - centre) / (fwhm * SIGMA))**2)


# ---------------------------------------------------------------- 3.2-3.6 micron

PF_DELTA, H2_O5 = 3.29699, 3.2350                    # H I 9-5 and H2 1-0 O(5), vacuum
# continuum windows on both sides; the first pair is the baseline, the others test the choice
ANCHORS = [((3.17, 3.21), (3.58, 3.64)), ((3.15, 3.20), (3.55, 3.62)), ((3.18, 3.22), (3.62, 3.70))]


def _model_3um(resolution):
    line = 3.3 / resolution

    def model(x, c0, c1, a33, a34, a347, a_pf, a_h2, x33, x34):
        return (c0 + c1 * (x - 3.4) + a33 * drude(x, x33, 0.040) + a34 * gauss(x, x34, 0.030)
                + a347 * gauss(x, 3.465, 0.090) + a_pf * gauss(x, PF_DELTA, line) + a_h2 * gauss(x, H2_O5, line))
    return model


def _fluxes_3um(p):
    x = np.linspace(3.1, 3.8, 4000)
    return np.array([trapezoid(a * shape * 1e-29 * C_UM / x**2, x) for a, shape in (
        (p[2], drude(x, p[7], 0.040)), (p[3], gauss(x, p[8], 0.030)), (p[4], gauss(x, 3.465, 0.090)))])


def _fit_3um(wave, flux, anchors, model):
    (a, b), (c, d) = anchors
    m = (wave > a) & (wave < d) & np.isfinite(flux)
    x, y = wave[m], flux[m] * 1e3                                       # mJy
    side = ((x > a) & (x < b)) | ((x > c) & (x < d))
    if side.sum() < 4 or m.sum() < 30:
        raise ValueError("the spectrum does not cover 3.2-3.6 micron (rest)")
    line = np.polyfit(x[side], y[side], 1)
    noise = np.std(y[side] - np.polyval(line, x[side]))
    start = [np.polyval(line, 3.4), line[0], (y - np.polyval(line, x)).max(), 0.05, 0.02, 0.01, 0.01, 3.29, 3.40]
    lo = [-np.inf, -np.inf, 0, 0, 0, 0, 0, 3.28, 3.39]
    hi = [np.inf] * 7 + [3.30, 3.415]
    start = np.clip(start, np.array(lo) + 1e-12, np.array(hi) - 1e-12)
    p, _ = curve_fit(model, x, y, p0=start, bounds=(lo, hi), maxfev=20000)
    return x, y, p, noise, (lo, hi)


def fit_3um(wave, flux, resolution=2700.0, draws=200, seed=0):
    """Fit rest-frame data (micron, Jy). Returns fluxes, the 3.4/3.3 ratio and its error range.

    Model: straight line, Drude at 3.29 (FWHM 0.040), Gaussians at 3.40 (0.030) and 3.465 (0.090),
    Pf-delta and H2 1-0 O(5). Errors: refits of the best model plus noise with the scatter
    measured in the continuum windows; "anchor range" shows the effect of the windows.
    """
    model = _model_3um(resolution)
    x, y, p, noise, bounds = _fit_3um(wave, flux, ANCHORS[0], model)
    f33, f34, f347 = _fluxes_3um(p)
    rng, sample = np.random.default_rng(seed), []
    for _ in range(draws):
        try:
            q, _ = curve_fit(model, x, model(x, *p) + rng.normal(0, noise, len(x)), p0=p, bounds=bounds, maxfev=20000)
            sample.append(_fluxes_3um(q))
        except RuntimeError:
            continue
    others = [_fluxes_3um(_fit_3um(wave, flux, a, model)[2]) for a in ANCHORS[1:]]
    by_anchor = [f34 / f33] + [o[1] / o[0] for o in others]
    out = dict(F33=f33, F34=f34, F347=f347, ratio=f34 / f33, anchor_range=(min(by_anchor), max(by_anchor)),
               x=x, y=y, p=p, model=model)
    if len(sample) > 1:
        s = np.array(sample)
        out.update(F33_err=s[:, 0].std(), ratio_range=tuple(np.percentile(s[:, 1] / s[:, 0], [16, 84])))
    return out


# ---------------------------------------------------------------- 15.6-17.6 micron

# name, centre and FWHM (micron): Smith et al. (2007), Table 3
FEATURES = [("15.90", 15.90, 0.318), ("16.45", 16.45, 0.230), ("17.04", 17.04, 1.108), ("17.38", 17.375, 0.209),
            ("17.87", 17.87, 0.286)]
GROUPS = {"16.4": (16.3, 16.6), "17 plateau": (16.6, 17.6)}      # summed fluxes: range of the centres
H2_S1 = 17.0348
# fit window (micron) and order of the continuum polynomial; the first is the baseline
VARIANTS = {"base": (15.60, 17.60, 1), "quadratic": (15.60, 17.60, 2), "narrow": (15.70, 17.45, 1),
            "shifted": (15.65, 17.70, 1)}


def _fit_16um(x, y, order, features, start=None):
    nc, n = order + 1, len(features)

    def model(x, *p):
        out = sum(p[k] * (x - 16.6)**k for k in range(nc))
        out = out + sum(p[nc + i] * drude(x, c, w) for i, (_, c, w) in enumerate(features))
        return out + p[nc + n] * gauss(x, p[nc + n + 1], p[nc + n + 2])

    lo = np.array([-np.inf] * nc + [0.0] * n + [0.0, H2_S1 - 0.008, 0.006])
    hi = np.array([np.inf] * (nc + n) + [np.inf, H2_S1 + 0.008, 0.030])
    if start is None:
        design = np.vstack([(x - 16.6)**k for k in range(nc)] + [drude(x, c, w) for _, c, w in features]
                           + [gauss(x, H2_S1, 0.011)]).T
        linear = lsq_linear(design, y, bounds=([-np.inf] * nc + [0] * (n + 1), np.inf)).x
        start = np.clip(np.r_[linear, H2_S1, 0.011], lo + 1e-12, hi - 1e-12)
    p, _ = curve_fit(model, x, y, p0=start, bounds=(lo, hi), maxfev=20000)
    return p, model


def _fluxes_16um(p, order, features):
    nc = order + 1
    out = {name: np.pi / 2 * C_UM * p[nc + i] * 1e-29 * w / c**2 for i, (name, c, w) in enumerate(features)}
    sums = {group: sum(out[name] for name, c, _ in features if lo < c < hi) for group, (lo, hi) in GROUPS.items()}
    height, centre, fwhm = p[nc + len(features):]
    out["H2 S(1)"] = np.sqrt(2 * np.pi) * fwhm * SIGMA * height * 1e-29 * C_UM / centre**2
    return {**out, **sums}


def read_features(path):
    """Read a feature list: one line per feature with name, centre and FWHM (micron)."""
    rows = np.loadtxt(path, dtype=str, ndmin=2)
    features = [(name, float(c), float(w)) for name, c, w in rows[:, :3]]
    if not any(GROUPS["16.4"][0] < c < GROUPS["16.4"][1] for _, c, _ in features):
        raise ValueError(f"{path} has no feature near 16.4 micron")
    return features


def fit_16um(wave, flux, features=FEATURES, max_wave=np.inf, draws=200, seed=0):
    """Fit rest-frame data (micron, Jy) with Drude profiles, H2 S(1) and a straight line.

    features: list of (name, centre, FWHM); centres and widths stay fixed.
    max_wave: ignore data beyond this rest wavelength (for example a sub-band junction).
    The error of the 16.4 micron flux is the larger scatter of two sets of refits: white noise with
    the residual scatter, and the residuals themselves shifted along the spectrum, which keeps their
    correlation. "variants" lists the flux for other fit windows and a curved continuum.
    """
    flux_by_variant = {}
    for name, (start, end, order) in VARIANTS.items():
        m = (wave > start) & (wave < min(end, max_wave)) & np.isfinite(flux)
        if m.sum() < 30:
            raise ValueError("the spectrum does not cover 15.6-17.6 micron (rest)")
        x, y = wave[m], flux[m] * 1e3
        p, model = _fit_16um(x, y, order, features)
        fluxes = _fluxes_16um(p, order, features)
        flux_by_variant[name] = fluxes["16.4"]
        if name == "base":
            best = dict(x=x, y=y, p=p, model=model, fluxes=fluxes)
    x, y, p, model = (best[k] for k in ("x", "y", "p", "model"))
    residual = y - model(x, *p)
    rng, white, shifted = np.random.default_rng(seed), [], []
    for _ in range(draws):
        for store, noise in ((white, rng.normal(0, residual.std(), len(x))),
                             (shifted, np.roll(residual, rng.integers(10, len(x) - 10)))):
            try:
                q, _ = _fit_16um(x, model(x, *p) + noise, 1, features, start=p)
                store.append(_fluxes_16um(q, 1, features)["16.4"])
            except RuntimeError:
                continue
    best["variants"] = flux_by_variant
    if len(white) > 1:
        best["error"] = max(np.std(white), np.std(shifted))
    return best


# ---------------------------------------------------------------- command line

def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("range", choices=("3um", "16um"))
    p.add_argument("spectrum")
    p.add_argument("--z", type=float, default=0.0, help="redshift (default 0)")
    p.add_argument("--resolution", type=float, default=2700.0, help="3um: lambda/dlambda of the narrow lines")
    p.add_argument("--max-wave", type=float, default=np.inf, help="16um: last rest wavelength to use (micron)")
    p.add_argument("--features", metavar="FILE", help="16um: own feature list (name, centre, FWHM in micron)")
    p.add_argument("--draws", type=int, default=200, help="Monte Carlo refits")
    p.add_argument("--plot", metavar="FILE", help="save a figure of the fit")
    args = p.parse_args(argv)
    wave, flux = np.loadtxt(args.spectrum, usecols=(0, 1), unpack=True)
    wave = wave / (1 + args.z)

    if args.range == "3um":
        r = fit_3um(wave, flux, args.resolution, args.draws)
        print(f"F(3.3) = {r['F33']:.3e}" + (f" +- {r['F33_err']:.1e}" if "F33_err" in r else "") + " W m-2")
        print(f"F(3.4) = {r['F34']:.3e} W m-2, F(3.47) = {r['F347']:.3e} W m-2")
        print(f"3.4/3.3 = {r['ratio']:.4f}"
              + (" (68 %: {:.4f}-{:.4f}".format(*r["ratio_range"]) if "ratio_range" in r else " (")
              + "; other continuum windows: {:.4f}-{:.4f})".format(*r["anchor_range"]))
    else:
        features = read_features(args.features) if args.features else FEATURES
        r = fit_16um(wave, flux, features, args.max_wave, args.draws)
        for name, value in r["fluxes"].items():
            print(f"  {name:11s} {value:.3e} W m-2")
        if "error" in r:
            print(f"F(16.4) = {r['fluxes']['16.4']:.3e} +- {r['error']:.1e} W m-2")
        print("F(16.4) by set-up: " + ", ".join(f"{k} {v:.3e}" for k, v in r["variants"].items()))
    if args.plot:
        plot(r, args.plot)


def plot(r, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, (ax, low) = plt.subplots(2, 1, figsize=(6, 4.4), sharex=True, height_ratios=[4, 1])
    best = r["model"](r["x"], *r["p"])
    ax.plot(r["x"], r["y"], color="0.6", lw=1.5, label="data")
    ax.plot(r["x"], best, color="#0072B2", lw=1, label="fit")
    ax.set_ylabel("Flux density (mJy)")
    ax.legend(frameon=False, fontsize=8)
    low.plot(r["x"], r["y"] - best, color="0.3", lw=0.7)
    low.axhline(0, color="k", lw=0.5)
    low.set(xlabel="Rest wavelength (µm)", ylabel="residual")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    main()
