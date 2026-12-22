# pah-local-fits

Local fits of two groups of PAH features in infrared spectra, with Monte Carlo errors:

- **3um**: the 3.3 µm (aromatic) and 3.4 µm (aliphatic) features and their ratio,
- **16um**: the 16.4 µm feature next to the 17 µm plateau.

A fit over a short range does not depend on a model of the full spectrum, so it is a simple check on the results of global
decomposition codes.

![Fit of a synthetic 3 µm spectrum](https://raw.githubusercontent.com/atul10j/pah-local-fits/main/example_3um.png)

## Install

Python 3.9 or later:

```
pip install pah-local-fits
```

## Use

```
pah-local-fits 3um spectrum.dat --z 0.005 --plot fit_3um.png
pah-local-fits 16um spectrum.dat --z 0.005 --max-wave 17.9 --plot fit_16um.png
```

The input has two columns: observed wavelength (µm) and flux density (Jy). Fluxes are printed in W m⁻².

In a copy of this repository, `python example.py` fits two synthetic spectra with known input.

## Method

**3um.** A straight line, a Drude profile at 3.29 µm (FWHM 0.040 µm), Gaussians at 3.40 (0.030) and 3.465 µm (0.090), and
two narrow lines, Pf-δ 3.297 µm and H2 1-0 O(5) 3.235 µm. The noise is the scatter in the continuum windows. The best model
plus this noise is refitted 200 times. The fit is repeated with two other pairs of continuum windows.

**16um.** A straight line, H2 S(1) 17.035 µm, and Drude profiles with the centres and widths of
[Smith et al. (2007)](https://doi.org/10.1086/510549). `--features` reads another list from a file with name, centre and FWHM (µm) in
each line. The error is the larger scatter of two sets of refits: white noise, and the residuals shifted along the
spectrum, which keeps their correlation. The flux is also given for a shorter window, a shifted window and a curved
continuum, because these choices can matter more than the noise.

Fluxes are not corrected for extinction.

## Tests

```
git clone https://github.com/atul10j/pah-local-fits.git
cd pah-local-fits
pip install -e ".[test]"
pytest
```

## Author

Atul Kumar Singh

## License

MIT, see `LICENSE`.
