import os
import re
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import example as ex
import pah_local_fits as lf


def test_profile_fluxes_match_direct_integration():
    x = np.linspace(1.0, 400.0, 4_000_000)
    c, w = 16.45, 0.230
    direct = lf.trapezoid(lf.drude(x, c, w) * 1e-29 * lf.C_UM / x**2, x)
    assert np.pi / 2 * lf.C_UM * 1e-29 * w / c**2 == pytest.approx(direct, rel=2e-3)


def test_3um_ratio_is_recovered():
    r = lf.fit_3um(*ex.spectrum_3um(ratio=0.10), draws=40)
    assert r["ratio"] == pytest.approx(0.10, abs=0.004)
    lo, hi = r["ratio_range"]
    assert lo < hi and hi - lo < 0.02
    assert r["F33"] / r["F33_err"] > 50


def test_3um_without_aliphatics_gives_no_detection():
    r = lf.fit_3um(*ex.spectrum_3um(ratio=0.0), draws=0)
    assert r["ratio"] < 0.004 and "ratio_range" not in r


def test_16um_flux_is_recovered():
    x, y = ex.spectrum_16um(peak=6.0)
    truth = lf._fluxes_16um(np.r_[100, 30, 4.0, 6.0, 9.0, 4.0, 2.0, 25, lf.H2_S1, 0.010], 1, lf.FEATURES)
    r = lf.fit_16um(x, y, draws=15)
    assert r["fluxes"]["16.4"] == pytest.approx(truth["16.4"], rel=0.05)
    assert r["fluxes"]["H2 S(1)"] == pytest.approx(truth["H2 S(1)"], rel=0.02)
    assert abs(r["fluxes"]["16.4"] - truth["16.4"]) < 5 * r["error"]
    assert set(r["variants"]) == set(lf.VARIANTS)


def test_own_feature_list(tmp_path):
    (tmp_path / "f.txt").write_text("a 15.9 0.32\nb 16.40 0.1\nc 16.50 0.2\nd 17.1 0.9\n")
    features = lf.read_features(tmp_path / "f.txt")
    r = lf.fit_16um(*ex.spectrum_16um(), features=features, draws=0)["fluxes"]
    assert r["16.4"] == pytest.approx(r["b"] + r["c"])
    assert r["17 plateau"] == pytest.approx(r["d"])
    (tmp_path / "g.txt").write_text("a 15.9 0.32\n")
    with pytest.raises(ValueError):
        lf.read_features(tmp_path / "g.txt")


def test_max_wave_is_respected():
    r = lf.fit_16um(*ex.spectrum_16um(), max_wave=17.3, draws=0)
    assert r["x"].max() < 17.3


def test_missing_coverage_is_refused():
    x, y = ex.spectrum_3um()
    with pytest.raises(ValueError):
        lf.fit_16um(x, y)
    with pytest.raises(ValueError):
        lf.fit_3um(*ex.spectrum_16um())


def test_command_line(tmp_path, capsys):
    x, y = ex.spectrum_3um()
    np.savetxt(tmp_path / "s.dat", np.c_[x * 1.02, y])
    lf.main(["3um", str(tmp_path / "s.dat"), "--z", "0.02", "--draws", "5", "--plot", str(tmp_path / "s.png")])
    printed = re.search(r"3\.4/3\.3 = ([0-9.]+)", capsys.readouterr().out)
    assert float(printed.group(1)) == pytest.approx(0.10, abs=0.004)
    assert (tmp_path / "s.png").exists()
    np.savetxt(tmp_path / "t.dat", np.array(ex.spectrum_16um()).T)
    lf.main(["16um", str(tmp_path / "t.dat"), "--draws", "3"])
    assert "F(16.4) by set-up" in capsys.readouterr().out
