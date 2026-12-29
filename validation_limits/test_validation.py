"""Run with python -m unittest -v from validation_limits."""

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pyhf
import yaml

from bands import atlas_band, polygons, quantiles
from download_inputs import download, publish, unpack
from inputs import choose, digest, direction, extract, pair, resolve
from locations import load_card, model_path
from physics import build_signal_modifiers, direct, matched, neural
from validate import key_for, select_points

DATA = Path("../data")


def card(name: str) -> dict:
    return load_card(Path(f"cards/{name}.yaml"))


class Mechanics(unittest.TestCase):
    def test_missing_ambiguous(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(FileNotFoundError, "BkgOnly"):
                pair(Path(tmp), card("1911.06660"))
        with self.assertRaisesRegex(ValueError, "Ambiguous"):
            choose(["a/x", "b/x"], "x")

    def test_slepton_splitting(self):
        from compressed import SplittingMesh, uses_splitting

        for suffix in ("", "-unc22"):
            config = card("1911.12606-Sleptons" + suffix)
            self.assertTrue(uses_splitting(config))
            self.assertTrue(uses_splitting(dict(config, official=[])))
        self.assertFalse(uses_splitting(card("1911.06660")))
        mass = np.repeat([50.0, 60.0, 100.0], 3)
        gap = np.tile([0.3, 0.5, 1.0], 3)
        mesh = SplittingMesh(mass, mass - gap, 101)
        paths = mesh.paths(np.tile([0.01, 0.09, 0.2], 3), 0.05)
        self.assertEqual(len(paths), 1)
        x, y = paths[0].T
        np.testing.assert_allclose(x - y, np.sqrt(0.3 * 0.5), atol=1e-9)

    def test_splitting_hull(self):
        from compressed import SplittingMesh

        mass = np.array(
            [90.0, 90.0, 100.0, 100.0, 100.0, 100.0, 110.0, 110.0, 110.0, 110.0]
        )
        delta = np.array([2.0, 4.0, 2.0, 4.0, 8.0, 16.0, 2.0, 4.0, 8.0, 16.0])
        mesh = SplittingMesh(mass, mass - delta, 101)
        paths = mesh.paths(0.05 + 0.01 * np.log(delta / 12.0), 0.05)
        self.assertEqual(len(paths), 1)
        x, y = paths[0].T
        np.testing.assert_allclose(x - y, 12.0, atol=1e-9)
        self.assertGreaterEqual(x.min(), 100.0)
        self.assertLessEqual(x.max(), 110.0)
        self.assertFalse(mesh.paths(np.full(len(mass), np.nan), 0.05))

    def test_explicit_locations(self):
        original = card("1911.06660")
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            f = base / "test.yaml"
            f.write_text(yaml.safe_dump(dict(original, model="custom/test.onnx")))
            c = load_card(f)
            self.assertEqual(model_path(c, None, None), base / "custom/test.onnx")
            self.assertEqual(model_path(c, None, base), base / "test.onnx")
            self.assertEqual(
                model_path(c, base / "other.onnx", base), base / "other.onnx"
            )
            for field in ["workspace_file", "patchset_file"]:
                dest = base / (field + ".json")
                dest.write_bytes(Path(c[field]).read_bytes())
                c[field] = str(dest)
            c.pop("archive")
            self.assertEqual(pair(None, c)[2], pair(None, original)[2])

    def test_band_is_optional(self):
        d = card("1911.12606-EWKinos")
        ref = next(t for t in d["official"] if t["convention"] == "expected")
        report = dict(config=d, hashes={ref["file"]: ref["sha256"]}, versions={})
        self.assertEqual(atlas_band(d, report)["figure"], "14(c)")
        before = key_for(report)
        ref["band_file"] = "/missing/example.json"
        self.assertIsNone(atlas_band(d, report))
        self.assertTrue(report["warnings"])
        del ref["band_file"]
        self.assertIsNone(atlas_band(d, report))
        self.assertEqual(before, key_for(report))

    def test_bins(self):
        b = {"channels": [{"name": "A", "samples": [{"name": "bg", "data": [20, 10]}]}]}
        op = {
            "op": "add",
            "path": "/channels/0/samples/1",
            "value": {"name": "s", "data": [1, 2]},
        }
        _, signal = extract(b, {"patch": [op]})
        self.assertEqual(signal, {"A": [1, 2]})
        c = dict(
            obs_yields=[["A-1", 33], ["A-0", 14]],
            bkg_yields=[["A-0", 20], ["A-1", 10]],
            channels={"A": "CR"},
            remove_channels=[],
            x_min=[0, 0],
            CR_center="obs",
            signal_leakage_CR=True,
        )
        self.assertEqual(direction(signal, c), ([33, 14], [2, 1]))
        c["signal_leakage_CR"] = False
        self.assertEqual(direction(signal, c), ([33, 14], [0, 0]))

    def test_uncertainty(self):
        base = build_signal_modifiers([2.0, 3.0], 0.0)
        self.assertEqual([m["name"] for m in base], ["mu_SIG", "lumi"])
        mods = build_signal_modifiers([2.0, 3.0], 0.22)
        self.assertEqual(mods[:-1], base)
        np.testing.assert_allclose(mods[-1]["data"]["hi_data"], [2.44, 3.66])
        np.testing.assert_allclose(mods[-1]["data"]["lo_data"], [1.56, 2.34])

    def test_expected_bands(self):
        np.testing.assert_allclose(quantiles(0.0), 1.0)
        self.assertTrue(np.all(np.diff(quantiles(4.0)) > 0))
        # A band can cross a triangle without including any of its vertices.
        points = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
        lo = np.array([0.01, 0.11, 0.01])
        polys = list(polygons(points, np.array([[0, 1, 2]]), lo, lo + 0.02, 0.05))
        np.testing.assert_allclose(sorted(polys[0][:, 0]), [0.2, 0.2, 0.4, 0.4])

    def test_signal_metadata(self):
        with patch.object(sys, "path", [str(Path("../train").resolve()), *sys.path]):
            from olll_metadata import encode_sig_rel_unc

        self.assertEqual(encode_sig_rel_unc(), "0")
        for value in (0, 0.0, None, "null", "0.0"):
            self.assertEqual(encode_sig_rel_unc(value), "0")
        self.assertEqual(encode_sig_rel_unc("0.22"), "0.22")
        for value in (False, -1, float("nan")):
            with self.assertRaises(ValueError):
                encode_sig_rel_unc(value)

    def test_cache(self):
        report = dict(config={"analysis": "test"}, hashes={}, versions={})
        before = key_for(report)
        self.assertEqual(before, key_for(json.loads(json.dumps(report))))
        report["config"]["sig_rel_unc"] = None
        self.assertNotEqual(before, key_for(report))

    def test_adapter(self):
        class Fake:
            def predict(self, x, yields_are_signal_yields):
                assert not yields_are_signal_yields
                mu = x[0] - 10
                assert abs(x[1] - 3 - 2 * mu) < 1e-6
                out = {}
                for key in ["nll_exp", "nllA_exp", "nll_obs", "nllA_obs"]:
                    out[key + "_0"] = 0
                    out[key + "_1"] = (mu - 0.32) ** 2 if key == "nll_obs" else mu**2
                return out

        r = neural(Fake(), [10, 3], [1, 2], dict(x_min=[9, 1], x_max=[12, 4]))
        self.assertEqual(r["outside"], [1])
        self.assertAlmostEqual(r["profiles"]["obs"]["mu"], 0.32, places=4)
        self.assertAlmostEqual(r["profiles"]["A_obs"]["q"], 2)

    def test_no_overwrite(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "a"
            path.write_bytes(b"old")
            with self.assertRaises(FileExistsError):
                publish(path, b"new")
            self.assertEqual(path.read_bytes(), b"old")


class Paper(unittest.TestCase):
    def test_all_inputs(self):
        files = list(Path("cards").glob("*.yaml"))
        pairs = set()
        self.assertEqual(len(files), 9)
        for f in files:
            with self.subTest(card=f):
                d = card(f.stem)
                self.assertEqual(
                    {t["convention"] for t in d["official"]}, {"observed", "expected"}
                )
                for ref in d["official"]:
                    data = Path(ref["file"]).read_bytes()
                    self.assertEqual(digest(data), ref["sha256"])
                    self.assertEqual(json.loads(data)["doi"], ref["doi"])
                    self.assertEqual(ref.get("select", {}), d["select"])
                c = resolve(d, Path(d["model"]), [])
                b, p, h = pair(None, c)
                pairs.add(tuple(h.values()))
                rows = select_points(p, c, [])
                _, signal = extract(b, rows[0][1])
                direction(signal, c)
                if c["select"]:
                    self.assertTrue(
                        all(
                            all(row[k] == v for k, v in c["select"].items())
                            for row, _ in rows
                        )
                    )
                if f.stem == "1911.12606-EWKinos":
                    self.assertEqual(len(rows), 82)
                    self.assertTrue(
                        all(
                            sum(signal[n]) > 0
                            for n, t in c["channels"].items()
                            if t == "CR"
                        )
                    )
        self.assertEqual(len(pairs), 7)

    def test_wino_signs(self):
        """Keep the signed neutralino hypothesis aligned with the published figure."""
        for variant in ("", "-unc22"):
            name = "1911.12606-EWKinos" + variant
            for path, kind, figure, observed, expected in [
                (name, "WinoBino_noWeight", "14(c)", 6, 5),
                ("alternate/" + name + "-14b", "WinoBino_MllWeight", "14(b)", 4, 3),
            ]:
                d = card(path)
                self.assertEqual(d["select"], {"kind": kind})
                self.assertEqual(d["masses"], ["mN2", "mN1"])
                for ref in d["official"]:
                    self.assertEqual(ref["figure"], figure)
                    self.assertTrue(ref["delta_mass"])
                    self.assertEqual(ref["select"], d["select"])
                    number = {"observed": observed, "expected": expected}[
                        ref["convention"]
                    ]
                    table = json.loads(Path(ref["file"]).read_bytes())
                    self.assertEqual(
                        table["doi"], f"10.17182/hepdata.91374.v5/t{number}"
                    )
                    self.assertIn(
                        "&gt;0" if figure == "14(c)" else "&lt;0", table["description"]
                    )

    def test_stau(self):
        d = card("1911.06660")
        warnings = []
        c = resolve(dict(d, sig_rel_unc=0.22), Path(d["model"]), warnings)
        self.assertIn("0 overrides card 0.22", warnings[0])
        self.assertEqual(c["sig_rel_unc"], 0)
        b, p, _ = pair(None, c)
        self.assertEqual(len(select_points(p, c, [])), 57)
        full, signal = extract(b, select_points(p, c, [(120, 1)])[0][1])
        _, slopes = direction(signal, c)
        np.testing.assert_allclose(slopes, [9.8, 7.2], atol=0.05)
        model = matched(b, signal, c)
        self.assertEqual(len(model["channels"]), 2)
        self.assertEqual(len(full["channels"]), 5)
        for spec in [full, model]:
            result = direct(spec, True)
            workspace = pyhf.Workspace(spec)
            model = workspace.model()
            init = model.config.suggested_init()
            init[model.config.poi_index] = 0.0
            for data, key in [
                (workspace.data(model), "A_obs"),
                (model.expected_data(init), "A_exp"),
            ]:
                _, native = pyhf.infer.hypotest(
                    1.0, data, model, return_expected_set=True
                )
                np.testing.assert_allclose(
                    quantiles(result["profiles"][key]["q"]), native, atol=2e-4
                )
            for key, v in result["native"].items():
                self.assertAlmostEqual(result[key], v, delta=2e-4)

    def test_cli_resume_and_missing_reference(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            d = card("1911.06660")
            relocated = root / "my-network.onnx"
            relocated.write_bytes(Path(d["model"]).read_bytes())
            d["model"] = str(relocated)
            d["official"][0]["file"] = str(root / "absent.json")
            path = root / "card.yaml"
            path.write_text(yaml.safe_dump(d))
            cmd = [
                sys.executable,
                "validate.py",
                str(path),
                "--output-dir",
                tmp,
                "--resume",
                "--agent-help",
                "--mass",
                "100,1",
            ]
            for reuse in [0, 1]:
                subprocess.run(cmd, check=True, capture_output=True)
                report = json.loads((root / "report.json").read_text())
                self.assertEqual(report["reused_points"], reuse)
                self.assertFalse(report["failures"])
                self.assertEqual(report["reference_status"], "incomplete")
            missing = json.loads((root / "missing.json").read_text())["missing"]
            self.assertEqual(missing[0]["file"], d["official"][0]["file"])
            self.assertIn("download_inputs.py", missing[0]["command"])

    def test_archive(self):
        d = card("1911.06660")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with patch(
                "download_inputs.fetch",
                return_value=(DATA / "1911.06660.tar.gz").read_bytes(),
            ):
                download(d, root, True)
            self.assertTrue((root / d["analysis"] / d["workspace"]).is_file())
            (root / d["analysis"] / d["workspace"]).write_text("{}")
            with self.assertRaisesRegex(ValueError, "digest mismatch"):
                pair(root, d)
            with self.assertRaisesRegex(ValueError, "Unsafe"):
                unpack(root / "1911.06660.tar.gz", root, dict(d, workspace="../foo"))


if __name__ == "__main__":
    unittest.main()
