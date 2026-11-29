import copy
import hashlib
import json
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
EXPORTER = ROOT / "tools" / "export_submission_cpp_v3.py"
V19_MANIFEST = ROOT / "artifacts" / "phase16_case_manifest_v19.json"
V19_SOURCE_SHA256 = "9A940D50831F1A2FAAE7E3BF9435E588259C5868BDC784EAF0FDE1516F2696B7"
V20_MANIFEST = ROOT / "artifacts" / "phase17" / "manifest_rt_v2.json"
V20_SOURCE_SHA256 = "0D15F67DB48FB7AC678AC1216EF0BF26B4ECD84BC512F79D359D25EB36D2FAAF"


def export(manifest: dict, directory: Path) -> Path:
    config = directory / "manifest.json"
    output = directory / "source.cpp"
    config.write_text(json.dumps(manifest), encoding="utf-8")
    subprocess.run(
        [sys.executable, str(EXPORTER), "--manifest", str(config),
         "--output", str(output)],
        check=True, cwd=ROOT, capture_output=True, text=True,
    )
    return output


class ExportUnfoldTapsTests(unittest.TestCase):
    def test_v19_manifest_reexports_byte_identical_source(self) -> None:
        manifest = json.loads(V19_MANIFEST.read_text(encoding="utf-8"))
        with tempfile.TemporaryDirectory() as tmp:
            source = export(manifest, Path(tmp))
            digest = hashlib.sha256(source.read_bytes()).hexdigest().upper()
            self.assertEqual(digest, V19_SOURCE_SHA256)

    def test_learned_taps_are_exported_and_all_tokens_removed(self) -> None:
        manifest = json.loads(V19_MANIFEST.read_text(encoding="utf-8"))
        traj = manifest["cases"][3]["trajectories"][0]
        traj["g"] = [0.98 + 0.001 * index for index in range(50)]
        traj["beta"] = [0.317] * 50
        traj["tau_cls"] = [3.0, 2.9]
        traj["xi_cls"] = [1.01, 0.99]
        traj["beta_cls"] = [1.1, 0.9]
        with tempfile.TemporaryDirectory() as tmp:
            source = export(manifest, Path(tmp)).read_text(encoding="utf-8")
        self.assertNotIn("__", source)
        for name in (
            "g_values", "tau_cls_values", "xi_cls_values", "beta_cls_values",
            "TRAJ_4_0_G[STEPS]", "TRAJ_4_0_TAU_CLS[2]",
        ):
            self.assertIn(name, source)

    def test_validator_accepts_learned_tap_manifest(self) -> None:
        manifest = json.loads(V19_MANIFEST.read_text(encoding="utf-8"))
        traj = manifest["cases"][3]["trajectories"][0]
        traj["g"] = [0.98 + 0.001 * index for index in range(50)]
        traj["beta"] = [0.317] * 50
        traj["tau_cls"] = [3.0, 2.9]
        traj["xi_cls"] = [1.01, 0.99]
        traj["beta_cls"] = [1.1, 0.9]
        sys.path.insert(0, str(ROOT / "tools"))
        try:
            import validate_submission_v3 as validator
            _, errors = validator.validate_case(manifest["cases"][3], "case 4")
            self.assertEqual(errors, [])
        finally:
            sys.path.pop(0)

    def test_invalid_class_values_are_rejected(self) -> None:
        manifest = json.loads(V19_MANIFEST.read_text(encoding="utf-8"))
        traj = copy.deepcopy(manifest["cases"][3]["trajectories"][0])
        traj["tau_cls"] = [3.0]
        sys.path.insert(0, str(ROOT / "tools"))
        try:
            import export_submission_cpp_v3 as exporter
            with self.assertRaisesRegex(ValueError, "tau_cls must have 2 values"):
                exporter.validate_case(
                    {**manifest["cases"][3], "trajectories": [traj]}, "case 4"
                )
        finally:
            sys.path.pop(0)

    def test_v20_manifest_reexports_byte_identical_source(self) -> None:
        manifest = json.loads(V20_MANIFEST.read_text(encoding="utf-8"))
        with tempfile.TemporaryDirectory() as tmp:
            source = export(manifest, Path(tmp))
            digest = hashlib.sha256(source.read_bytes()).hexdigest().upper()
            self.assertEqual(digest, V20_SOURCE_SHA256)

    def test_shared_exact_selection_metric_is_exported(self) -> None:
        manifest = json.loads(V19_MANIFEST.read_text(encoding="utf-8"))
        manifest["cases"][6]["selection_metric"] = "shared_exact"
        with tempfile.TemporaryDirectory() as tmp:
            text = export(manifest, Path(tmp)).read_text(encoding="utf-8")
        self.assertIn("static double shared_exact_energy(", text)
        self.assertIn("int shared_exact_energy;", text)
        self.assertNotIn("__CASE_SELECTION_", text)

    def test_shared_exact_selection_is_per_case(self) -> None:
        manifest = json.loads(V19_MANIFEST.read_text(encoding="utf-8"))
        manifest["cases"][6]["selection_metric"] = "shared_exact"
        with tempfile.TemporaryDirectory() as tmp:
            text = export(manifest, Path(tmp)).read_text(encoding="utf-8")
        block = re.search(
            r"static const CaseConfig CASES\[\d+\] = \{(.*)\};", text
        ).group(1)
        entries = [item.strip() for item in block.split("}, {")]
        entries[0] = entries[0].lstrip("{").strip()
        entries[-1] = entries[-1].rstrip("}").strip()
        self.assertEqual(len(entries), len(manifest["cases"]))
        self.assertTrue(entries[6].endswith(", 1"))
        for index, entry in enumerate(entries):
            if index != 6:
                self.assertTrue(entry.endswith(", 0"), index)
        self.assertEqual(text.count("if (active->shared_exact_energy) {"), 2)

    def test_validator_accepts_shared_exact_selection_metric(self) -> None:
        manifest = json.loads(V19_MANIFEST.read_text(encoding="utf-8"))
        manifest["cases"][6]["selection_metric"] = "shared_exact"
        sys.path.insert(0, str(ROOT / "tools"))
        try:
            import validate_submission_v3 as validator
            summary, errors = validator.validate_case(manifest["cases"][6], "case 7")
        finally:
            sys.path.pop(0)
        self.assertEqual(errors, [])
        self.assertEqual(summary["selection_metric"], "shared_exact")

    def test_invalid_selection_metric_is_rejected(self) -> None:
        manifest = json.loads(V19_MANIFEST.read_text(encoding="utf-8"))
        manifest["cases"][6]["selection_metric"] = "bogus"
        sys.path.insert(0, str(ROOT / "tools"))
        try:
            import export_submission_cpp_v3 as exporter
            import validate_submission_v3 as validator
            with self.assertRaisesRegex(ValueError, "invalid selection_metric"):
                exporter.validate_case(manifest["cases"][6], "case 7")
            _, errors = validator.validate_case(manifest["cases"][6], "case 7")
            self.assertTrue(any("invalid selection_metric" in item for item in errors))
        finally:
            sys.path.pop(0)


if __name__ == "__main__":
    unittest.main()
