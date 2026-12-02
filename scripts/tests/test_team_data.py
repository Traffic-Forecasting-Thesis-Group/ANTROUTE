import hashlib
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
import zipfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from team_data import PartReader, PartWriter, digest, download, install, safe_path


class TeamDataTests(unittest.TestCase):
    def test_recovers_download_interrupted_after_last_byte(self):
        with tempfile.TemporaryDirectory() as folder:
            target = Path(folder) / "data.zip.001"
            partial = target.with_suffix(".001.partial")
            payload = b"complete downloaded asset"
            partial.write_bytes(payload)
            entry = {"bytes": len(payload), "sha256": hashlib.sha256(payload).hexdigest()}
            with patch("urllib.request.urlopen") as request:
                download("https://example.invalid/asset", target, entry)
                request.assert_not_called()
            self.assertEqual(target.read_bytes(), payload)

    def test_zip_spans_parts_and_supports_random_access(self):
        with tempfile.TemporaryDirectory() as folder:
            writer = PartWriter(Path(folder), "test", limit=97)
            payload = bytes(range(256)) * 4
            with zipfile.ZipFile(writer, "w") as archive:
                archive.writestr("traffic_system/data/test.bin", payload)
            writer.close()
            self.assertGreater(len(writer.paths), 2)
            self.assertTrue(all(path.stat().st_size <= 97 for path in writer.paths))
            with PartReader(writer.paths) as reader, zipfile.ZipFile(reader) as archive:
                self.assertEqual(archive.read("traffic_system/data/test.bin"), payload)

    def fixture(self, root):
        payload = b"saved observations\n" * 20
        writer = PartWriter(root, "test", limit=100)
        name = "traffic_system/data/live/raw/2026-11-21/1200_flow.json.gz"
        with zipfile.ZipFile(writer, "w") as archive:
            archive.writestr(name, payload)
        writer.close()
        bundle = {"files": {name: {"bytes": len(payload), "sha256": hashlib.sha256(payload).hexdigest()}},
                  "parts": [{"name": p.name, "bytes": p.stat().st_size, "sha256": digest(p)} for p in writer.paths]}
        return {"tag": "test", "repository": "example/test", "repository_files": {}, "groups": {"captures": bundle}}, payload, name

    def test_install_verifies_bytes_and_offline_recheck(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            manifest, payload, name = self.fixture(root)
            def copy_part(url, target, entry):
                target.write_bytes((root / entry["name"]).read_bytes())
            with patch("team_data.download", side_effect=copy_part):
                install(root, manifest)
            self.assertEqual((root / name).read_bytes(), payload)
            install(root, manifest, offline=True)
            (root / name).write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "Missing or changed"):
                install(root, manifest, offline=True)

    def test_configuration_mismatch_stops_before_download(self):
        with tempfile.TemporaryDirectory() as folder:
            manifest = {"repository_files": {"configs/policy.json": {"bytes": 1, "sha256": "bad"}}}
            with patch("team_data.download") as download:
                with self.assertRaisesRegex(ValueError, "Repository file differs"):
                    install(Path(folder), manifest)
                download.assert_not_called()

    def test_rejects_paths_outside_destination(self):
        with tempfile.TemporaryDirectory() as folder:
            for name in ("../secret", "/absolute", "C:/secret", "safe/../../secret", "..\\secret"):
                with self.subTest(name=name), self.assertRaises(ValueError):
                    safe_path(Path(folder), name)

    def test_extracted_checksum_mismatch_does_not_replace_local_data(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            manifest, _, name = self.fixture(root)
            target = root / name
            target.parent.mkdir(parents=True)
            target.write_bytes(b"local copy")
            manifest["groups"]["captures"]["files"][name]["sha256"] = "wrong"
            def copy_part(url, output, entry):
                output.write_bytes((root / entry["name"]).read_bytes())
            with patch("team_data.download", side_effect=copy_part):
                with self.assertRaisesRegex(ValueError, "Extracted checksum mismatch"):
                    install(root, manifest)
            self.assertEqual(target.read_bytes(), b"local copy")


if __name__ == "__main__":
    unittest.main()
