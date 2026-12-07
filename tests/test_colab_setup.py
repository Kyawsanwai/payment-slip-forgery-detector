"""Unit tests for Google Colab training CLI, safe archive staging, and notebook structure."""

from __future__ import annotations

import io
import json
from pathlib import Path
import subprocess
import sys
import tarfile
import tempfile
import unittest
import zipfile

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.train import STAGE_MARKER, extract_archive_safely, last_checkpoint_path


class TestColabSetup(unittest.TestCase):
    def test_extract_zip_and_idempotency(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            archive = tmp_path / "dataset.zip"
            dest = tmp_path / "staged"
            with zipfile.ZipFile(archive, "w") as zf:
                zf.writestr("images/slip_001.png", b"fake-png-bytes")

            out = extract_archive_safely(archive, dest)
            self.assertEqual(out, dest.resolve())
            self.assertTrue((dest / "images" / "slip_001.png").exists())
            self.assertTrue((dest / STAGE_MARKER).exists())

            # Second call should short-circuit via STAGE_MARKER even if archive is removed
            archive.unlink()
            self.assertEqual(extract_archive_safely(archive, dest), dest.resolve())

    def test_extract_tar_gz_and_reject_traversal(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            good_tar = tmp_path / "good.tar.gz"
            with tarfile.open(good_tar, "w:gz") as tf:
                payload = b"hello"
                info = tarfile.TarInfo("masks/slip_001.png")
                info.size = len(payload)
                tf.addfile(info, io.BytesIO(payload))

            dest = tmp_path / "staged_tar"
            extract_archive_safely(good_tar, dest)
            self.assertTrue((dest / "masks" / "slip_001.png").exists())

            bad_zip = tmp_path / "bad.zip"
            with zipfile.ZipFile(bad_zip, "w") as zf:
                zf.writestr("../evil.txt", b"boom")
            with self.assertRaises(ValueError):
                extract_archive_safely(bad_zip, tmp_path / "bad_zip_dest")

            bad_tar = tmp_path / "bad.tar.gz"
            with tarfile.open(bad_tar, "w:gz") as tf:
                payload = b"boom"
                info = tarfile.TarInfo("../evil.txt")
                info.size = len(payload)
                tf.addfile(info, io.BytesIO(payload))
            with self.assertRaises(ValueError):
                extract_archive_safely(bad_tar, tmp_path / "bad_tar_dest")

    def test_train_cli_help_and_last_checkpoint_path(self) -> None:
        proc = subprocess.run(
            [sys.executable, str(ROOT / "scripts" / "train.py"), "--help"],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)
        for flag in ("--resume", "--init-from", "--stage-archive", "--no-amp", "--seed", "--arch"):
            self.assertIn(flag, proc.stdout)
        self.assertEqual(
            last_checkpoint_path(Path("checkpoints/proposed_dual_stream.pt")),
            Path("checkpoints/proposed_dual_stream_last.pt"),
        )

    def test_colab_notebook_valid_and_complete(self) -> None:
        nb_path = ROOT / "notebooks" / "colab_training.ipynb"
        nb = json.loads(nb_path.read_text(encoding="utf-8"))
        self.assertEqual(nb.get("nbformat"), 4)
        joined = "\n".join("".join(c.get("source", [])) for c in nb.get("cells", []))
        for required in (
            "/content/drive",
            "/content/datasets",
            "--resume",
            "baseline1_resnet18",
            "baseline2_unet",
            "proposed_dual_stream",
        ):
            self.assertIn(required, joined)


if __name__ == "__main__":
    unittest.main()
