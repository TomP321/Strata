"""Check the seven-file recipe and the downloader without contacting Hugging Face."""
import hashlib
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import strata_weights as weights


class Mix128G(unittest.TestCase):
    def test_files(self):
        rows = weights.required()
        self.assertEqual(len(rows), 7)
        self.assertEqual(sum(r["bytes"] for r in rows.values()), 234_049_771_552)
        for i in range(1, 6):
            name = f"DeepSeek-V4.1-Flash-1214-abliterated-Mix-128G-{i:05d}-of-00005.gguf"
            self.assertEqual(rows[name]["path"], "Mix-128G/" + name)
            self.assertEqual(rows[name]["repo"], weights.GATED_REPO)
        self.assertEqual(rows["mmproj-DeepSeek-V4.1-Flash-1214-abliterated-BF16.gguf"]["component"], "vision")
        self.assertEqual(rows["dspark/dspark-DeepSeek-V4.1-Flash-1214-MXFP4.gguf"]["component"], "dspark")
        digest = weights.ROOT.parent / "docs/orcarouter-mix-128g.sha256"
        checksums = {s[66:]: s[:64] for s in digest.read_text().splitlines()}
        self.assertEqual(checksums, {name: row["sha256"] for name, row in rows.items()})

    def test_access_and_resume(self):
        data = b"GGUF fixture"
        row = dict(next(iter(weights.required().values())), bytes=len(data), sha256=hashlib.sha256(data).hexdigest())
        with tempfile.TemporaryDirectory() as tmp, patch("strata_weights.subprocess.run") as run:
            dst = Path(tmp) / "first.gguf"
            part = Path(tmp) / "first.gguf.part"
            part.write_bytes(data[:4])
            with patch.dict(os.environ, {"HF_TOKEN": ""}):
                with self.assertRaisesRegex(ValueError, "HF_TOKEN"):
                    weights.download(dst, row)
            with patch.dict(os.environ, {"HF_TOKEN": "invalid\nheader"}):
                with self.assertRaises(ValueError):
                    weights.download(dst, row)
            run.assert_not_called()

            def resume(cmd, *, input, env, check):
                self.assertNotIn("sample_value", " ".join(cmd))
                self.assertNotIn("HF_TOKEN", env)
                self.assertEqual(input, b"Authorization: Bearer sample_value\n")
                self.assertNotIn("--location-trusted", cmd)
                self.assertIn("@-", cmd)
                self.assertEqual(cmd[cmd.index("--continue-at") + 1], "-")
                self.assertEqual(part.read_bytes(), data[:4])
                with part.open("ab") as out:
                    out.write(data[4:])

            run.side_effect = resume
            with patch.dict(os.environ, {"HF_TOKEN": "sample_value"}):
                weights.download(dst, row)
            self.assertEqual(dst.read_bytes(), data)
            self.assertFalse(part.exists())
            with patch.dict(os.environ, {"HF_TOKEN": ""}):
                weights.download(dst, row)
            run.assert_called_once()

    def test_public_drafter(self):
        row = next(r for r in weights.required().values() if r["component"] == "dspark")
        with tempfile.TemporaryDirectory() as tmp, patch("strata_weights.subprocess.run") as run:
            dst = Path(tmp) / "draft.gguf"
            with patch.dict(os.environ, {"HF_TOKEN": "sample_value"}), self.assertRaises(ValueError):
                weights.download(dst, row)
            self.assertIsNone(run.call_args.kwargs["input"])
            self.assertNotIn("HF_TOKEN", run.call_args.kwargs["env"])
            self.assertNotIn("--header", run.call_args.args[0])
            self.assertFalse(dst.exists())


if __name__ == "__main__":
    unittest.main()
