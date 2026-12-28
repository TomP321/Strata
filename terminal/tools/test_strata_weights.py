"""Check the nine-file recipe and the downloader without contacting Hugging Face."""
import hashlib
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import strata_experts as experts
import strata_weights as weights


class Mix128G(unittest.TestCase):
    def test_files(self):
        rows = weights.required()
        self.assertEqual(len(rows), 9)
        self.assertEqual(sum(r["bytes"] for r in rows.values()), 333_920_631_368)
        for i in (1, 3, 4, 5):
            name = f"DeepSeek-V4.1-Flash-1214-abliterated-Mix-128G-{i:05d}-of-00005.gguf"
            self.assertEqual(rows[name]["path"], "Mix-128G/" + name)
            self.assertEqual(rows[name]["repo"], weights.GATED_REPO)
        self.assertEqual(rows["mmproj-DeepSeek-V4.1-Flash-1214-abliterated-BF16.gguf"]["component"], "vision")
        self.assertEqual(rows["dspark/dspark-DeepSeek-V4.1-Flash-1214-MXFP4.gguf"]["component"], "dspark")
        self.assertFalse(any("-00002-of-00005" in name for name in rows))
        for i in (47, 48):
            item = rows[f"engram-1214-mxfp8/model-{i:05d}-of-00048.safetensors"]
            self.assertEqual(item["repo"], "deepseek-ai/DeepSeek-V4.1-Flash-1214")
            self.assertEqual(item["component"], "engram")
        expert, = [name for name, row in rows.items() if row["component"] == "experts"]
        self.assertEqual(expert, "experts-256g/" + rows[expert]["sha256"] + ".gguf")
        header, pieces = weights.expert_layout(rows[expert])
        self.assertTrue(header.startswith(b"GGUF"))
        self.assertEqual(len(pieces), 1314)
        self.assertEqual(len(header) + sum(r[2] for r in pieces), 7_393_072_832)
        with self.assertRaisesRegex(ValueError, "offsets"):
            weights.expert_layout(dict(rows[expert], ranges_sha256="0" * 64))
        digest = weights.ROOT.parent / "docs/orcarouter-mix-128g.sha256"
        checksums = {s[66:]: s[:64] for s in digest.read_text().splitlines()}
        self.assertEqual(checksums, {name: row["sha256"] for name, row in rows.items()})

    def test_selected_experts(self):
        layers = experts.read_layers()
        for gpu, count in enumerate((170, 228)):
            self.assertEqual(sum(len(row["ids"]) for row in layers if row["gpu"] == gpu), count)
        native = [row for row in layers if row["selected"] == ["MXFP4"] * 3]
        self.assertEqual(sum(len(row["ids"]) for row in native), 121)
        self.assertEqual(sum(len(row["field"]) for row in native), 51)
        self.assertEqual(sum(len(row["field"]) for row in native if row["base"][2] == "IQ2_XXS"), 10)

    def test_recurring_experts(self):
        layers = experts.read_layers()
        expected = {
            (2, 315): ["IQ2_S", "IQ2_S", "IQ3_XXS"],
            (3, 325): ["IQ2_S", "IQ2_S", "IQ3_XXS"],
            (4, 156): ["IQ3_XXS", "IQ3_XXS", "IQ2_S"],
            (11, 35): ["IQ3_XXS"] * 3,
            (14, 146): ["IQ3_XXS"] * 3,
            (20, 19): ["IQ3_XXS", "IQ3_XXS", "MXFP4"],
        }
        actual = {(row["layer"], i): row["selected"] for row in layers for i in row["recurring"]}
        self.assertEqual(actual, expected)
        for layer, _ in expected:
            self.assertEqual(layers[layer]["base"], ["IQ1_S"] * 3)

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

    def test_range_response(self):
        data = b"one matrix"
        row = next(r for r in weights.required().values() if r["component"] == "experts")
        digest = hashlib.sha256(data).hexdigest()
        with patch("strata_weights.subprocess.run") as run, patch.dict(os.environ, {"HF_TOKEN": "sample_value"}):
            run.return_value.stdout = data + b"206"
            self.assertEqual(weights.matrix(row, 4, 3, len(data), digest), data)
            cmd = run.call_args.args[0]
            self.assertNotIn("sample_value", " ".join(cmd))
            self.assertNotIn("HF_TOKEN", run.call_args.kwargs["env"])
            self.assertEqual(cmd[cmd.index("--range") + 1], "3-12")
            self.assertEqual(cmd[cmd.index("--max-filesize") + 1], "10")
            self.assertIn("Mix-256G-00004-of-00007.gguf", cmd[-1])
            for bad in (data + b"200", data[:-1] + b"206", data.upper() + b"206"):
                run.return_value.stdout = bad
                with self.assertRaisesRegex(ValueError, "exact matrix"):
                    weights.matrix(row, 4, 3, len(data), digest)

    def test_resume_experts(self):
        header, a, b = b"GGUF", b"first", b"second"
        data = header + a + b
        row = dict(component="experts", bytes=len(data), sha256=hashlib.sha256(data).hexdigest())
        first = (3, 0, len(a), hashlib.sha256(a).hexdigest())
        second = (4, 10, len(b), hashlib.sha256(b).hexdigest())
        with (tempfile.TemporaryDirectory() as tmp,
              patch.object(weights, "expert_layout", return_value=(header, [first, second])),
              patch.object(weights, "matrix", return_value=b) as read):
            dst = Path(tmp) / "experts.gguf"
            part = Path(tmp) / "experts.gguf.part"
            for damaged in (header + a + b[:2], header + a + b.upper()):
                part.write_bytes(damaged)
                weights.download(dst, row)
                read.assert_called_once_with(row, *second)
                read.reset_mock()
                self.assertEqual(dst.read_bytes(), data)
                self.assertFalse(part.exists())
                dst.unlink()
            part.write_bytes(header + a)
            read.return_value = b.upper()
            with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                weights.download(dst, row)
            self.assertFalse(dst.exists())
            self.assertTrue(part.exists())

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
