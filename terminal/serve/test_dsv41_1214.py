"""Serve layer unit tests for DeepSeek-V4.1-Flash-1214-abliterated Mix-128G
- Verbatim official 1214 chat_template.jinja (tool_result blocks pass-through,
  content_blocks fallback, image placeholder guard in text & tool_result blocks)
- Parallel DSML tool calling (DsmlOutputParser) & thinking ON default
- Official sampling defaults (temperature=1.0, top_p=1.0)
- dsv41_kind direct-GGUF engine_args, DSpark predictor & DsPictures direct --mmproj support
- 20 + 20 trunk placement with the DSpark blocks on CUDA0
- strata.py expert profile & run config
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import struct
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

from serve import ds_pictures, dsml, dsv41_kind, frontend, toolformat  # noqa: E402
from serve.server_parts.http_api import MODEL_CARD_SAMPLING, model_card_sampling  # noqa: E402


def launcher_file() -> Path | None:
    """strata.py stays in the repository, either beside this server or in a folder above it."""
    for parent in Path(__file__).resolve().parents:
        for folder in (parent, parent / "terminal"):
            if (folder / "strata.py").is_file() and (folder / "recipe/deepseek-1214.json").is_file():
                return folder / "strata.py"
    return None


LAUNCHER = launcher_file()


class Official1214TemplateAndDsml(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tpl = frontend.ChatTemplate(dsml.FIXTURE_TEMPLATE)

    def test_template_detected_as_dsml_with_parallel_tool_caps(self):
        self.assertEqual(toolformat.tool_format(self.tpl.source), "dsml")
        self.assertIs(frontend.parser_for_template(self.tpl.source), dsml.DsmlOutputParser)
        self.assertTrue(self.tpl.caps["supports_tools"])
        self.assertTrue(self.tpl.caps["supports_tool_calls"])
        self.assertTrue(self.tpl.caps["supports_parallel_tool_calls"])
        self.assertTrue(self.tpl.caps["supports_system_role"])
        self.assertTrue(self.tpl.caps["supports_preserve_reasoning"])
        self.assertTrue(dsml.v41_template_ok(self.tpl.source))

    def test_1214_update1_tool_result_blocks_pass_through(self):
        msgs = [
            {"role": "user", "content": "Inspect screenshot"},
            {"role": "assistant", "content": "", "tool_calls": [{"id": "c1", "function": {"name": "snap", "arguments": {}}}]},
            {"role": "tool", "tool_call_id": "c1", "content": [
                {"type": "text", "text": "Captured view"},
                {"type": "image"},
            ]},
        ]
        rendered = self.tpl.render(msgs, add_generation_prompt=True)
        self.assertIn("<tool_result>Captured view\n\n<｜deepseek_image｜></tool_result>", rendered)
        self.assertTrue(rendered.endswith("<｜Assistant｜><think>"))

    def test_1214_update2_content_blocks_fallback(self):
        msgs = [
            {"role": "system", "content_blocks": [{"type": "text", "text": "Sys block text"}]},
            {"role": "user", "content_blocks": [{"type": "text", "text": "User block text"}]},
            {"role": "assistant", "content_blocks": [{"type": "text", "text": "Assistant block text"}]},
            {"role": "tool", "tool_call_id": "c2", "content_blocks": [{"type": "text", "text": "Tool block text"}]},
        ]
        rendered = self.tpl.render(msgs, add_generation_prompt=True)
        self.assertIn("Sys block text", rendered)
        self.assertIn("User block text", rendered)
        self.assertIn("Assistant block text", rendered)
        self.assertIn("<tool_result>Tool block text</tool_result>", rendered)

    def test_1214_update3_image_placeholder_guard(self):
        with self.assertRaises(frontend.TemplateRequestError):
            self.tpl.render([{"role": "user", "content": [{"type": "text", "text": "bad <｜deepseek_image｜>"}]}])
        with self.assertRaises(frontend.TemplateRequestError):
            self.tpl.render([
                {"role": "user", "content": "hi"},
                {"role": "tool", "tool_call_id": "c1", "content": [{"type": "text", "text": "sneaky <｜deepseek_image｜>"}]},
            ])

    def test_max_effort_in_run_config_and_saved_settings(self):
        from serve.server_parts.http_api import clean_shared_defaults, load_shared_settings

        expected = {"reasoning_effort": "max"}
        for word in ("max", "xhigh"):
            self.assertEqual(clean_shared_defaults({"reasoning_effort": word}, dsv41=True), expected)
        with self.assertRaises(ValueError):
            clean_shared_defaults({"reasoning_effort": "bogus"}, dsv41=True)
        with self.assertRaises(ValueError):
            clean_shared_defaults(expected)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "settings.json"
            path.write_text('{"reasoning_effort":"max"}', encoding="utf-8")
            self.assertEqual(load_shared_settings(path, dsv41=True), expected)
        rendered = self.tpl.render([{"role": "user", "content": "hi"}], add_generation_prompt=True, **expected)
        self.assertIn("Reasoning Effort: 100", rendered)

    def test_thinking_on_default_and_effort_levels(self):
        out_default = self.tpl.render([{"role": "user", "content": "hi"}], add_generation_prompt=True)
        self.assertIn("Reasoning Effort: 75", out_default)
        self.assertTrue(out_default.endswith("<｜Assistant｜><think>"))
        out_none = self.tpl.render([{"role": "user", "content": "hi"}], reasoning_effort="none", add_generation_prompt=True)
        self.assertTrue(out_none.endswith("<｜Assistant｜></think>"))
        out_max = self.tpl.render([{"role": "user", "content": "hi"}], reasoning_effort="max", add_generation_prompt=True)
        self.assertIn("Reasoning Effort: 100", out_max)

        frontend.use_family("deepseek41")
        try:
            self.assertEqual(frontend.effort_kwargs("low"), {"reasoning_effort": "low"})
            self.assertEqual(frontend.effort_kwargs("medium"), {"reasoning_effort": "medium"})
            self.assertEqual(frontend.effort_kwargs("high"), {"reasoning_effort": "high"})
            self.assertEqual(frontend.effort_kwargs("max"), {"reasoning_effort": "max"})
            self.assertEqual(frontend.effort_kwargs("none"), {"enable_thinking": False})
            self.assertEqual(frontend.effort_kwargs(88), {"reasoning_effort": 88})
        finally:
            frontend.use_family(None)

    def test_parallel_dsml_tool_call_parsing(self):
        tools = [
            {"name": "get_weather", "parameters": {"type": "object", "properties": {"city": {"type": "string"}, "days": {"type": "integer"}}}},
            {"name": "get_time", "parameters": {"type": "object", "properties": {"tz": {"type": "string"}}}},
        ]
        parser = dsml.DsmlOutputParser(thinking=True, tools=tools)
        stream = (
            "Checking both.\n</think>\n"
            "<｜DSML｜ calls>\n"
            '<｜DSML｜ invoke name="get_weather">\n'
            '<｜DSML｜ parameter name="city" string="true">Zagreb</｜DSML｜ parameter>\n'
            '<｜DSML｜ parameter name="days" string="false">3</｜DSML｜ parameter>\n'
            "</｜DSML｜ invoke>\n"
            '<｜DSML｜ invoke name="get_time">\n'
            '<｜DSML｜ parameter name="tz" string="true">CET</｜DSML｜ parameter>\n'
            "</｜DSML｜ invoke>\n"
            "</｜DSML｜ calls>"
        )
        events = []
        for i in range(0, len(stream), 7):
            events.extend(parser.feed(stream[i:i + 7]))
        events.extend(parser.finish("stop"))
        calls = [ev.call for ev in events if ev.kind == "tool_call"]
        self.assertEqual(len(calls), 2)
        self.assertEqual(calls[0].name, "get_weather")
        self.assertEqual(calls[0].arguments, {"city": "Zagreb", "days": 3})
        self.assertEqual(calls[1].name, "get_time")
        self.assertEqual(calls[1].arguments, {"tz": "CET"})


class Dsv41SamplingKindAndVision(unittest.TestCase):
    @staticmethod
    def companion_config(root: Path) -> dict:
        from strata_control import dsv41_family as fam

        m, mm, ds = root / fam.MODEL_FILE, root / fam.MMPROJ_FILE, root / fam.DSPARK_FILE
        ds.parent.mkdir()
        for f in (m, mm, ds):
            f.write_bytes(b"GGUF")
        return {
            "arch": "deepseek41", "model_name": fam.MODEL_ID, "exe": "strata-dsv41",
            "args": ["--model", str(m), "--max-context", "1048576", "--gpus", "0,1", "--dspark-gguf", str(ds),
                     "--mmproj", str(mm), "--vision-mode", "gpu", "--vision-resident"],
            "user_args": ["--experts", "6"], "mtp": True, "drafting": "auto", "dsv41_dspark": str(ds),
            "dsv41_engram": str(root / fam.ENGRAM_DIR), "env": {"DS4_EXPERT_OVERLAY": str(root / fam.EXPERT_FILE)},
        }

    def test_only_the_1214_family_is_installed(self):
        from strata_control import dsv41_family as fam

        control = ROOT / "strata_control"
        self.assertEqual(sorted(p.name for p in control.glob("*_family.py")), ["dsv41_family.py"])
        self.assertEqual(dsv41_kind.MODEL_IDS, ("deepseek-v4.1-flash-1214-abliterated-mix-128g",))
        self.assertEqual(fam.MODEL_NAME, "DeepSeek-V4.1-Flash-1214-abliterated")
        self.assertEqual(fam.DEFAULT_BUILD, "Mix-128G")
        self.assertEqual(fam.MODEL_FILE, "DeepSeek-V4.1-Flash-1214-abliterated-Mix-128G-00001-of-00005.gguf")
        self.assertEqual(fam.MMPROJ_FILE, "mmproj-DeepSeek-V4.1-Flash-1214-abliterated-BF16.gguf")
        self.assertEqual(fam.DSPARK_FILE, "dspark/dspark-DeepSeek-V4.1-Flash-1214-MXFP4.gguf")
        for name in ("models.py", "feed_models.py", "profiles.py", "presets.py", "recipes.py"):
            self.assertFalse((control / name).exists(), name)

    def test_device_placement_uses_only_the_final_complete_trunk(self):
        report = ("ds4: CUDA0 layers [0, 19]: weights 2.81 GB, experts 11.75 GB\n"
                  "ds4: CUDA1 layers [20, 39] + head: weights 3.05 GB, experts 11.99 GB\n")
        stages = dsv41_kind.layer_stages(report + "ds4: loaded\n" + report + "READY\n")
        self.assertEqual([(s["engine_ordinal"], s["layer_start"], s["layer_end"]) for s in stages],
                         [(0, 0, 19), (1, 20, 39)])
        for bad in (report.splitlines()[0], report.replace("CUDA1", "CUDA0"), report.replace("19]", "42]"),
                    report.replace("20,", "21,"), report.replace("39]", "38]"), report.replace(" + head", "")):
            self.assertEqual(dsv41_kind.layer_stages(report + "ds4: loaded\n" + bad), [])

    def test_dspark_needs_a_sidecar_and_a_successful_start(self):
        argv = ["--dspark-gguf", "draft.gguf"]
        log = "ds4: loaded dspark=yes\n"
        self.assertTrue(dsv41_kind.dspark_active(argv, log))
        self.assertFalse(dsv41_kind.dspark_active([], log))
        self.assertFalse(dsv41_kind.dspark_active(argv, ""))
        for marker in ("ds4: DSpark not loaded: failed", "ds4: loaded dspark=no"):
            self.assertFalse(dsv41_kind.dspark_active(argv, log + marker))
        for value in ("none", "off"):
            self.assertFalse(dsv41_kind.dspark_active(argv + ["--dspark", value], log))

    def test_dspark_slots_use_both_cards_and_count_the_draft_blocks_once(self):
        log = ("ds4: loaded dspark=yes\n"
               "ds4: CUDA0 layers [0, 42]: weights 2.81 GB, experts 11.75 GB (894 of 8064 in VRAM)\n"
               "ds4: CUDA1 layers [20, 39] + head: weights 3.05 GB, experts 11.99 GB (1084 of 7680 in VRAM)\n")
        counters = {"expert_slots": 1594, "cpu_experts": 13766}
        self.assertEqual(dsv41_kind.dspark_slots(log, counters), 1978)
        for other in ({"expert_slots": 1978}, {"cpu_experts": 13765}):
            self.assertIsNone(dsv41_kind.dspark_slots(log, {**counters, **other}))
        for incomplete in ("", log.split("CUDA1")[0], log.replace("8064", "7680")):
            self.assertIsNone(dsv41_kind.dspark_slots(incomplete, counters))

    def test_device_placement_reports_the_trunk_beside_the_dspark_blocks(self):
        report = ("ds4: CUDA0 layers [0, 42]: weights 2.81 GB, experts 11.75 GB (894 of 8064 in VRAM)\n"
                  "ds4: CUDA1 layers [20, 39] + head: weights 3.05 GB, experts 11.99 GB (1084 of 7680 in VRAM)\n")

        def placed(log):
            return [(s["engine_ordinal"], s["layer_start"], s["layer_end"]) for s in dsv41_kind.layer_stages(log)]

        trunk = [(0, 0, 19), (1, 20, 39)]
        for marker in ("ds4: DSpark experts (3 blocks of 128)\n", "ds4: loaded dspark=yes\n"):
            for log in (marker + report, report + marker, report + marker + report + "READY\n"):
                self.assertEqual(placed(log), trunk)
            for bad in (report.splitlines()[0], report.replace("CUDA1", "CUDA0"), report.replace(" + head", ""),
                        report.replace("42]", "41]"), report.replace("42]", "43]"), report.replace("42]", "19]"),
                        report.replace("[0,", "[1,"), report.replace("[20,", "[21,"), report.replace("39]", "38]"),
                        report.replace("8064", "7680"), report.replace("7680", "8064"),
                        report.replace("894 of 8064", "8065 of 8064"), report.replace("894 of 8064", "894/8064"),
                        report.replace(" (894 of 8064 in VRAM)", ""), report.replace(" (1084 of 7680 in VRAM)", "")):
                with self.subTest(marker=marker, bad=bad):
                    self.assertEqual(placed(marker + report + "ds4: loaded\n" + bad), [])
        # The wide range needs a DSpark marker. A trunk of 20 + 20 with its own totals stands alone.
        for log in (report, "ds4: loaded dspark=no\n" + report):
            self.assertEqual(placed(log), [])
        self.assertEqual(placed(report.replace("42]", "19]").replace("8064", "7680")), trunk)

    def test_official_sampling_defaults(self):
        self.assertEqual(MODEL_CARD_SAMPLING["deepseek41"]["thinking"], {"temperature": 1.0, "top_p": 1.0})
        self.assertEqual(model_card_sampling("deepseek41", True), {"temperature": 1.0, "top_p": 1.0})
        self.assertEqual(model_card_sampling("deepseek41", False), {"temperature": 1.0, "top_p": 1.0})

    def test_kind_1214_companions(self):
        from strata_control import dsv41_family as fam

        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            cfg = self.companion_config(root)
            m, mm, ds = root / fam.MODEL_FILE, root / fam.MMPROJ_FILE, root / fam.DSPARK_FILE
            self.assertTrue(dsv41_kind.is_dsv41(cfg))
            self.assertTrue(dsv41_kind.is_dsv41_model_path(m))
            self.assertFalse(dsv41_kind.is_dsv41_model_path(ds))
            argv = dsv41_kind.engine_args(cfg, announce=False)
            self.assertEqual(argv.count("--dspark-gguf"), 1)
            self.assertEqual(argv[argv.index("--dspark-gguf") + 1], str(ds))
            self.assertEqual(argv[argv.index("--mmproj") + 1], str(mm))
            self.assertEqual(argv[argv.index("--vision-mode") + 1], "gpu")
            self.assertIn("--vision-resident", argv)
            self.assertEqual(argv.count("--engram"), 1)
            self.assertEqual(argv[argv.index("--engram") + 1], str(root / fam.ENGRAM_DIR))
            for flag in ("--dspark", "--pack", "--vision", "--vision-lazy"):
                self.assertNotIn(flag, argv)
            for change in ({"model_name": "other"}, {"mtp": False}, {"drafting": "off"},
                           {"dsv41_engram": str(root)}, {"env": {}}, {"env": {"DS4_EXPERT_OVERLAY": "other.gguf"}},
                           {"env": {**cfg["env"], "DS4_EXPERT_TRACE": "routes.bin"}},
                           {"dsv41_dspark": str(root / ds.name)}, {"args": ["--model", "other.gguf"]}):
                with self.assertRaises(ValueError):
                    dsv41_kind.engine_args({**cfg, **change}, announce=False)

            # DsPictures works directly with --mmproj (no --pack needed)
            pics = ds_pictures.DsPictures.from_config({**cfg, "args": argv})
            self.assertIsNotNone(pics)
            self.assertEqual(pics.image_token, 129264)
            # Dynamic image_token override takes precedence when resolved from tokenizer/engine
            pics_dyn = ds_pictures.DsPictures.from_config({**cfg, "args": argv}, image_token=129264)
            self.assertEqual(pics_dyn.image_token, 129264)
            # Direct-GGUF pre-tokenizer "joyai-llm" maps to deepseek3 sequence rule
            import strata_tokenizer as st_tok
            self.assertEqual(st_tok.pre_tokenizer_kind("joyai-llm"), "deepseek3")

    def test_kind_refuses_other_companions_and_repeated_flags(self):
        from strata_control import dsv41_family as fam

        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            cfg = self.companion_config(root)

            def refused(**change):
                with self.subTest(change=change), self.assertRaises(ValueError):
                    dsv41_kind.engine_args({**cfg, **change}, announce=False)

            # Each companion has one name and one place under the model directory.
            for flag, name in (("--model", fam.DSPARK_FILE), ("--dspark-gguf", Path(fam.DSPARK_FILE).name),
                               ("--mmproj", "mmproj-DeepSeek-V4.1-Flash-1214-BF16.gguf")):
                args = list(cfg["args"])
                args[args.index(flag) + 1] = str(root / name)
                refused(args=args)
            for flag in ("--dspark-gguf", "--mmproj"):
                at = cfg["args"].index(flag)
                refused(args=cfg["args"][:at] + cfg["args"][at + 2:])
            refused(args=[arg for arg in cfg["args"] if arg != "--vision-resident"])

            dspark = cfg["dsv41_dspark"]
            for extra in (["--dspark-gguf", dspark], [f"--dspark-gguf={dspark}"], ["--dspark-gguf=other.gguf"],
                          ["--mmproj=other.gguf"], ["--gpus=1,0"], ["--vision-mode=cpu"], ["--vision-resident=0"],
                          ["--dspark", "auto"], ["--dspark=off"], ["--engram", str(root)], [f"--engram={root}"],
                          ["--pack", str(root)], [f"--pack={root}"], ["--vision", str(root)], ["--vision-lazy"]):
                refused(args=cfg["args"] + extra)
                refused(user_args=cfg["user_args"] + extra)


@unittest.skipUnless(LAUNCHER, "strata.py is outside this server tree")
class LauncherProfileAndRunConfig(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Both helpers belong to setup. The functions under test only read the recipe folder.
        helpers = {name: mock.MagicMock() for name in ("tools.strata_runtime", "tools.strata_weights")}
        spec = importlib.util.spec_from_file_location("strata_launcher", LAUNCHER)
        cls.strata = importlib.util.module_from_spec(spec)
        with mock.patch.dict(sys.modules, helpers):
            spec.loader.exec_module(cls.strata)
        trunk = [[layer * 384 + expert for expert in range(384)] for layer in range(40)]
        draft = [[expert + 1 for expert in range(128)] + [0] * 256 for _ in range(3)]
        cls.scores = trunk + draft
        cls.profile = b"".join(struct.pack("<384I", *row) for row in cls.scores)
        cls.digest = hashlib.sha256(cls.profile).hexdigest()

    def test_profile_packs_40_trunk_rows_and_3_draft_rows(self):
        with tempfile.TemporaryDirectory() as d, mock.patch.object(self.strata, "RECIPE", Path(d)):
            path = Path(d) / "expert-scores.json"
            path.write_text(json.dumps(self.scores), encoding="utf-8")
            data = self.strata.expert_profile(self.digest)
            self.assertEqual(data, self.profile)
            self.assertEqual(len(data), 43 * 384 * 4)
            with self.assertRaisesRegex(ValueError, "1214 profile"):
                self.strata.expert_profile("0" * 64)
            live = self.scores[-1][:128]
            for rows, reason in ((self.scores[:40], "43 rows"), (self.scores + self.scores[-1:], "43 rows"),
                                 (self.scores[:-1] + [live], "43 rows"),
                                 (self.scores[:-1] + [live + [1] + [0] * 255], "zero pads")):
                path.write_text(json.dumps(rows), encoding="utf-8")
                with self.subTest(rows=len(rows), reason=reason), self.assertRaisesRegex(ValueError, reason):
                    self.strata.expert_profile(self.digest)

    def test_run_config_names_the_mix_128g_files_and_the_predictor(self):
        from strata_control import dsv41_family as fam

        recipe = {
            "model_name": fam.MODEL_ID, "arch": fam.ARCH, "context": fam.DEFAULT_CONTEXT, "parallel": 1,
            "max_output_tokens": fam.MAX_OUTPUT_TOKENS, "gpu": [0, 1], "reasoning_effort": "max",
            "mtp": True, "drafting": "auto", "dsv41_vision_device": "gpu", "ui_vision_enabled": True,
            "env": {"DS4_SPLIT": "20,20", "DS4_COPY_NUMA": "2"}, "profile_sha256": self.digest,
            "user_args": ["--cpu-threads", "12", "--expert-profile", "{profile}", "--experts", "6"],
        }
        with tempfile.TemporaryDirectory() as d, mock.patch.object(self.strata, "RECIPE", Path(d)):
            root = Path(d)
            base = root / "models"
            (root / "expert-scores.json").write_text(json.dumps(self.scores), encoding="utf-8")
            (root / "deepseek-1214.json").write_text(json.dumps(recipe), encoding="utf-8")
            for nodes, workers in ((2, 12), (1, 14)):
                cfg = self.strata.run_config(base, root, root, nodes, workers)
                self.assertEqual(cfg["drafting"], "auto")
                self.assertIs(cfg["mtp"], True)
                self.assertEqual(cfg["dsv41_dspark"], str(base / fam.DSPARK_FILE))
                self.assertTrue(Path(cfg["dsv41_dspark"]).is_absolute())
                self.assertEqual(cfg["dsv41_mmproj"], str(base / fam.MMPROJ_FILE))
                self.assertEqual(cfg["dsv41_engram"], str(base / fam.ENGRAM_DIR))
                self.assertEqual(cfg["env"]["DS4_EXPERT_OVERLAY"], str(base / fam.EXPERT_FILE))
                self.assertEqual(cfg["env"]["DS4_COPY_NUMA"], str(nodes))
                argv = dsv41_kind.engine_args(cfg, announce=False)
                self.assertEqual(argv[argv.index("--model") + 1], str(base / fam.MODEL_FILE))
                self.assertEqual(argv.count("--dspark-gguf"), 1)
                self.assertEqual(argv[argv.index("--dspark-gguf") + 1], cfg["dsv41_dspark"])
                self.assertEqual(argv[argv.index("--cpu-threads") + 1], str(workers))
                self.assertNotIn("--dspark", argv)
                self.assertEqual(argv.count("--engram"), 1)
                self.assertEqual(argv[argv.index("--engram") + 1], cfg["dsv41_engram"])
            self.assertEqual((root / "expert-profile.bin").read_bytes(), self.profile)
            for nodes, workers in ((2, 13), (3, 12)):
                with self.assertRaises(ValueError):
                    self.strata.run_config(base, root, root, nodes, workers)
            for change in ({"model_name": "other"}, {"mtp": False}, {"drafting": "off"},
                           {"dsv41_vision_device": "cpu"}, {"ui_vision_enabled": False}):
                (root / "deepseek-1214.json").write_text(json.dumps({**recipe, **change}), encoding="utf-8")
                with self.assertRaises(ValueError):
                    self.strata.run_config(base, root, root, 2, 12)


if __name__ == "__main__":
    unittest.main()
