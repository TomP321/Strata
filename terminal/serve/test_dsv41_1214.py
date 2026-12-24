"""Serve layer unit tests for DeepSeek-V4.1-Flash-1214:
- Verbatim official 1214 chat_template.jinja (tool_result blocks pass-through,
  content_blocks fallback, image placeholder guard in text & tool_result blocks)
- Parallel DSML tool calling (DsmlOutputParser) & thinking ON default
- Official sampling defaults (temperature=1.0, top_p=1.0)
- dsv41_kind direct-GGUF engine_args & DsPictures direct --mmproj support
"""
from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

from serve import ds_pictures, dsml, dsv41_kind, frontend, toolformat  # noqa: E402
from serve.server_parts.http_api import MODEL_CARD_SAMPLING, model_card_sampling  # noqa: E402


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
    def test_only_the_1214_family_is_installed(self):
        from strata_control import dsv41_family as fam

        control = ROOT / "strata_control"
        self.assertEqual(sorted(p.name for p in control.glob("*_family.py")), ["dsv41_family.py"])
        self.assertEqual(dsv41_kind.MODEL_IDS, ("deepseek-v4.1-flash-gsq-rco-iq2_xxs",))
        self.assertEqual(fam.DEFAULT_BUILD, "GSQ-RCO-IQ2_XXS")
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

    def test_official_sampling_defaults(self):
        self.assertEqual(MODEL_CARD_SAMPLING["deepseek41"]["thinking"], {"temperature": 1.0, "top_p": 1.0})
        self.assertEqual(model_card_sampling("deepseek41", True), {"temperature": 1.0, "top_p": 1.0})
        self.assertEqual(model_card_sampling("deepseek41", False), {"temperature": 1.0, "top_p": 1.0})

    def test_kind_1214_companions(self):
        from strata_control import dsv41_family as fam

        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            m = root / fam.MODEL_FILE
            mm = root / fam.MMPROJ_FILE
            eg = root / "engram"
            eg.mkdir()
            for f in (m, mm):
                f.write_bytes(b"GGUF")
            cfg = {
                "arch": "deepseek41", "model_name": fam.MODEL_ID, "exe": "strata-dsv41",
                "args": ["--model", str(m), "--max-context", "1048576", "--gpus", "0,1", "--engram", str(eg),
                         "--mmproj", str(mm), "--vision-mode", "gpu", "--vision-resident"],
                "user_args": ["--experts", "6"], "mtp": False, "drafting": "off",
            }
            self.assertTrue(dsv41_kind.is_dsv41(cfg))
            self.assertTrue(dsv41_kind.is_dsv41_model_path(m))
            argv = dsv41_kind.engine_args(cfg, announce=False)
            self.assertEqual(argv[argv.index("--engram") + 1], str(eg))
            self.assertEqual(argv[argv.index("--dspark") + 1], "off")
            self.assertEqual(argv[argv.index("--mmproj") + 1], str(mm))
            self.assertEqual(argv[argv.index("--vision-mode") + 1], "gpu")
            self.assertIn("--vision-resident", argv)
            for change in ({"model_name": "other"}, {"mtp": True}, {"args": ["--model", "other.gguf"]}):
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


if __name__ == "__main__":
    unittest.main()
