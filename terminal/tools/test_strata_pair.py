"""Check the combined recipe and service handover without SSH, sudo or CUDA."""
import json
from pathlib import Path
import signal
import subprocess
import unittest
from unittest.mock import MagicMock, patch

import strata_pair as pair


class Recipe(unittest.TestCase):
    def setUp(self):
        source = Path(__file__).resolve().parents[1] / "recipe/deepseek-1214.json"
        self.data = source.read_text()

    def test_roles(self):
        standard = json.loads(self.data)
        first = json.loads(self.data)
        last = json.loads(self.data)
        pair.configure(first, first=True)
        pair.configure(last, first=False)
        self.assertEqual(first["env"]["DS4_DSPARK_HOT_EXP"], "9")
        self.assertEqual(last["env"]["DS4_DSPARK_HOT_EXP"], "37")
        self.assertEqual(first["env"]["DS4_ENGRAM_THREADS"], "24")
        self.assertEqual(standard["layer_split"], "20")
        self.assertNotIn("DS4_STAGE_REMOTE_EG", standard["env"])
        self.assertEqual(first["user_args"], last["user_args"])
        for cfg in (first, last):
            self.assertTrue(all(isinstance(v, str) for v in cfg["env"].values()))
            self.assertEqual(cfg["parallel"], 1)
            self.assertEqual(cfg["layer_split"], "10")
            self.assertEqual(cfg["model_name"], standard["model_name"])
            self.assertEqual(cfg["profile_sha256"], standard["profile_sha256"])
            self.assertFalse({"DS4_STAGE_WORKER", "DS4_STAGE_HOST", "DS4_STAGE_ROOT"} & cfg["env"].keys())
            args = cfg["user_args"]
            original = standard["user_args"]
            at = args.index("--prefill-chunk") + 1
            self.assertGreaterEqual(int(args[at]), 256)
            self.assertEqual(args[:at] + args[at + 1:], original[:at] + original[at + 1:])

    def test_session_and_picks(self):
        cfg = json.loads(self.data)
        cfg["parallel"] = 2
        with self.assertRaises(ValueError):
            pair.configure(cfg, first=False)
        cfg["parallel"] = 1
        args = cfg["user_args"]
        args[args.index("--experts") + 1] = "4"
        with self.assertRaises(ValueError):
            pair.configure(cfg, first=True)


class Combined(unittest.TestCase):
    def setUp(self):
        self.events = []
        self.ready = '{"live": {"state": "idle", "queued": 0}}'
        self.local = dict(engine="0.1.92/44533410", recipe="r", boot="local", busy=False,
                          cards=[["a", 16380, 89], ["b", 16380, 89]])
        self.first = dict(self.local, boot="peer")
        self.guard = MagicMock()
        self.guard.__enter__.return_value = self.guard
        self.guard.stdout.readline.return_value = b"paused\n"
        self.guard.wait.return_value = 0
        self.guard.poll.return_value = None
        self.server = MagicMock()
        self.server.poll.return_value = 0
        self.server.wait.return_value = 0
        for mock in (patch.object(pair, "report", return_value=self.local),
                     patch.object(pair, "run", side_effect=self.fake_run),
                     patch.object(pair.select, "select", return_value=([1], [], [])),
                     patch("builtins.print")):
            mock.start()
            self.addCleanup(mock.stop)

    def fake_run(self, node, *args, **kwargs):
        self.events.append((node, *args))
        if args[0].endswith("/terminal/strata"):
            return json.dumps(self.first)
        if args[0] == "systemctl":
            return "active"
        if args[0] == "nvidia-smi":
            return ""
        if args[0] == "curl":
            return self.ready if args[-1].endswith("metrics") else '{"loaded": true}'
        return ""

    def changes(self):
        return [(e[0], e[-2]) for e in self.events if e[1] == "sudo"]

    def check(self, allow_busy=False):
        return pair.check(Path("engine"), "first", "/home/user/Strata", allow_busy)

    def serve(self, unit="strata.service", server=None):
        with patch.object(subprocess, "Popen", side_effect=[self.guard, server or self.server]):
            return pair.serve(["serve"], "first", "/home/user/Strata", Path("engine"), 8080, unit)

    def hold(self):
        pair.hold("strata.service", Path("engine"))

    def test_bad_arguments(self):
        pair.check_peer("user@first", "/home/user/First host's Strata")
        for host, root in (("-o", "/strata"), ("first", "relative"), ("a;b", "/Strata"), ("a", "/a\nb")):
            with self.assertRaises(ValueError):
                pair.check_peer(host, root)
        with self.assertRaises(ValueError):
            self.serve(unit="--all")
        self.assertEqual(self.events, [])

    def test_queue(self):
        self.ready = '{"live": {"state": "idle", "queued": 1}}'
        with self.assertRaisesRegex(RuntimeError, "queue"):
            self.serve()
        with self.assertRaisesRegex(RuntimeError, "queue"):
            self.hold()
        self.assertEqual(self.changes(), [])

    def test_mismatch(self):
        for field in ("engine", "recipe", "boot", "cards"):
            self.first = dict(self.local, boot="peer")
            self.first[field] = {"boot": "local", "cards": []}.get(field, "different")
            with self.subTest(field=field), self.assertRaises(ValueError):
                self.check()
        self.assertEqual(self.changes(), [])

    def test_buffer(self):
        self.assertEqual(self.check(), 4096)
        self.first["cards"] = [["c", 13500, 86], ["d", 13500, 86]]
        self.assertEqual(self.check(), 1024)
        self.local["cards"][0][1] = 10000
        self.assertEqual(self.check(), 512)
        self.assertEqual(self.changes(), [])

    def test_active(self):
        self.first["busy"] = True
        with self.assertRaisesRegex(RuntimeError, "server"):
            self.check()
        self.assertEqual(self.check(True), 4096)
        self.assertEqual(self.changes(), [])

    def test_disconnect(self):
        with patch.object(pair.sys, "stdin") as stream, patch.object(pair.os, "read", side_effect=[b".", b""]):
            stream.fileno.return_value = 0
            self.hold()
        self.assertEqual(self.changes(), [("", "stop"), ("", "start")])

    def test_wait_for_engine(self):
        with patch.object(pair, "run", side_effect=["/opt/strata-dsv41\n/usr/bin/desktop", "/usr/bin/desktop"]), \
                patch.object(pair.time, "sleep") as pause:
            pair.wait_cards("a,b")
        pause.assert_called_once_with(1)

    def test_closed_stderr(self):
        with patch("builtins.print", side_effect=BrokenPipeError()):
            with pair.paused("strata.service", Path("engine"), 8080):
                pass
        self.assertEqual(self.changes(), [("", "stop"), ("", "start")])

    def test_expired(self):
        with patch.object(pair.select, "select", return_value=([], [], [])):
            self.hold()
        self.assertEqual(self.changes(), [("", "stop"), ("", "start")])

    def test_missing_peer(self):
        self.guard.stdout.readline.return_value = b""
        with self.assertRaisesRegex(RuntimeError, "Could not pause"):
            self.serve()
        self.server.wait.assert_not_called()
        self.assertEqual(self.changes(), [("", "stop"), ("", "start")])

    def test_launch_failure(self):
        with self.assertRaisesRegex(OSError, "launch"):
            self.serve(server=OSError("launch"))
        self.guard.stdin.close.assert_called_once()
        self.assertEqual(self.changes(), [("", "stop"), ("", "start")])

    def test_termination(self):
        before = signal.getsignal(signal.SIGTERM)

        def interrupt(timeout):
            if timeout == 2:
                signal.raise_signal(signal.SIGTERM)
                raise subprocess.TimeoutExpired("serve", timeout)
            return 0
        self.server.wait.side_effect = interrupt
        self.server.poll.return_value = None
        self.assertEqual(self.serve(), 0)
        self.server.terminate.assert_called_once_with()
        self.guard.stdin.close.assert_called_once()
        self.assertIs(signal.getsignal(signal.SIGTERM), before)
        self.assertEqual(self.changes(), [("", "stop"), ("", "start")])

    def test_failed_restart(self):
        self.guard.wait.return_value = 1
        with self.assertRaisesRegex(RuntimeError, "after shutdown"):
            self.serve()
        self.assertEqual(self.changes(), [("", "stop"), ("", "start")])


if __name__ == "__main__":
    unittest.main()
