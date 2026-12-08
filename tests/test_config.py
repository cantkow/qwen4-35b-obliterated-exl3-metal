"""Unit tests for Apple Silicon Metal OBLITERATED EXL3 4bpw recipe configuration, validation, and command rendering."""

from __future__ import annotations

import plistlib
import tempfile
import unittest
from pathlib import Path

from mac import config, launchd


class TestConfig(unittest.TestCase):
    def test_defaults_validate_cleanly(self) -> None:
        s = config.load(local_path=Path("/nonexistent/local.toml"), environ={})
        self.assertEqual(config.validate(s), [])
        self.assertEqual(s.repo, "BobClawblaw/Qwen4-35B-A3B-OBLITERATED-EXL3-4bpw")
        self.assertEqual(s.revision, "3781b6c575f2b8fe0dc3dfabab7a2c7c1cd916b1")
        self.assertEqual(s.served_name, "Qwen4-35B-A3B-OBLITERATED-EXL3-4bpw")
        self.assertEqual(s.min_ram_gib, 64)
        self.assertTrue(s.vision)
        self.assertTrue(s.build_grammar)
        self.assertTrue(s.build_codecs)
        self.assertEqual(s.context, 262144)
        self.assertEqual(s.parallel, 2)
        self.assertEqual(s.instruct_sampling, "card")
        self.assertTrue(s.effective_drafts)
        self.assertTrue(s.effective_dflash2)
        self.assertEqual(s.drafter, "radixark")
        self.assertEqual(s.effective_drafter_preset, "radixark")
        self.assertEqual(s.effective_drafter_repo, "RadixArk/Qwen4-35B-A3B-Dflash2")
        self.assertEqual(s.effective_drafter_revision, "cb9d9b21871526620506c9a6fb4d3f5ffff1bdc7")
        self.assertIn("models--RadixArk--Qwen4-35B-A3B-Dflash2", str(s.staged_drafter_dir))
        args = s.serve_args()
        self.assertIn("--vision", args)
        self.assertIn("--context", args)
        self.assertIn("262144", args)
        self.assertNotIn("--no-drafts", args)
        self.assertIn("--drafter", args)
        self.assertIn(str(s.staged_drafter_dir), args)
        self.assertIn("--no-thinking", args)
        self.assertIn("--instruct-sampling", args)
        self.assertIn("card", args)

    def test_drafter_modes(self) -> None:
        s_alias = config.load(local_path=Path("/nonexistent/local.toml"), environ={"DRAFTER": "dflash2"})
        self.assertEqual(config.validate(s_alias), [])
        self.assertTrue(s_alias.effective_dflash2)
        self.assertEqual(s_alias.effective_drafter_preset, "radixark")

        for cyber_name in ("blackfrost", "cyber"):
            s_bf = config.load(local_path=Path("/nonexistent/local.toml"), environ={"DRAFTER": cyber_name})
            self.assertEqual(config.validate(s_bf), [])
            self.assertTrue(s_bf.effective_drafts)
            self.assertTrue(s_bf.effective_dflash2)
            self.assertEqual(s_bf.effective_drafter_preset, "blackfrost")
            self.assertEqual(s_bf.effective_drafter_repo, "Blackfrost-AI/Cyber-Frost-35B-DFlash2")
            self.assertEqual(s_bf.effective_drafter_revision, "964e316ea4fdbb78079a37c7d0b998917edbba9d")
            self.assertIn("--drafter", s_bf.serve_args())

        s_mtp = config.load(local_path=Path("/nonexistent/local.toml"), environ={"DRAFTER": "mtp"})
        self.assertEqual(config.validate(s_mtp), [])
        self.assertTrue(s_mtp.effective_drafts)
        self.assertFalse(s_mtp.effective_dflash2)
        self.assertNotIn("--no-drafts", s_mtp.serve_args())
        self.assertNotIn("--drafter", s_mtp.serve_args())

        s_none = config.load(local_path=Path("/nonexistent/local.toml"), environ={"DRAFTER": "none"})
        self.assertEqual(config.validate(s_none), [])
        self.assertFalse(s_none.effective_drafts)
        self.assertIn("--no-drafts", s_none.serve_args())
        self.assertNotIn("--drafter", s_none.serve_args())

        s_bad = config.load(local_path=Path("/nonexistent/local.toml"), environ={"DRAFTER": "bogus"})
        self.assertTrue(any("serve.drafter" in p for p in config.validate(s_bad)))

    def test_lib_dir_wires_dylib_env(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            ld = Path(td)
            (ld / "libtfgrammar.dylib").write_bytes(b"")
            (ld / "libturbojpeg.0.dylib").write_bytes(b"")
            (ld / "libwebpdecoder.3.dylib").write_bytes(b"")
            s = config.load(local_path=Path("/nonexistent/local.toml"), environ={"LIB_DIR": str(ld)})
            self.assertEqual(config.validate(s), [])
            env = s.serve_env()
            self.assertEqual(env["TENSORFOLD_LIBTFGRAMMAR"], str(ld / "libtfgrammar.dylib"))
            self.assertEqual(env["TENSORFOLD_LIBTURBOJPEG"], str(ld / "libturbojpeg.0.dylib"))
            self.assertEqual(env["TENSORFOLD_LIBWEBP"], str(ld / "libwebpdecoder.3.dylib"))

    def test_instruct_sampling_off_omits_flag(self) -> None:
        s = config.load(local_path=Path("/nonexistent/local.toml"), environ={"INSTRUCT_SAMPLING": "off"})
        self.assertEqual(config.validate(s), [])
        self.assertNotIn("--instruct-sampling", s.serve_args())

    def test_validation_rejects_bad_values(self) -> None:
        s_1m = config.load(local_path=Path("/nonexistent/local.toml"), environ={"CONTEXT": "1048576"})
        self.assertEqual(config.validate(s_1m), [])
        self.assertIn("1048576", s_1m.serve_args())

        s = config.load(
            local_path=Path("/nonexistent/local.toml"),
            environ={"CONTEXT": "2000000", "PROFILE": "invalid", "INSTRUCT_SAMPLING": "bogus"},
        )
        problems = config.validate(s)
        self.assertTrue(any("serve.context" in p for p in problems))
        self.assertTrue(any("serve.profile" in p for p in problems))
        self.assertTrue(any("serve.instruct_sampling" in p for p in problems))

    def test_launchd_plist_renders(self) -> None:
        s = config.load(local_path=Path("/nonexistent/local.toml"), environ={})
        xml = launchd.render(s, host="0.0.0.0", port=30000)
        parsed = plistlib.loads(xml.encode("utf-8"))
        self.assertEqual(parsed["Label"], "dev.tensorfold.qwen4-35b-obliterated-exl3-metal")
        self.assertIn("-m", parsed["ProgramArguments"])
        self.assertIn("mac", parsed["ProgramArguments"])
        self.assertEqual(parsed["EnvironmentVariables"]["HOST"], "0.0.0.0")
        self.assertEqual(parsed["EnvironmentVariables"]["PORT"], "30000")
        self.assertNotIn("DRAFTER", parsed["EnvironmentVariables"])

        s_bf = config.load(local_path=Path("/nonexistent/local.toml"), environ={"DRAFTER": "blackfrost"})
        parsed_bf = plistlib.loads(launchd.render(s_bf, host="0.0.0.0", port=30000).encode("utf-8"))
        self.assertEqual(parsed_bf["EnvironmentVariables"]["DRAFTER"], "blackfrost")


if __name__ == "__main__":
    unittest.main()
