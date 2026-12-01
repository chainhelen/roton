"""Exercise the demo's download boundary with tiny, real SHA256-checked fixtures."""
import hashlib
import os
from pathlib import Path
import re
import shutil
import subprocess
import tarfile
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]
MODEL = "Qwen3-0.6B-Q4_K_M.gguf"


class DemoTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="roton-demo-test-")
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.cache = self.root / "cache with ' quotes"
        self.tools = self.root / "tools"
        self.tools.mkdir()
        self.bin = self.root / "roton"
        self.bin.write_text('''#!/bin/sh
printf '%s\\n' "$1" >> "$DEMO_CALLS"
case "$1" in
  info) echo 'roton 0.6.0; test GPU' ;;
  run) [ "${FAIL_RUN:-0}" = 0 ] || { echo 'GPU failure' >&2; exit 9; }; echo 'A GPU processes data.' ;;
  bench) echo 'Test kernel timings' ;;
  chat) printf '%s\\n' "$2" > "$CHAT_MODEL" ;;
esac
''')
        self.bin.chmod(0o755)
        self.model = self.root / "model.gguf"
        self.model.write_bytes(b"tiny model fixture\n")
        self.archive = self.root / "release.tar.gz"
        with tarfile.open(self.archive, "w:gz") as archive:
            archive.add(self.bin, arcname="roton")
        script = (ROOT / "try.sh").read_text()
        for key, file in [("BINARY_SHA", self.bin), ("MODEL_SHA", self.model), ("ARCHIVE_SHA", self.archive)]:
            digest = hashlib.sha256(file.read_bytes()).hexdigest()
            script, count = re.subn(rf"^{key}=[a-f0-9]+$", f"{key}={digest}", script, flags=re.M)
            self.assertEqual(count, 1)
        self.script = self.root / "try.sh"
        self.script.write_text(script)
        self.tool("uname", '''#!/bin/sh
case "$1" in -s) echo "${TEST_OS:-Darwin}" ;; -m) echo arm64 ;; esac
''')
        self.tool("sw_vers", "#!/bin/sh\necho 26.6.2\n")
        self.tool("curl", '''#!/bin/sh
printf '%s\\n' "$*" >> "$DOWNLOAD_CALLS"
[ "${FAIL_DOWNLOAD:-0}" = 0 ] || exit 22
source_file=
while [ "$#" -gt 0 ]; do
  case "$1" in
    https://github.com/*) source_file=$FIXTURE_ARCHIVE ;;
    https://huggingface.co/*) source_file=$FIXTURE_MODEL ;;
    -o) shift; destination=$1 ;;
  esac
  shift
done
[ -n "$source_file" ] || exit 2
cp "$source_file" "$destination"
''')
        self.env = dict(os.environ, PATH=f"{self.tools}:{os.environ['PATH']}",
                        ROTON_DEMO_DIR=str(self.cache), DEMO_CALLS=str(self.root / "calls"),
                        DOWNLOAD_CALLS=str(self.root / "downloads"),
                        FIXTURE_ARCHIVE=str(self.archive), FIXTURE_MODEL=str(self.model),
                        CHAT_MODEL=str(self.root / "chat-model"))

    def tool(self, name, body):
        path = self.tools / name
        path.write_text(body)
        path.chmod(0o755)

    def run_demo(self, *args, **env):
        return subprocess.run(["sh", str(self.script), *args], env=dict(self.env, **env),
                              text=True, capture_output=True, timeout=15)

    def read(self, name):
        path = self.root / name
        return path.read_text() if path.exists() else ""

    def seed(self):
        self.cache.mkdir()
        shutil.copy2(self.bin, self.cache / "roton")
        shutil.copy2(self.model, self.cache / MODEL)

    def test_cold_run_then_offline_cache_and_quoted_chat_command(self):
        first = self.run_demo()
        self.assertEqual(first.returncode, 0, first.stderr)
        self.assertIn("A GPU processes data.", first.stdout)
        self.assertEqual(len(self.read("downloads").splitlines()), 2)
        second = self.run_demo(FAIL_DOWNLOAD="1")
        self.assertEqual(second.returncode, 0, second.stderr)
        self.assertEqual(len(self.read("downloads").splitlines()), 2)
        self.assertIn("Using verified cached", second.stdout)
        command = second.stdout.split("Continue chatting:\n  ", 1)[1].splitlines()[0]
        chat = subprocess.run(["sh", "-c", command], env=self.env, capture_output=True, timeout=5)
        self.assertEqual(chat.returncode, 0, chat.stderr)
        self.assertEqual(Path(self.read("chat-model").strip()), (self.cache / MODEL).resolve())
        self.assertIn("Exit status: 0", (self.cache / "last-run.txt").read_text())
        self.assertFalse((self.cache / ".demo-lock").exists())

    def test_bad_archive_does_not_run_or_replace_existing_binary(self):
        self.cache.mkdir()
        existing = self.cache / "roton"
        existing.write_text("keep this previous binary")
        self.archive.write_bytes(b"corrupt archive")
        result = self.run_demo()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("Release checksum mismatch", result.stderr)
        self.assertEqual(existing.read_text(), "keep this previous binary")
        self.assertEqual(self.read("calls"), "")

    def test_bad_model_is_never_used_for_generation(self):
        self.model.write_bytes(b"corrupt model")
        result = self.run_demo()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("Model checksum mismatch", result.stderr)
        self.assertEqual(self.read("calls"), "info\n")
        self.assertFalse((self.cache / MODEL).exists())

    def test_failed_download_keeps_verified_cache(self):
        self.seed()
        (self.cache / MODEL).unlink()
        before = (self.cache / "roton").read_bytes()
        result = self.run_demo(FAIL_DOWNLOAD="1")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("Download failed", result.stderr)
        self.assertEqual((self.cache / "roton").read_bytes(), before)
        self.assertEqual(list(self.cache.glob(".download.*")), [])
        self.assertFalse((self.cache / ".demo-lock").exists())

    def test_gpu_mode_never_downloads_model(self):
        result = self.run_demo("--gpu-only")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("Test kernel timings", result.stdout)
        self.assertNotIn("huggingface.co", self.read("downloads"))
        self.assertEqual(self.read("calls"), "info\nbench\n")

    def test_generation_failure_retains_diagnostics_without_success_message(self):
        self.seed()
        result = self.run_demo(FAIL_RUN="1")
        self.assertNotEqual(result.returncode, 0)
        self.assertNotIn("Demo complete", result.stdout)
        report = (self.cache / "last-run.txt").read_text()
        self.assertIn("GPU failure", report)
        self.assertIn("Exit status: 9", report)

    def test_unsupported_platform_and_bad_option_have_no_side_effects(self):
        for args, env in [((), {"TEST_OS": "Linux"}), (("--invalid",), {})]:
            with self.subTest(args=args, env=env):
                result = self.run_demo(*args, **env)
                self.assertNotEqual(result.returncode, 0)
                self.assertFalse(self.cache.exists())
                self.assertEqual(self.read("downloads"), "")

    def test_existing_lock_is_not_removed(self):
        self.cache.mkdir()
        lock = self.cache / ".demo-lock"
        lock.mkdir()
        result = self.run_demo()
        self.assertNotEqual(result.returncode, 0)
        self.assertTrue(lock.is_dir())
        self.assertEqual(self.read("downloads"), "")


if __name__ == "__main__":
    unittest.main()
