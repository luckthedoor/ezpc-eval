from pathlib import Path
import os
import shutil
import subprocess
import unittest

from ezpc_eval.assets import staging_directory
from ezpc_eval.common import PROJECT


class LauncherChecks(unittest.TestCase):
    def test_actual_launcher_accepts_lf_and_windows_crlf_runtime_env(self):
        git_bash = Path("C:/Program Files/Git/bin/bash.exe")
        bash = str(git_bash) if os.name == "nt" and git_bash.is_file() else shutil.which("bash")
        if not bash:
            self.skipTest("Bash is unavailable")
        with staging_directory(PROJECT / "tests/.tmp") as temporary:
            (temporary / "scripts").mkdir()
            (temporary / "config").mkdir()
            shutil.copyfile(PROJECT / "scripts/_common.sh", temporary / "scripts/_common.sh")
            script = r'''
set -euo pipefail
fixture_root="$(cd -- "$1" && pwd)"
export EZPC_STAGE=fixture
printf '#!/bin/bash\nprintf "1\\n"\n' > "$fixture_root/fake_python.sh"
chmod u+x "$fixture_root/fake_python.sh"
printf '{"threads":1}\n' > "$fixture_root/config/runtime.json"
for ending in lf crlf; do
    if [[ "$ending" == crlf ]]; then
        printf "EZPC_PYTHON='%s'\r\n" "$fixture_root/fake_python.sh" > "$fixture_root/config/runtime.env"
    else
        printf "EZPC_PYTHON='%s'\n" "$fixture_root/fake_python.sh" > "$fixture_root/config/runtime.env"
    fi
    source "$fixture_root/scripts/_common.sh"
    [[ "$EZPC_PYTHON" == "$fixture_root/fake_python.sh" ]]
    [[ "$OMP_NUM_THREADS" == 1 ]]
    [[ "$OPENBLAS_NUM_THREADS" == 1 && "$MKL_NUM_THREADS" == 1 ]]
done
'''
            result = subprocess.run([bash, "-c", script, "launcher-regression", str(temporary)],
                                    capture_output=True, text=True, timeout=30)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)


if __name__ == "__main__":
    unittest.main()
