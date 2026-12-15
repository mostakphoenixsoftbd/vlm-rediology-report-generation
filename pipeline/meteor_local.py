"""pycocoevalcap METEOR, run from a folder without spaces.

METEOR 1.5 URL-encodes its own jar path twice when it looks for data/paraphrase-en.gz, so it fails
inside "E:\\RESEARCH PAPER\\...". setup copies the jar and its data to config.METEOR_DIR (once); scoring is
pycocoevalcap's own code, unchanged. Also adds close(), which pycocoevalcap's class lacks.
"""
from __future__ import annotations

import shutil
import subprocess
import threading
from pathlib import Path

import pycocoevalcap.meteor.meteor as _m

import config as C


def setup() -> Path:
    src = Path(_m.__file__).parent
    dst = C.METEOR_DIR
    if not (dst / _m.METEOR_JAR).is_file() or not (dst / "data" / "paraphrase-en.gz").is_file():
        dst.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src / _m.METEOR_JAR, dst / _m.METEOR_JAR)
        shutil.copytree(src / "data", dst / "data", dirs_exist_ok=True)
    return dst


class Meteor(_m.Meteor):
    def __init__(self):
        if " " in str(C.METEOR_DIR):
            raise RuntimeError(f"METEOR_DIR must not contain spaces: {C.METEOR_DIR}")
        cwd = setup()
        java = str(C.JAVA_HOME / "bin" / "java") if C.JAVA_HOME else "java"
        self.meteor_cmd = [java, "-jar", "-Xmx2G", _m.METEOR_JAR, "-", "-", "-stdio", "-l", "en", "-norm"]
        self.meteor_p = subprocess.Popen(self.meteor_cmd, cwd=cwd, stdin=subprocess.PIPE,
                                         stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
        self.lock = threading.Lock()

    def close(self) -> None:
        if self.meteor_p.poll() is None:
            self.meteor_p.stdin.close()
            self.meteor_p.kill()
            self.meteor_p.wait()

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass
