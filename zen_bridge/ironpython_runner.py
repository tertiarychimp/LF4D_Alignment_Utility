"""Run a requested workspace macro inside ZEN IronPython and capture its log."""
from __future__ import print_function

import datetime
import os
import sys
import traceback


DEFAULT_PROJECT_ROOT = r"D:\LF4D_Alignment_Utility"
PROJECT_ROOT = globals().get("PROJECT_ROOT", DEFAULT_PROJECT_ROOT)
REQUEST_PATH = globals().get("REQUEST_PATH", os.path.join(PROJECT_ROOT, ".zen_bridge", "request.ini"))
DEFAULT_LOG_PATH = os.path.join(PROJECT_ROOT, ".zen_bridge", "logs", "latest.log")


def _read_request(path):
    values = {}
    if os.path.isfile(path):
        with open(path, "r") as request_file:
            for line in request_file:
                line = line.strip()
                if line and not line.startswith("#") and "=" in line:
                    key, value = line.split("=", 1)
                    values[key.strip()] = value.strip()
    return values


REQUEST = _read_request(REQUEST_PATH)
TARGET_SCRIPT = globals().get("TARGET_SCRIPT", REQUEST.get("TARGET_SCRIPT", os.path.join(PROJECT_ROOT, "zen_macros", "hello_zen.py")))
LOG_PATH = globals().get("LOG_PATH", REQUEST.get("LOG_PATH", DEFAULT_LOG_PATH))


class TeeWriter(object):
    def __init__(self, *writers): self._writers = writers
    def write(self, value):
        for writer in self._writers: writer.write(value); writer.flush()
    def flush(self):
        for writer in self._writers: writer.flush()


def _run_script(path):
    namespace = dict(globals())
    namespace.update({"__file__": path, "__name__": "__main__", "PROJECT_ROOT": PROJECT_ROOT,
                      "LF4D_TILE_MANIFEST": REQUEST.get("LF4D_TILE_MANIFEST", "")})
    with open(path, "r") as source_file: source = source_file.read()
    exec(compile(source, path, "exec"), namespace)


def main():
    parent = os.path.dirname(LOG_PATH)
    if parent and not os.path.isdir(parent): os.makedirs(parent)
    exit_code = 0
    with open(LOG_PATH, "w") as log_file:
        original_stdout, original_stderr = sys.stdout, sys.stderr
        sys.stdout = TeeWriter(original_stdout, log_file); sys.stderr = TeeWriter(original_stderr, log_file)
        try:
            print("[ZEN-RUNNER] start: {0}".format(datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")))
            print("[ZEN-RUNNER] target: {0}".format(TARGET_SCRIPT))
            _run_script(TARGET_SCRIPT)
            print("[ZEN-RUNNER] status: ok")
        except Exception:
            exit_code = 1; print("[ZEN-RUNNER] status: error"); traceback.print_exc()
        finally:
            print("[ZEN-RUNNER] exit_code: {0}".format(exit_code))
            sys.stdout, sys.stderr = original_stdout, original_stderr
    return exit_code


EXIT_CODE = main()
