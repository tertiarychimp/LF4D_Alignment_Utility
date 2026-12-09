"""ZEN macro-folder wrapper for the project-local LF4D bridge.

Install this alongside, not in place of, ``CodexRunWorkspaceMacro.py``.
"""

RUNNER_PATH = r"D:\LF4D_Alignment_Utility\zen_bridge\ironpython_runner.py"

with open(RUNNER_PATH, "r") as runner_file:
    runner_source = runner_file.read()

exec(compile(runner_source, RUNNER_PATH, "exec"), globals())
