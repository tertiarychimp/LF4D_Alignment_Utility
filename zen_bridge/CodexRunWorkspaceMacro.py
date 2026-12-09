"""Copy this wrapper into ZEN's macro folder once; it runs this project's bridge."""
RUNNER_PATH = r"D:\LF4D_Alignment_Utility\zen_bridge\ironpython_runner.py"
with open(RUNNER_PATH, "r") as runner_file:
    runner_source = runner_file.read()
exec(compile(runner_source, RUNNER_PATH, "exec"), globals())
