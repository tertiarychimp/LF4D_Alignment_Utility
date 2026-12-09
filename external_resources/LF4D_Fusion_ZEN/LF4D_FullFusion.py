"""Install this launcher in ZEN and set PROJECT_ROOT to the LF4D checkout."""
import os

PROJECT_ROOT = r"D:\LF4D_Alignment_Utility"
launcher = os.path.join(PROJECT_ROOT, "zen_macros", "LF4D_FullFusion.py")
with open(launcher, "rb") as source:
    exec(compile(source.read(), launcher, "exec"), globals())
