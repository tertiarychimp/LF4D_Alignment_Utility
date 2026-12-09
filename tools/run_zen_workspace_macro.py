"""Run a workspace IronPython macro inside ZEN through TCP Macro."""

from __future__ import annotations

import argparse
import pathlib
import socket
import sys


PROJECT_ROOT = pathlib.Path(__file__).resolve().parents[1]
REQUEST_PATH = PROJECT_ROOT / ".zen_bridge" / "request.ini"
DEFAULT_LOG = PROJECT_ROOT / ".zen_bridge" / "logs" / "latest.log"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("target", nargs="?", default=str(PROJECT_ROOT / "zen_macros" / "hello_zen.py"))
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=52757)
    parser.add_argument("--timeout", type=float, default=10.0)
    parser.add_argument("--macro-name", default="CodexRunWorkspaceMacro_LF4DLocal")
    parser.add_argument("--tile-manifest", default=None)
    parser.add_argument("--log", type=pathlib.Path, default=DEFAULT_LOG)
    return parser.parse_args()


def write_request(target: pathlib.Path, log_path: pathlib.Path, tile_manifest: str | None = None) -> None:
    REQUEST_PATH.parent.mkdir(parents=True, exist_ok=True)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    REQUEST_PATH.write_text("\n".join([
        f"TARGET_SCRIPT={target}", f"LOG_PATH={log_path}",
        *([f"LF4D_TILE_MANIFEST={tile_manifest}"] if tile_manifest else []), "",
    ]), encoding="utf-8")


def send_run_command(host: str, port: int, timeout: float, macro_name: str) -> bytes:
    with socket.create_connection((host, port), timeout=timeout) as sock:
        sock.sendall(f"run {macro_name}\r\n".encode("utf-8"))
        sock.settimeout(timeout)
        chunks: list[bytes] = []
        while True:
            try:
                chunk = sock.recv(4096)
            except socket.timeout:
                break
            if not chunk:
                break
            chunks.append(chunk)
    return b"".join(chunks)


def main() -> int:
    args = parse_args()
    target = pathlib.Path(args.target).resolve()
    log_path = args.log.resolve()
    if not target.exists():
        print(f"Target macro does not exist: {target}", file=sys.stderr)
        return 2
    write_request(target, log_path, args.tile_manifest)
    response = send_run_command(args.host, args.port, args.timeout, args.macro_name)
    if response:
        sys.stdout.buffer.write(response)
    else:
        print("No response received from ZEN TCP Macro.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
