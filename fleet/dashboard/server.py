#!/usr/bin/env python3
"""The fleet dashboard: a small read-only web app for the folder it lives in.

It serves the page and the snapshot that `fleet publish` writes next to it; it computes nothing, reads no stores
and runs no commands. Files are re-read on every request, so a new snapshot shows up without a restart.

    python3 server.py            # or ./run.sh start    (port: FLEET_DASH_PORT, default 8766)

Routes (GET / HEAD only): /  the page   /fleet.json  the snapshot   /STATUS.md  the same as text   /healthz
/bridge, /bridge.json  the bridge experiments' page and snapshot (bridge_plan.py publish)
/bridge_maps  the map report page; /bridge_maps/<run>.json and /bridge_examples/<run>/<file> its data (bridge_map_report.py)
Standard library only.
"""

import json
import os
import re
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

HERE = Path(__file__).resolve().parent
HOST = os.environ.get("FLEET_DASH_HOST", "0.0.0.0")
PORT = int(os.environ.get("FLEET_DASH_PORT", "8766"))
FILES = {"/": ("index.html", "text/html; charset=utf-8"), "/index.html": ("index.html", "text/html; charset=utf-8"),
         "/fleet.json": ("fleet.json", "application/json"), "/STATUS.md": ("STATUS.md", "text/plain; charset=utf-8"),
         # the bridge experiments' page, written next to the fleet's by pipeline/alignment/scripts/bridge_plan.py publish
         "/bridge": ("bridge.html", "text/html; charset=utf-8"), "/bridge.html": ("bridge.html", "text/html; charset=utf-8"),
         "/bridge.json": ("bridge.json", "application/json"),
         "/bridge_maps": ("bridge_maps.html", "text/html; charset=utf-8"),
         "/whale": ("whale.html", "text/html; charset=utf-8"),   # the sperm whale dashboard (whale_preview.py)
         "/whale-demo": ("whale-demo.html", "text/html; charset=utf-8"),   # the clean demo view of the whale preview
         "/dolphin": ("dolphin.html", "text/html; charset=utf-8")}   # the dolphin dashboard (dolphin_benchmark.py)
# files the bridge pages load from two sub-folders written by pipeline/alignment/scripts/bridge_map_report.py:
# bridge_maps/<run>.json (one report per run), bridge_examples/<run>/<clip>.wav|png (listening examples) and
# whale/<recording>/... (the whale preview's data, pipeline/alignment/scripts/whale_preview.py)
STATIC = re.compile(r"^/(bridge_maps|bridge_examples|whale|dolphin)/[A-Za-z0-9_][A-Za-z0-9_.\-]*(/[A-Za-z0-9_][A-Za-z0-9_.\-]*)?$")
TYPES = {".json": "application/json", ".wav": "audio/wav", ".png": "image/png", ".mp4": "video/mp4"}
RANGE = re.compile(r"bytes=(\d*)-(\d*)$")   # one byte range; browsers need it to seek in audio and video


class Handler(BaseHTTPRequestHandler):
    server_version = "fleet-dashboard"

    def _send_file(self, f: Path, ctype: str) -> None:
        """A static file, streamed in pieces, with "Range: bytes=a-b" answered by 206 (needed for seeking)."""
        size = f.stat().st_size
        start, end, code = 0, size - 1, 200
        m = RANGE.match(self.headers.get("Range", "").strip())
        if m and (m[1] or m[2]):
            if m[1]:
                start, end = int(m[1]), min(int(m[2]) if m[2] else size - 1, size - 1)
            else:                                   # "bytes=-n": the last n bytes
                start = max(0, size - int(m[2]))
            if start > end:
                self.send_response(416)
                self.send_header("Content-Range", f"bytes */{size}")
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            code = 206
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(end - start + 1))
        self.send_header("Accept-Ranges", "bytes")
        if code == 206:
            self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        if self.command == "HEAD":
            return
        try:
            with f.open("rb") as fh:
                fh.seek(start)
                left = end - start + 1
                while left > 0:
                    chunk = fh.read(min(1 << 20, left))
                    if not chunk:
                        break
                    self.wfile.write(chunk)
                    left -= len(chunk)
        except (BrokenPipeError, ConnectionResetError):   # the browser dropped a range it no longer needs
            pass

    def _send(self, code: int, body: bytes, ctype: str) -> None:
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def do_GET(self) -> None:
        path = self.path.split("?", 1)[0]
        if path == "/healthz":
            snap = HERE / "fleet.json"
            age = round(time.time() - snap.stat().st_mtime) if snap.exists() else None
            return self._send(200, json.dumps({"ok": True, "snapshot_age_s": age}).encode(), "application/json")
        if STATIC.match(path) and Path(path).suffix in TYPES and ".." not in path:
            try:
                return self._send_file(HERE / path.lstrip("/"), TYPES[Path(path).suffix])
            except OSError:
                return self._send(404, b"not found\n", "text/plain")
        if path in FILES:
            name, ctype = FILES[path]
            try:
                return self._send(200, (HERE / name).read_bytes(), ctype)
            except OSError:
                return self._send(503, f"{name} has not been published yet (run `fleet publish`, or `bridge_plan.py publish` for the bridge page)\n".encode(), "text/plain")
        self._send(404, b"not found\n", "text/plain")

    do_HEAD = do_GET

    def log_message(self, fmt, *args) -> None:
        if not self.path.startswith("/healthz"):
            print(time.strftime("%Y-%m-%d %H:%M:%S"), self.address_string(), fmt % args, flush=True)


if __name__ == "__main__":
    print(time.strftime("%Y-%m-%d %H:%M:%S"), f"fleet dashboard on http://{HOST}:{PORT}/ serving {HERE}", flush=True)
    ThreadingHTTPServer((HOST, PORT), Handler).serve_forever()
