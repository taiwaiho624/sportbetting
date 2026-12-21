#!/usr/bin/env python3
"""
Lightweight stdlib HTTP server for the HKJC First 4 & Quartet Monitor App.

Usage:
    .venv/bin/python monitor_f4/server.py --port 8787
"""
from __future__ import annotations

import argparse
import json
import mimetypes
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

# Allow running directly as `python monitor_f4/server.py`
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from monitor_f4 import engine

STATIC_DIR = Path(__file__).resolve().parent / "static"


class MonitorHandler(BaseHTTPRequestHandler):
    server_version = "HKJCF4Monitor/1.0"

    def log_message(self, fmt: str, *args: Any) -> None:
        sys.stderr.write(f"[F4Monitor] {self.address_string()} - {fmt % args}\n")

    def _send_json(self, payload: dict[str, Any], status: int = 200) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _read_json(self) -> dict[str, Any]:
        length = int(self.headers.get("Content-Length", "0") or "0")
        if length <= 0:
            return {}
        raw = self.rfile.read(min(length, 2_000_000))
        return json.loads(raw.decode("utf-8"))

    def _serve_static(self, rel_path: str) -> None:
        clean = rel_path.lstrip("/")
        if not clean:
            clean = "index.html"
        target = (STATIC_DIR / clean).resolve()
        if not str(target).startswith(str(STATIC_DIR.resolve())) or not target.is_file():
            self._send_json({"ok": False, "error": "Not found"}, status=404)
            return
        mime, _ = mimetypes.guess_type(str(target))
        if target.suffix == ".js":
            mime = "application/javascript; charset=utf-8"
        elif target.suffix == ".css":
            mime = "text/css; charset=utf-8"
        elif target.suffix == ".html":
            mime = "text/html; charset=utf-8"
        data = target.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", mime or "application/octet-stream")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        path = parsed.path
        qs = parse_qs(parsed.query)

        if path == "/api/health":
            self._send_json({"ok": True, "params": engine.MODEL_PARAMS})
            return

        if path == "/api/racecard":
            racedate = qs.get("racedate", [None])[0]
            venue = qs.get("venue", [None])[0]
            race_no = int(qs.get("race_no", ["1"])[0] or "1")
            force = qs.get("force", ["0"])[0] == "1"
            self._send_json(engine.fetch_racecard(racedate, venue, race_no, force=force))
            return

        if path == "/api/news":
            force = qs.get("force", ["0"])[0] == "1"
            self._send_json(engine.fetch_jackpot_news(force=force))
            return

        if path == "/api/presets":
            self._send_json({"ok": True, "presets": engine.list_presets()})
            return

        if path.startswith("/api/presets/"):
            pid = path.split("/api/presets/", 1)[1]
            data = engine.get_preset(pid)
            if not data:
                self._send_json({"ok": False, "error": "找不到歷史賽例"}, status=404)
                return
            self._send_json({"ok": True, "preset": data})
            return

        if path == "/api/trades":
            self._send_json(engine.list_trades())
            return

        self._serve_static(path)

    def do_POST(self) -> None:
        parsed = urlparse(self.path)
        path = parsed.path
        try:
            body = self._read_json()
        except Exception as exc:
            self._send_json({"ok": False, "error": f"JSON 解析失敗：{exc}"}, status=400)
            return

        if path == "/api/analyze":
            res = engine.analyze_first4(
                runners=body.get("runners") or [],
                jackpot_dollars=float(body.get("jackpot_M", 0.0)) * 1e6,
                turnover_dollars=float(body.get("turnover_M", 3.9)) * 1e6,
                K=int(body.get("K", 15)),
                crowd=float(body.get("crowd", 1.0)),
                stake_per_line=float(body.get("stake_per_line", 10.0)),
                bankroll=float(body.get("bankroll", 100000.0)),
                sort_by=str(body.get("sort_by", "prob")),
            )
            self._send_json(res, status=200 if res.get("ok") else 400)
            return

        if path == "/api/trades":
            res = engine.add_trade(body)
            self._send_json(res, status=200 if res.get("ok") else 400)
            return

        if path == "/api/trades/settle":
            tid = body.get("trade_id")
            self._send_json(engine.settle_pending_trades(tid))
            return

        self._send_json({"ok": False, "error": "Not found"}, status=404)

    def do_DELETE(self) -> None:
        parsed = urlparse(self.path)
        if parsed.path.startswith("/api/trades/"):
            tid = parsed.path.split("/api/trades/", 1)[1]
            res = engine.delete_trade(tid)
            self._send_json(res, status=200 if res.get("ok") else 404)
            return
        self._send_json({"ok": False, "error": "Not found"}, status=404)


def main() -> None:
    parser = argparse.ArgumentParser(description="HKJC First 4 & Quartet Monitor Server")
    parser.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8787, help="Bind port (default: 8787)")
    args = parser.parse_args()

    httpd = ThreadingHTTPServer((args.host, args.port), MonitorHandler)
    print(f"HKJC 四連環／四重彩 Monitor 已啟動: http://{args.host}:{args.port}")
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\n正在關閉伺服器...")
    finally:
        httpd.server_close()


if __name__ == "__main__":
    main()
