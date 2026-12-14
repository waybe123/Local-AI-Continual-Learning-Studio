from engine import run
from data import cache, ROOT, hardware
from http.server import BaseHTTPRequestHandler, HTTPServer
import threading, webbrowser, secrets, json, time, os, sys, traceback

state = dict(status="Ready", events=[], id="")
cancel = threading.Event()
token = secrets.token_hex(24)


def work(cfg, p):
    try:
        run(cfg, p, state["events"].append, cancel.is_set)
        state["status"] = "Stopped" if cancel.is_set() else "Complete"
    except InterruptedError:
        state["status"] = "Stopped"
    except Exception as e:
        traceback.print_exc()
        state["status"] = "Error · " + str(e)
    finally:
        (p / "results.json").write_text(json.dumps(state))


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def reply(self, b, mime="application/json"):
        self.send_response(200)
        self.send_header("Content-Type", mime)
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Frame-Options", "DENY")
        self.send_header("Referrer-Policy", "no-referrer")
        self.end_headers()
        self.wfile.write(b)

    def do_GET(self):
        if self.headers.get("Host") != host:
            return self.send_error(403)
        if self.path == "/":
            return self.reply(
                (ROOT / "ui.html").read_bytes().replace(b"__TOKEN__", token.encode()),
                "text/html; charset=utf-8",
            )
        if self.path.startswith("/" + token + "/"):
            parts = self.path.split("/")
            if len(parts) == 4 and parts[2].isdigit():
                p = cache / parts[2] / parts[3]
                if (
                    p.parent == cache / parts[2]
                    and p.is_file()
                    and p.suffix in (".png", ".json", ".csv")
                ):
                    return self.reply(
                        p.read_bytes(),
                        {".png": "image/png", ".csv": "text/plain"}.get(
                            p.suffix, "application/json"
                        ),
                    )
        self.send_error(404)

    def do_POST(self):
        if (
            self.headers.get("Origin") != "http://" + host
            or self.headers.get("X-Key") != token
            or not 0 < int(self.headers.get("Content-Length", 0)) <= 32768
        ):
            return self.send_error(403)
        cfg = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if self.path == "/run" and state["status"] != "Running":
            p = cache / str(int(time.time() * 1000))
            p.mkdir()
            cancel.clear()
            state.update(status="Running", events=[], id=p.name)
            threading.Thread(target=work, args=(cfg, p)).start()
        if self.path == "/stop":
            cancel.set()
        if self.path == "/open":
            os.startfile(cache)
        if self.path == "/quit" and state["status"] != "Running":
            threading.Thread(target=server.shutdown).start()
        if self.path == "/hardware":
            return self.reply(json.dumps(hardware()).encode())
        self.reply(
            json.dumps(
                dict(
                    **state,
                    runs=sorted(
                        [
                            p.name
                            for p in cache.iterdir()
                            if p.name.isdigit() and (p / "results.json").exists()
                        ],
                        reverse=True,
                    ),
                )
            ).encode()
        )


if __name__ == "__main__":
    if "--test" in sys.argv:
        from test import test

        test()
        sys.exit()
    server = HTTPServer(("127.0.0.1", 0), Handler)
    host = "127.0.0.1:" + str(server.server_port)
    print("http://" + host, flush=True)
    if "--headless" not in sys.argv:
        webbrowser.open("http://" + host)
    server.serve_forever()
