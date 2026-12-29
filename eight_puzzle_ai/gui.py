"""
gui.py
الواجهة التفاعلية: سيرفر صغير (Python العادي) + صفحة HTML في المتصفح.
Run:   python gui.py        then the browser opens http://localhost:8000
Needs: pip install -r requirements.txt
"""
import json
import mimetypes
import os
import random
import sys
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import puzzle
import heuristics
import comparison
import machine_learning
import optimization
from settings import PORT

BASE = os.path.dirname(os.path.abspath(__file__))
PORT = int(os.environ.get("PORT", PORT))

print("Loading exact distance table + learned heuristic ...")
DIST = machine_learning.exact_distance_table()
LEARNED = machine_learning.LearnedHeuristic()
GENES, WEIGHTS_INFO = optimization.load_best_genes()
ALGOS = comparison.build_strategies(LEARNED, GENES)


def parse_state(v):
    s = tuple(int(x) for x in v)
    if not puzzle.is_valid(s):
        raise ValueError("State must contain each digit 0-8 exactly once")
    return s


def api(path, body):
    if path == "/api/random":
        depth = int(body.get("depth", 0))
        if depth <= 0:
            s = puzzle.random_state()
        else:                                    # pick a state at exact optimal distance = depth
            s = puzzle.scramble(depth)
            for _ in range(2000):
                if DIST[s] == depth:
                    break
                s = puzzle.scramble(depth + random.randint(0, 6))
            if DIST[s] != depth:                 # fallback: any state with that exact distance
                s = random.choice([k for k, d in DIST.items() if d == min(depth, 31)])
        return {"state": list(s)}
    s = parse_state(body["state"])
    solvable = puzzle.is_solvable(s)
    if path == "/api/info":
        out = {"solvable": solvable, "goal": list(puzzle.GOAL)}
        if solvable:
            out.update(predicted=round(LEARNED(s), 2), optimal=DIST[s],
                       manhattan=heuristics.manhattan(s), misplaced=heuristics.misplaced_tiles(s))
        return out
    if not solvable:
        return {"error": "This configuration is UNSOLVABLE (odd number of inversions)."}
    if path == "/api/solve":
        algo = body.get("algo", "A* (Manhattan)")
        r = ALGOS[algo](s)
        d = r.as_dict()
        d["optimal"] = DIST[s]
        return d
    if path == "/api/compare":
        rows = []
        for name, fn in ALGOS.items():
            r = fn(s).as_dict()
            r.pop("path"); r.pop("moves")
            r["optimal"] = DIST[s]
            rows.append(r)
        return {"rows": rows}
    raise KeyError(path)


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _send(self, code, data, ctype="application/json"):
        if not isinstance(data, (bytes, bytearray)):
            data = json.dumps(data).encode()
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        p = self.path.split("?")[0]
        if p == "/api/report":
            res = os.path.join(BASE, "results")
            rep = {}
            for k, f in (("summary", "summary.json"), ("models", "model_report.json")):
                fp = os.path.join(res, f)
                if os.path.exists(fp):
                    rep[k] = json.load(open(fp))
            rep["weights"] = WEIGHTS_INFO["best"]
            rep["winner"] = WEIGHTS_INFO["winner"]
            return self._send(200, rep)
        if p == "/":
            p = "/static/index.html"
        fp = os.path.normpath(os.path.join(BASE, p.lstrip("/")))
        allowed = (os.path.join(BASE, "static"), os.path.join(BASE, "results"))
        if not fp.startswith(allowed) or not os.path.isfile(fp):
            return self._send(404, {"error": "not found"})
        self._send(200, open(fp, "rb").read(), mimetypes.guess_type(fp)[0] or "application/octet-stream")

    def do_POST(self):
        try:
            n = int(self.headers.get("Content-Length", 0))
            body = json.loads(self.rfile.read(n) or b"{}")
            self._send(200, api(self.path, body))
        except Exception as e:                                   # noqa
            self._send(400, {"error": str(e)})


if __name__ == "__main__":
    srv = ThreadingHTTPServer(("127.0.0.1", PORT), Handler)
    url = f"http://localhost:{PORT}"
    print("Open", url, " (Ctrl+C to stop)")
    if "--no-browser" not in sys.argv:
        threading.Timer(0.8, lambda: webbrowser.open(url)).start()
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
