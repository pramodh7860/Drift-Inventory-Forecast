"""Live drift demo for "Drift-Aware Inventory Forecast: A Hive Study".

Simulated daily sales stream in. Three forecasters (static, periodic retraining,
drift-triggered retraining) predict each day before it is revealed, are scored by
stock-out + holding cost, and the page updates live. You can inject drift while it runs.

Run:   python3 live_demo.py                      (synthetic stream)
       python3 live_demo.py --m5-dir ./m5        (replay real M5 sales, store CA_1)
Open:  http://localhost:8000
"""
import argparse
import json
import os
import threading
import time
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np
import pandas as pd

import forecast_drift as fd

FIRST = 35  # first day that has a complete feature window
HERE = os.path.dirname(os.path.abspath(__file__))


def build_frame(hist, price, days):
    """Same feature definitions as the Hive SQL / pandas pipeline, built from arrays."""
    n = hist.shape[0]
    D = np.asarray(list(days), dtype=int)
    ii, dd = np.repeat(np.arange(n), len(D)), np.tile(D, n)
    cs = np.concatenate([np.zeros((n, 1)), np.cumsum(hist, axis=1)], axis=1)
    cs2 = np.concatenate([np.zeros((n, 1)), np.cumsum(hist ** 2, axis=1)], axis=1)

    def mean_span(lo, hi):  # mean of days dd-hi .. dd-lo
        return (cs[ii, dd - lo + 1] - cs[ii, dd - hi]) / (hi - lo + 1)

    m28 = mean_span(7, 34)
    v28 = np.maximum((cs2[ii, dd - 6] - cs2[ii, dd - 34]) / 28 - m28 ** 2, 0)  # variance, days d-34..d-7
    return pd.DataFrame({
        "item_id": ii, "d": dd, "sales": hist[ii, dd], "price": price[ii, dd],
        "dow": dd % 7, "month": (dd // 30) % 12,
        "lag_7": hist[ii, dd - 7], "lag_14": hist[ii, dd - 14], "lag_28": hist[ii, dd - 28],
        "roll7": mean_span(7, 13), "roll28": m28, "cv28": np.sqrt(v28) / (m28 + 1.0),
    })


class Engine:
    def __init__(self, name, model):
        self.name, self.model = name, model
        self.retrains, self.cum_cost, self.cum_sales = 0, 0.0, 0.0
        self.cum_stock, self.cum_rows = 0, 0
        self.confusion = dict(tp=0, tn=0, fp=0, fn=0)
        self.train_secs, self.pred_secs, self.pred_n = 0.0, 0.0, 0
        self.win = deque(maxlen=14)
        self.reset_detector()

    def reset_detector(self):
        self.ph_cum = self.ph_min = self.ph = 0.0
        self.ref, self.mu0 = [], None

    def confusion_metrics(self):
        c = self.confusion
        total = sum(c.values())
        safe = lambda num, den: num / den if den else None
        return dict(c, accuracy=safe(c["tp"] + c["tn"], total),
                    precision=safe(c["tp"], c["tp"] + c["fp"]),
                    recall=safe(c["tp"], c["tp"] + c["fn"]),
                    f1=safe(2 * c["tp"], 2 * c["tp"] + c["fp"] + c["fn"]))


class Sim:
    def __init__(self, a):
        self.a = a
        self.msgs = []
        self.cond = threading.Condition()
        if a.m5_dir:
            long = fd.load_m5(a.m5_dir, a.store, a.n_items, seed=a.item_seed)
            n = long.item_id.nunique()
            self.base = long.sales.values.reshape(n, -1).astype(float)
            self.price = long.price.values.reshape(n, -1).astype(float)
            self.source = f"M5 replay, store {a.store}"
        else:
            long = fd.synthetic(a.n_items, a.days, seed=a.seed)
            self.base = long.sales.values.reshape(a.n_items, -1).astype(float)
            self.price = long.price.values.reshape(a.n_items, -1).astype(float)
            self.source = "synthetic stream"
        self.delay, self.paused, self.stop = a.delay, False, False
        self.gen = 0
        self.reset(a.cu)

    # -------------------------------------------------------------- control
    def reset(self, cu):
        a = self.a
        with self.cond:
            fd.C_UNDER, fd.ALPHA = float(cu), float(cu) / (float(cu) + fd.C_OVER)
            fd.SCALE_FREE = a.scale_free
            self.cu, self.rng = float(cu), np.random.default_rng(a.seed + 1)
            self.hist = np.zeros_like(self.base)
            self.w0 = min(400, self.base.shape[1] // 3)
            self.hist[:, :self.w0] = self.base[:, :self.w0]
            self.t = self.w0
            model, _ = fd.fit(build_frame(self.hist, self.price, range(FIRST, self.w0)))
            self.engines = {k: Engine(k, model) for k in ("static", "periodic", "detect")}
            self.item = int(np.argmax(self.base[:, :self.w0].mean(1)))
            self.drift, self.history = None, []
            self.finished = False
            self.gen += 1
            self.cond.notify_all()

    def set_drift(self, factor, pattern, vol=None):
        with self.cond:
            n = self.base.shape[0]
            mask = np.zeros(n, bool)
            mask[self.rng.choice(n, int(n * 0.4), replace=False)] = True
            mask[self.item] = True
            vol = self.a.vol if vol is None else float(vol)
            self.drift = dict(factor=float(factor), pattern=bool(pattern), vol=vol, mask=mask, since=self.t)
            self.msgs.append(f"Day {self.t}: drift injected, x{factor:g} on {int(mask.sum())} of {n} items"
                             + (" with a new weekly pattern" if pattern else "")
                             + (f" and demand volatility cv={vol:g}" if vol > 0 else ""))

    def clear_drift(self):
        with self.cond:
            self.drift = None
            self.msgs.append(f"Day {self.t}: drift removed, demand back to normal")

    # -------------------------------------------------------------- simulation
    def _drifted(self, y, t):
        d = self.drift
        r = np.ones_like(y)
        wk = (1.3 if t % 7 < 2 else 0.85) if d["pattern"] else 1.0
        r[d["mask"]] = d["factor"] * wk
        up = y + self.rng.poisson(y * np.clip(r - 1, 0, None))
        down = self.rng.binomial(y.astype(int), np.clip(r, 0, 1))
        out = np.where(r >= 1, up, down).astype(float)
        if d["vol"] > 0:  # volatility shift: same mean, fatter demand swings -> old safety stock too thin
            k = 1.0 / d["vol"] ** 2
            g = self.rng.gamma(k, 1.0 / k, size=len(out))
            out[d["mask"]] = np.round(out[d["mask"]] * g[d["mask"]])
        return out

    def _retrain(self, e, t, why):
        a = self.a
        fr = build_frame(self.hist, self.price, range(max(FIRST, t - a.window + 1), t + 1))
        e.model, secs = fd.fit(fr)
        e.retrains += 1
        e.train_secs += secs
        e.reset_detector()
        self.msgs.append(f"Day {t}: {why}, {a.window}-day retrain took {secs:.2f}s ({e.name})")
        return secs

    def step(self):
        a = self.a
        with self.cond:
            t = self.t
            if t >= self.base.shape[1]:
                self.finished = True
                return
            y = self.base[:, t].copy()
            if self.drift:
                y = self._drifted(y, t)
            fr = build_frame(self.hist, self.price, [t])
            out, forecasts = {}, {}
            for k, e in self.engines.items():
                tp = time.time()
                f = np.maximum(e.model.predict(fr), 0)
                e.pred_secs += time.time() - tp; e.pred_n += 1
                forecasts[k] = f
                # Use the same pre-observation stock baseline for both labels:
                # positive means demand exceeds the prior 7-day available stock.
                available = np.maximum(fr["roll7"].values, 0)
                actual_risk = y > available
                predicted_risk = f > available
                e.confusion["tp"] += int(np.logical_and(actual_risk, predicted_risk).sum())
                e.confusion["tn"] += int(np.logical_and(~actual_risk, ~predicted_risk).sum())
                e.confusion["fp"] += int(np.logical_and(~actual_risk, predicted_risk).sum())
                e.confusion["fn"] += int(np.logical_and(actual_risk, ~predicted_risk).sum())
                c = float(fd.cost(y, f).sum())
                e.win.append((c, float(y.sum()), int((y > f).sum()), len(y)))
                e.cum_cost += c; e.cum_sales += float(y.sum())
                e.cum_stock += int((y > f).sum()); e.cum_rows += len(y)
            self.hist[:, t] = y  # actual sales are revealed after forecasting
            for k, e in self.engines.items():
                secs = 0.0
                if k == "detect":
                    x = fd.norm_err(y, forecasts[k])
                    if e.mu0 is None:
                        e.ref.append(x)
                        if len(e.ref) >= 14:
                            e.mu0 = float(np.mean(e.ref))
                    else:
                        e.ph_cum += x - e.mu0 - a.ph_delta
                        e.ph_min = min(e.ph_min, e.ph_cum)
                        e.ph = e.ph_cum - e.ph_min
                        if e.ph > a.ph_lambda:
                            secs = self._retrain(e, t, "detector alarm")
                elif k == "periodic" and (t - self.w0 + 1) % (a.period * 7) == 0:
                    secs = self._retrain(e, t, f"scheduled every {a.period} weeks")
                w = list(e.win)
                ws, ss = sum(v[0] for v in w), sum(v[1] for v in w)
                out[k] = dict(roll=ws / ss if ss else None,
                              cum=e.cum_cost / e.cum_sales if e.cum_sales else None,
                              so=sum(v[2] for v in w) / max(sum(v[3] for v in w), 1),
                              retrains=e.retrains, retrained=round(secs, 3),
                              train_s=round(e.train_secs, 2),
                              pred_ms=round(1000 * e.pred_secs / max(e.pred_n, 1), 2),
                              ph=e.ph if k == "detect" else 0.0,
                              armed=(e.mu0 is not None) if k == "detect" else True,
                              confusion=e.confusion_metrics())
            it = self.item
            payload = dict(t=t, drift=bool(self.drift), factor=self.drift["factor"] if self.drift else 1.0,
                           eng=out, item=dict(y=float(y[it]), **{k: float(forecasts[k][it]) for k in forecasts}),
                           log=self.msgs[:], paused=self.paused, delay=self.delay)
            self.msgs.clear()
            self.history.append(payload)
            self.t += 1
            self.cond.notify_all()

    def loop(self):
        while not self.stop:
            if self.paused or self.finished:
                time.sleep(0.05); continue
            t0 = time.time()
            try:
                self.step()
            except Exception as ex:  # keep the demo alive and show the error in the log
                self.msgs.append(f"internal error: {ex}")
                self.paused = True
            time.sleep(max(self.delay - (time.time() - t0), 0))


SIM = None


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def _send(self, code, body, ctype="application/json"):
        data = body if isinstance(body, bytes) else body.encode()
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path in ("/", "/index.html"):
            with open(os.path.join(HERE, "live_index.html"), "rb") as fh:
                self._send(200, fh.read(), "text/html; charset=utf-8")
        elif self.path == "/events":
            self._events()
        else:
            self._send(404, "{}")

    def do_POST(self):
        n = int(self.headers.get("Content-Length", 0) or 0)
        try:
            body = json.loads(self.rfile.read(n)) if n else {}
        except ValueError:
            body = {}
        s = SIM
        if self.path == "/api/drift":
            s.set_drift(body.get("factor", 1.5), body.get("pattern", True), body.get("vol"))
        elif self.path == "/api/drift/off":
            s.clear_drift()
        elif self.path == "/api/pause":
            s.paused = bool(body.get("paused", True))
        elif self.path == "/api/speed":
            s.delay = max(0.02, min(float(body.get("delay", 0.25)), 2.0))
        elif self.path == "/api/reset":
            s.reset(float(body.get("cu", s.cu)))
        self._send(200, "{}")

    def _events(self):
        s = SIM
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()
        i, gen = 0, -1
        try:
            while not s.stop:
                with s.cond:
                    if gen != s.gen:
                        gen, i = s.gen, 0
                        cfg = dict(items=int(s.base.shape[0]), window=s.a.window, period=s.a.period,
                                   lam=s.a.ph_lambda, cu=s.cu, w0=s.w0, source=s.source,
                                   scale_free=s.a.scale_free, item=s.item)
                        self.wfile.write(f"event: cfg\ndata: {json.dumps(cfg)}\n\n".encode())
                    if i >= len(s.history):
                        s.cond.wait(timeout=10)
                    batch, i = s.history[i:], max(i, len(s.history))
                    if gen != s.gen:
                        continue
                if not batch:
                    self.wfile.write(b": keepalive\n\n")
                for p in batch:
                    self.wfile.write(f"data: {json.dumps(p)}\n\n".encode())
                self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError, OSError):
            pass


def make_parser():
    p = argparse.ArgumentParser()
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--m5-dir"); p.add_argument("--store", default="CA_1")
    p.add_argument("--n-items", type=int, default=60)
    p.add_argument("--item-seed", type=int, default=42, help="fixed seed for selecting M5 items")
    p.add_argument("--days", type=int, default=3000)
    p.add_argument("--delay", type=float, default=0.25, help="seconds per simulated day")
    p.add_argument("--window", type=int, default=112, help="retraining window (days)")
    p.add_argument("--period", type=int, default=4, help="periodic retrain every N weeks")
    p.add_argument("--ph-lambda", type=float, default=0.6)
    p.add_argument("--ph-delta", type=float, default=0.05)
    p.add_argument("--cu", type=float, default=4.0, help="stock-out cost (holding cost = 1)")
    p.add_argument("--vol", type=float, default=0.6, help="demand volatility (cv) added by injected drift")
    p.add_argument("--scale-free", action="store_true", help="scale-free features (robust to level shifts) instead of raw features")
    p.add_argument("--seed", type=int, default=0)
    return p


def main():
    global SIM
    a = make_parser().parse_args()
    SIM = Sim(a)
    threading.Thread(target=SIM.loop, daemon=True).start()
    srv = ThreadingHTTPServer(("0.0.0.0", a.port), Handler)
    srv.daemon_threads = True
    print(f"Live demo running ({SIM.source}). Open http://localhost:{a.port}  (Ctrl+C to stop)")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        SIM.stop = True


if __name__ == "__main__":
    main()
