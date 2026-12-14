"""Neume Singer Flash: the local server.  python server.py  ->  http://localhost:8766

Serves the page in web/ and sings what it sends:
  GET  /api/info        {"voices": [...], "maxline": 12}
  POST /api/sing        {"notes": [[start_s, end_s, midi], ...], "lines": [[{"w": word, "n": notes}, ...], ...],
                         "lang", "voice", "seed", "fit_octave"} -> {"id"}; anything else in the body is kept with the take
                        or, for chords and several singers: "parts": [[[word, [[start_s, end_s, midi], ...]], ...], ...] = lines that may
                        overlap in time, with "part_voices": [voice id per line] and "part_langs": ["ne" | "hi" | "en" per line]
  GET  /api/job/<id>    {"state": queued|singing|done|failed, "msg", "step", "total", "v1": "/jobs/<id>/v1.wav"}
  POST /api/score       the simple way in for scripts and agents: a score in beats (see singer/score.py). Waits until it is sung and
                        answers {"id", "state", "secs", "url", "file"}; ?return=wav answers with the audio itself; ?wait=0 answers at once
  GET  /api/takes?project=<id>   finished takes, newest first: {"id", "time", "v1", "request"}
  GET  /api/voices      [{"id", "name", "secs", "own", "url"}];  POST /api/voices?name=&ext= with an audio file as the body
                        makes a new singer from it (kept in voices/);  POST /api/voices/<id>/delete removes one of your own
  GET  /api/projects    [{"id", "name", "updated", "takes"}];  POST /api/projects {"name", "state"} -> {"id"}
  GET  /api/project/<id>   {"name", "state", "updated"};  POST /api/project/<id> saves {"name", "state"};  POST /api/project/<id>/delete
Projects are files in projects/, takes are folders in jobs/ (deleting a project keeps its takes on disk).
Each lyric line is sung on its own (the words model holds at most 12 s) and placed on the melody's timeline; the audio
starts 0.3 s before the first note. One job at a time. The singer loads on the first job and stays loaded.
Env: MODEL_DIR (default ./models), SEEDVC_DIR (default ./seed-vc), PORT, HOST."""
import json, os, queue, re, sys, threading, time
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlsplit, parse_qs

D = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, D)
MODEL_DIR = os.environ.get("MODEL_DIR", f"{D}/models"); SEEDVC = os.environ.get("SEEDVC_DIR", f"{D}/seed-vc"); PORT = int(os.environ.get("PORT", 8766))
JOBS, Q, LOCK, SINGER = {}, queue.Queue(), threading.Lock(), None
LEAD, GAP, MAXLINE, SR = 0.3, 0.02, 12.0, 44100


def set_(j, **k):
    with LOCK: j.update(k)


VOICE_DIRS = [f"{MODEL_DIR}/voices", f"{D}/voices"]        # the ones that came with the models, then the user's own
REF_S = 12.0                                                # a singer's reference clip is at most this long


def voice_list():
    out = []
    for k, d in enumerate(VOICE_DIRS):
        for f in sorted(os.listdir(d)) if os.path.isdir(d) else []:
            if not f.endswith(".wav"): continue
            vid = f[:-4]; meta = {}
            try: meta = json.load(open(f"{d}/{vid}.json"))
            except Exception: pass
            try:
                import soundfile as sf
                secs = round(sf.info(f"{d}/{f}").duration, 1)
            except Exception: secs = None
            out.append({"id": vid, "name": meta.get("name") or vid, "secs": secs, "own": k == 1, "url": f"/voices/{vid}.wav"})
    return out


def voices(): return [v["id"] for v in voice_list()]


def voice_path(vid):
    return next((f"{d}/{vid}.wav" for d in VOICE_DIRS if OKID.match(vid) and os.path.exists(f"{d}/{vid}.wav")), None)


def make_voice(raw, name, ext):
    """Turn any audio file into a singer's reference clip: mono 44.1 kHz, silence trimmed, the fullest REF_S seconds, levelled."""
    import librosa, numpy as np, soundfile as sf
    if len(raw) > 80 << 20: raise ValueError("That file is too big (the limit is 80 MB).")
    ud = VOICE_DIRS[1]; os.makedirs(ud, exist_ok=True); vid = "v" + time.strftime("%y%m%d-%H%M%S"); tmp = f"{ud}/.upload.{re.sub('[^a-z0-9]', '', ext.lower())[:5] or 'wav'}"
    open(tmp, "wb").write(raw)
    try: y, _ = librosa.load(tmp, sr=SR, mono=True)
    except Exception: raise ValueError("Could not read that file as audio. Try a WAV, MP3, FLAC or M4A file.")
    finally: os.remove(tmp)
    if not len(y) or float(np.abs(y).max()) < 1e-4: raise ValueError("That file is silent.")
    y, _ = librosa.effects.trim(y, top_db=35)
    if len(y) < 3 * SR: raise ValueError("The clip needs at least 3 seconds of voice. 8 to 12 seconds works best.")
    n = int(REF_S * SR)
    if len(y) > n:                               # keep the stretch with the most sound in it
        hop = SR // 10; e = np.sqrt(np.convolve(y ** 2, np.ones(hop) / hop, "same"))[::hop]; act = (e > 0.1 * e.max()).astype(np.float32)
        w = int(REF_S * 10); c = np.concatenate([[0], np.cumsum(act)]); a = int(np.argmax(c[w:] - c[:-w])) * hop; y = y[a:a + n]
    f = int(0.02 * SR); y = y.copy(); y[:f] *= np.linspace(0, 1, f); y[-f:] *= np.linspace(1, 0, f); y = (y * (0.9 / float(np.abs(y).max()))).astype(np.float32)
    sf.write(f"{ud}/{vid}.wav", y, SR, subtype="FLOAT"); json.dump({"name": (name or "My voice")[:60], "created": time.time()}, open(f"{ud}/{vid}.json", "w"), ensure_ascii=False)
    return vid


def delete_voice(vid):
    ud = VOICE_DIRS[1]
    if not OKID.match(vid) or not os.path.exists(f"{ud}/{vid}.wav"): raise ValueError("Only voices you added can be deleted.")
    for e in ("wav", "json"):
        if os.path.exists(f"{ud}/{vid}.{e}"): os.remove(f"{ud}/{vid}.{e}")
    if SINGER is not None: SINGER._voices.pop(vid, None)


def run(j):
    global SINGER
    import numpy as np, soundfile as sf
    if SINGER is None:
        set_(j, state="singing", msg="Loading the singer")
        from singer.engine import Singer
        import setup_models; setup_models.ensure(MODEL_DIR, SEEDVC)      # first run: fetch the models and Seed-VC
        SINGER = Singer(MODEL_DIR, SEEDVC); SINGER.voice_dirs = VOICE_DIRS
    lines = j["lines"]; total = max(n[1] for l in lines for _, ns in l for n in ns) + 1.0; out = np.zeros(int(total * SR), np.float32); f = int(0.02 * SR)
    for li, words in enumerate(lines):
        set_(j, state="singing", step=li + 1, total=len(lines), msg=f"Singing line {li + 1} of {len(lines)}")
        y, t0 = SINGER.sing_line(words, lang=j["line_langs"][li], voice=j["line_voices"][li], seed=j["seed"], fit_octave=j["fit_octave"])
        y = y.copy(); y[:f] *= np.linspace(0, 1, f); y[-f:] *= np.linspace(1, 0, f)
        a = max(0, int(t0 * SR)); k = min(len(y), len(out) - a); out[a:a + k] += y[:k]
    sf.write(f"{j['dir']}/v1.wav", out * min(1.0, 0.9 / max(1e-6, float(np.abs(out).max()))), SR)
    set_(j, state="done", msg="Done", v1=f"/jobs/{j['id']}/v1.wav", secs=round(time.time() - j["t"], 1))


def worker():
    while True:
        j = Q.get()
        try: run(j)
        except ValueError as e: set_(j, state="failed", msg=str(e))
        except Exception as e: set_(j, state="failed", msg=f"{type(e).__name__}: {e}")


def make_job(d):
    lines = []
    if d.get("parts"):                          # lines with their own notes; lines may overlap in time (chords), each is sung alone and mixed
        alln = [n for l in d["parts"] for _, ns in l for n in ns]
        if not alln: raise ValueError("There are no notes.")
        sh = LEAD - min(float(n[0]) for n in alln)
        for l in d["parts"]:
            words = [[str(w), [[float(s) + sh, float(e) + sh, int(p)] for s, e, p in ns]] for w, ns in l]
            flat = [n for _, ns in words for n in ns]
            if not flat or any(not ns for _, ns in words): raise ValueError("A word has no notes.")
            for a, b in zip(flat, flat[1:]): a[1] = max(a[0] + 0.05, min(a[1], b[0] - GAP))
            if flat[-1][1] - flat[0][0] > MAXLINE: raise ValueError(f"A line is longer than {MAXLINE:.0f} seconds. Split it into two lines.")
            lines.append(words)
    else:
        notes = sorted([[float(s), float(e), int(p)] for s, e, p in d["notes"]])
        if not notes: raise ValueError("There are no notes.")
        sh = LEAD - notes[0][0]; notes = [[s + sh, e + sh, p] for s, e, p in notes]
        for i in range(len(notes) - 1): notes[i][1] = max(notes[i][0] + 0.05, min(notes[i][1], notes[i + 1][0] - GAP))
        k = 0
        for li, line in enumerate(d["lines"]):
            words = []
            for w in line:
                n = int(w["n"]); ns = notes[k:k + n]; k += n
                if n < 1 or len(ns) < n: raise ValueError("The lyrics need more notes than there are.")
                words.append([str(w["w"]), ns])
            if words:
                if words[-1][1][-1][1] - words[0][1][0][0] > MAXLINE: raise ValueError(f"Line {li + 1} is longer than {MAXLINE:.0f} seconds. Split it into two lines.")
                lines.append(words)
        if k != len(notes): raise ValueError(f"There are {len(notes)} notes but the words use {k}.")
    if not lines: raise ValueError("There are no words.")
    have = voices(); lv = d.get("part_voices") if d.get("parts") else None      # one singer per line, or one for everything
    if not lv: lv = [d.get("voice") or (have or [""])[0]] * len(lines)
    if len(lv) != len(lines) or any(v not in have for v in lv): raise ValueError("Some notes have no singer, or their singer is no longer there. Pick singers for them.")
    ll = d.get("part_langs") if d.get("parts") else None
    if not ll or len(ll) != len(lines) or any(x not in ("ne", "hi", "en") for x in ll): ll = [d.get("lang", "ne")] * len(lines)
    jid = base = time.strftime("%m%d-%H%M%S"); k = 1
    while True:                                # two requests in the same second each get their own folder
        jd = f"{D}/jobs/{jid}"
        try: os.makedirs(jd); break
        except FileExistsError: k += 1; jid = f"{base}-{k}"
    json.dump(dict(d, time=time.time()), open(f"{jd}/request.json", "w"), ensure_ascii=False, indent=1)
    j = {"id": jid, "dir": jd, "lines": lines, "lang": d.get("lang", "ne"), "line_voices": lv, "line_langs": ll, "fit_octave": bool(d.get("fit_octave")), "seed": int(d.get("seed", 2)),
         "state": "queued", "msg": "Waiting", "step": 0, "total": len(lines), "t": time.time(), "loaded": SINGER is not None}
    JOBS[jid] = j; Q.put(j); return j


PROJ = f"{D}/projects"; OKID = re.compile(r"^[0-9a-z-]{1,40}$")


def _requests():
    jd = f"{D}/jobs"
    for jid in sorted(os.listdir(jd) if os.path.isdir(jd) else [], reverse=True):
        f = f"{jd}/{jid}/request.json"
        if os.path.exists(f) and os.path.exists(f"{jd}/{jid}/v1.wav"):
            try: yield jid, f, json.load(open(f))
            except Exception: continue


def projects():
    n = {}
    for _, _, r in _requests(): n[r.get("project")] = n.get(r.get("project"), 0) + 1
    out = []
    for f in os.listdir(PROJ) if os.path.isdir(PROJ) else []:
        if f.endswith(".json"):
            try: d = json.load(open(f"{PROJ}/{f}"))
            except Exception: continue
            out.append({"id": f[:-5], "name": d.get("name", "Untitled"), "updated": d.get("updated", 0), "takes": n.get(f[:-5], 0)})
    return sorted(out, key=lambda x: -x["updated"])


def save_project(pid, d, new=False):
    if not OKID.match(pid): raise ValueError("Bad project id.")
    os.makedirs(PROJ, exist_ok=True); f = f"{PROJ}/{pid}.json"
    if not new and not os.path.exists(f): raise ValueError("There is no such project.")
    cur = json.load(open(f)) if os.path.exists(f) else {}
    if "name" in d: cur["name"] = str(d["name"])[:80] or "Untitled"
    if "state" in d: cur["state"] = d["state"]
    cur["updated"] = time.time(); json.dump(cur, open(f + ".tmp", "w"), ensure_ascii=False); os.replace(f + ".tmp", f); return cur


def new_project(d):
    first = not projects(); pid = time.strftime("%y%m%d-%H%M%S"); save_project(pid, {"name": d.get("name") or "Untitled", "state": d.get("state") or {}}, new=True)
    if first:                                   # takes sung before projects existed go to the first project
        for _, f, r in list(_requests()):
            if not r.get("project"): r["project"] = pid; json.dump(r, open(f, "w"), ensure_ascii=False, indent=1)
    return pid


def sing_score(d, wait=None):
    """A score (see singer/score.py) -> the job. With wait, blocks until the take is done or has failed."""
    from singer.score import plan
    parts, pv, pl, editor = plan(d, voice_list(), MAXLINE)
    j = make_job({"parts": parts, "part_voices": pv, "part_langs": pl, "lines": [[{"w": w, "n": len(ns)} for w, ns in l] for l in parts],
                  "notes": [n for l in parts for _, ns in l for n in ns], "seed": int(d.get("seed", 2)), "fit_octave": bool(d.get("fit_octave")),
                  "project": d.get("project"), "editor": editor, "score": True})
    if wait:
        while j["state"] not in ("done", "failed"): time.sleep(0.25)
    return j


def takes(project=None):
    out = []; jd = f"{D}/jobs"
    for jid in sorted(os.listdir(jd) if os.path.isdir(jd) else [], reverse=True):
        if os.path.exists(f"{jd}/{jid}/v1.wav") and os.path.exists(f"{jd}/{jid}/request.json"):
            try: r = json.load(open(f"{jd}/{jid}/request.json"))
            except Exception: continue
            if project and r.get("project") != project: continue
            out.append({"id": jid, "time": r.get("time"), "v1": f"/jobs/{jid}/v1.wav", "request": r})
    return out[:100]


class H(SimpleHTTPRequestHandler):
    def _json(self, code, obj):
        b = json.dumps(obj, ensure_ascii=False).encode(); self.send_response(code); self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(b))); self.end_headers(); self.wfile.write(b)

    def translate_path(self, path):
        p = os.path.normpath(urlsplit(path).path).lstrip("/")
        if p.startswith("jobs/") and p.endswith(".wav"): return os.path.join(D, p)
        if p.startswith("voices/") and p.endswith(".wav"): return voice_path(p[7:-4]) or os.path.join(D, "web", "missing")
        return os.path.join(D, "web", "index.html" if p in ("", ".") else p)

    def end_headers(self):
        self.send_header("Cache-Control", "no-store"); super().end_headers()

    def do_GET(self):
        p = urlsplit(self.path).path
        if p.startswith("/api/job/"):
            j = JOBS.get(p.rsplit("/", 1)[1])
            if not j: return self._json(404, {"error": "no such job"})
            with LOCK: return self._json(200, {k: v for k, v in j.items() if k not in ("lines", "dir")})
        if p == "/api/info": return self._json(200, {"voices": voices(), "maxline": MAXLINE, "loaded": SINGER is not None})
        if p == "/api/voices": return self._json(200, voice_list())
        if p == "/api/takes": return self._json(200, takes(parse_qs(urlsplit(self.path).query).get("project", [None])[0]))
        if p == "/api/projects": return self._json(200, projects())
        if p.startswith("/api/project/"):
            pid = p.rsplit("/", 1)[1]; f = f"{PROJ}/{pid}.json"
            if not OKID.match(pid) or not os.path.exists(f): return self._json(404, {"error": "no such project"})
            return self._json(200, json.load(open(f)))
        return super().do_GET()

    def do_POST(self):
        p = urlsplit(self.path).path; o = self.headers.get("Origin")
        if o and urlsplit(o).netloc != self.headers.get("Host"):      # another website open in the browser must not drive this server
            return self._json(403, {"error": "Requests from other sites are not allowed."})
        try:
            raw = self.rfile.read(int(self.headers["Content-Length"]))
            if p == "/api/voices":                 # the body is the audio file itself
                q = parse_qs(urlsplit(self.path).query); return self._json(200, {"id": make_voice(raw, q.get("name", [""])[0], q.get("ext", ["wav"])[0])})
            d = json.loads(raw or b"{}")
            if p.startswith("/api/voices/") and p.endswith("/delete"): delete_voice(p.split("/")[3]); return self._json(200, {"ok": True})
            if p == "/api/projects": return self._json(200, {"id": new_project(d)})
            if p.startswith("/api/project/") and p.endswith("/delete"):
                pid = p.split("/")[3]
                if OKID.match(pid) and os.path.exists(f"{PROJ}/{pid}.json"): os.remove(f"{PROJ}/{pid}.json")
                return self._json(200, {"ok": True})
            if p.startswith("/api/project/"): save_project(p.rsplit("/", 1)[1], d); return self._json(200, {"ok": True})
            if p == "/api/score":                  # the simple way in for scripts and agents: one call, waits by default
                q = parse_qs(urlsplit(self.path).query); wait = q.get("wait", ["1"])[0] != "0"; j = sing_score(d, wait)
                if j["state"] == "failed": return self._json(500, {"error": j["msg"], "id": j["id"]})
                if wait and q.get("return", [""])[0] == "wav":
                    b = open(f"{j['dir']}/v1.wav", "rb").read(); self.send_response(200); self.send_header("Content-Type", "audio/wav")
                    self.send_header("Content-Length", str(len(b))); self.end_headers(); return self.wfile.write(b)
                with LOCK: out = {k: v for k, v in j.items() if k in ("id", "state", "msg", "secs")}
                out["url"] = f"/jobs/{j['id']}/v1.wav"; out["file"] = f"{j['dir']}/v1.wav"; return self._json(200, out)
            if p != "/api/sing": return self.send_error(404)
            j = make_job(d); self._json(200, {"id": j["id"]})
        except (ValueError, KeyError, TypeError) as e:
            self._json(400, {"error": str(e)})

    def log_message(self, *a): pass


if __name__ == "__main__":
    threading.Thread(target=worker, daemon=True).start(); print(f"http://localhost:{PORT}", flush=True)
    ThreadingHTTPServer((os.environ.get("HOST", "127.0.0.1"), PORT), H).serve_forever()
