"""Neume Singer Flash from the command line.

  python cli.py example_score.json -o out.wav       sing a score (the format is in singer/score.py)
  python cli.py --voices                            list the singers
  python cli.py --add-voice clip.wav --name Asha    make a new singer from an audio clip

If the server is running (python server.py) it is used, so the singer is already loaded and a line takes seconds.
Otherwise the singer is loaded here first, which takes a minute or two. --server picks another address, --no-server skips it."""
import argparse, json, os, shutil, sys, urllib.error, urllib.parse, urllib.request

D = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, D)


def call(base, path, body=None, raw=False):
    r = urllib.request.Request(base + path, data=body if raw or body is None else json.dumps(body).encode(), headers={} if raw or body is None else {"Content-Type": "application/json"})
    try: return urllib.request.urlopen(r, timeout=3600).read()
    except urllib.error.HTTPError as e:
        try: msg = json.loads(e.read())["error"]
        except Exception: msg = str(e)
        sys.exit("Error: " + msg)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("score", nargs="?", help="a score JSON file, or - for stdin"); ap.add_argument("-o", "--out", default="out.wav")
    ap.add_argument("--voices", action="store_true"); ap.add_argument("--add-voice"); ap.add_argument("--name", default="")
    ap.add_argument("--server", default=f"http://127.0.0.1:{os.environ.get('PORT', 8766)}"); ap.add_argument("--no-server", action="store_true")
    a = ap.parse_args(); base = None
    if not a.no_server:
        try: urllib.request.urlopen(a.server + "/api/info", timeout=2); base = a.server
        except Exception: pass
    if base is None: import server            # same code, in this process
    if a.voices:
        for v in (json.loads(call(base, "/api/voices")) if base else server.voice_list()): print(f"{v['id']}\t{v['name']}\t{v['secs']} s\t{'yours' if v['own'] else 'built in'}")
        return
    if a.add_voice:
        raw = open(a.add_voice, "rb").read(); ext = os.path.splitext(a.add_voice)[1].lstrip(".") or "wav"; name = a.name or os.path.splitext(os.path.basename(a.add_voice))[0]
        try: vid = json.loads(call(base, f"/api/voices?name={urllib.parse.quote(name)}&ext={ext}", raw, raw=True))["id"] if base else server.make_voice(raw, name, ext)
        except ValueError as e: sys.exit(f"Error: {e}")
        print(vid); return
    if not a.score: ap.error("give a score file, or --voices, or --add-voice")
    score = json.load(sys.stdin if a.score == "-" else open(a.score))
    if base: open(a.out, "wb").write(call(base, "/api/score?return=wav", score))
    else:
        try: j = server.sing_score(score)
        except ValueError as e: sys.exit(f"Error: {e}")
        try: server.run(j)
        except Exception as e: sys.exit(f"Error: {e}")
        shutil.copy(f"{j['dir']}/v1.wav", a.out)
    print(a.out)


if __name__ == "__main__": main()
