"""A score, the simple way to ask for singing (used by POST /api/score and cli.py):

  {"bpm": 112,
   "singer": "asha",                     # default singer: a voice id or name from GET /api/voices (left out: the first voice)
   "devanagari": "ne",                   # "ne" or "hi": how Devanagari words are sung (default "ne"); Latin letters are sung as English
   "notes": [{"beat": 0, "len": 1, "pitch": "D4", "word": "आज"},        # beat and len in beats; pitch is a name ("C#4", "Db4") or a MIDI number
             {"beat": 1, "len": 1, "pitch": 64, "word": "~"},           # "~" holds the word before it on a new pitch
             {"beat": 1, "len": 1, "pitch": "C#4", "singer": "ravi"}]}   # per-note singer; a harmony note with no word sings the word it sounds with

plan() turns that into what the singer needs, the same way the page does: one singer's notes at a time; notes of one singer
that sound together become separate voices; each voice is cut into lines at a rest of one beat or more (or at "new_line": true),
since one line may be at most 12 s long; each line gets its language from its script."""
import re

HOLD, NAMES = "~", {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}


def pitch(v):
    if isinstance(v, (int, float)): return int(v)
    m = re.fullmatch(r"\s*([A-Ga-g])([#b♯♭]?)(-?\d)\s*", str(v))
    if not m: raise ValueError(f"'{v}' is not a pitch. Use a name like C#4 or a MIDI number like 61.")
    return NAMES[m[1].upper()] + {"": 0, "#": 1, "♯": 1, "b": -1, "♭": -1}[m[2]] + 12 * (int(m[3]) + 1)


def plan(score, voices, maxline=12.0):
    """-> (parts, part_voices, part_langs, editor). voices = [{"id", "name"}, ...] that exist. Raises ValueError with a plain reason."""
    bpm = float(score.get("bpm", 112)); k = 60.0 / bpm
    if not 20 <= bpm <= 300: raise ValueError("bpm must be between 20 and 300.")
    ids = {v["id"]: v["id"] for v in voices}; ids.update({str(v.get("name", "")).lower(): v["id"] for v in voices if v.get("name")})
    def who(x):
        if x in (None, ""): return ""
        if x in ids: return ids[x]
        if str(x).lower() in ids: return ids[str(x).lower()]
        raise ValueError(f"There is no singer called '{x}'. The singers are: " + ", ".join(v["id"] for v in voices) + ".")
    default = who(score.get("singer")) or (voices[0]["id"] if voices else ""); dev = "hi" if score.get("devanagari") == "hi" else "ne"; ns = []
    for i, n in enumerate(score.get("notes") or []):
        try: s, ln = float(n["beat"]), float(n["len"])
        except (KeyError, TypeError, ValueError): raise ValueError(f"Note {i + 1} needs a 'beat' and a 'len' (both in beats).")
        if ln <= 0 or s < 0: raise ValueError(f"Note {i + 1} has a bad beat or len.")
        v = who(n.get("singer")) or default
        if not v: raise ValueError("There are no singers yet. Add a voice first (python cli.py --add-voice clip.wav).")
        ns.append({"s": s, "e": s + ln, "p": pitch(n.get("pitch")), "w": str(n.get("word") or "").strip(), "br": bool(n.get("new_line")), "v": v})
    if not ns: raise ValueError("The score has no notes.")
    ns.sort(key=lambda n: (n["s"], -n["p"]))
    for i, a in enumerate(ns):                    # a small overlap within one singer is a slip and gets trimmed; a big one is a chord
        for b in ns[i + 1:]:
            if b["s"] >= a["e"] - 1e-6: break
            o = min(a["e"], b["e"]) - b["s"]
            if a["v"] == b["v"] and b["s"] > a["s"] + 1e-6 and o < 0.5 * min(a["e"] - a["s"], b["e"] - b["s"]): a["e"] = max(a["s"] + 0.05, b["s"]); break
    order, tracks = [], []
    for n in ns:
        if n["v"] not in order: order.append(n["v"])
    for v in order:                               # per singer: first free voice, the top note of a chord first
        ends, base = [], len(tracks)
        for n in ns:
            if n["v"] != v: continue
            t = next((i for i, e in enumerate(ends) if e <= n["s"] + 1e-6), None)
            if t is None: t = len(ends); ends.append(0); tracks.append([])
            ends[t] = n["e"]; n["t"] = base + t; n["ew"], n["inh"], n["real"] = n["w"], False, ""; tracks[base + t].append(n)
    for t, notes in enumerate(tracks):            # a harmony note with no word sings the word it sounds with
        last = ""
        for n in notes:
            if not n["ew"] and t > 0:
                best, bo = None, 0.0
                for m in ns:
                    if m["t"] < t and m["ew"]:
                        o = min(m["e"], n["e"]) - max(m["s"], n["s"])
                        if o > bo + 1e-9: best, bo = m, o
                if best: n["ew"], n["real"], n["inh"] = best["ew"], best["real"], True
            if not n["real"]: n["real"] = last if n["ew"] == HOLD else n["ew"]
            if n["real"]: last = n["real"]
    parts, pv, pl = [], [], []
    for notes in tracks:
        line = None
        for i, n in enumerate(notes):
            at = f"the note at beat {n['s']:g}"
            if not n["ew"]: raise ValueError(f"{at.capitalize()} has no word. Give it a word, or '~' to hold the word before it.")
            if line is None or n["br"] or n["s"] - notes[i - 1]["e"] >= 1 - 1e-6: line = []; parts.append(line); pv.append(n["v"])
            sec = [round(n["s"] * k, 4), round(n["e"] * k, 4), n["p"]]
            if n["ew"] == HOLD:
                if line: line[-1][1].append(sec)
                elif n["inh"] and n["real"]: line.append([n["real"], [sec]])
                else: raise ValueError(f"A line starts with a held note ({at}). Give its first note a word.")
            else: line.append([n["ew"], [sec]])
    for line in parts:
        d = line[-1][1][-1][1] - line[0][1][0][0]
        if d > maxline: raise ValueError(f"The line starting '{line[0][0]}' is {d:.1f} s long; one line can be at most {maxline:.0f} s. Leave a rest of a beat or more, or set \"new_line\": true on a note.")
        pl.append(dev if re.search("[ऀ-ॿ]", "".join(w for w, _ in line)) else "en")
    editor = {"bpm": bpm, "notes": [{"s": n["s"], "e": n["e"], "p": n["p"], "w": n["w"], "br": n["br"], "v": n["v"]} for n in ns]}
    return parts, pv, pl, editor
