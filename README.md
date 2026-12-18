# Neume Singer Flash

Write a melody, enter the lyrics and supply a short clip of one singer. Flash renders a solo vocal as a 44.1 kHz mono WAV on your computer.

The Direct 2B release keeps your existing scores, projects and voices. To upgrade, install the new requirements in a fresh environment, run `python setup_models.py` and restart the server. The previous voice conversion checkout is no longer used.

## How it works

```mermaid
flowchart LR
    notes[Notes] --> curve[Pitch curve]
    words[Lyrics] --> phones[Phonemes]
    phones --> w9[W9 words model]
    curve --> w9
    w9 --> bridge[Timing and pronunciation]
    curve --> tone[Harmonic guide]
    bridge --> direct[Direct 2B]
    tone --> direct
    words --> direct
    ref[Voice clip] --> direct
    direct --> codec[Audio decoder]
    codec --> wav[Mono WAV]
    classDef input fill:#f0edff,color:#352573,stroke:#9985df
    classDef pitch fill:#ffedcf,color:#643608,stroke:#d49a37
    classDef timing fill:#d9edff,color:#123e69,stroke:#6b9ec8
    classDef voice fill:#c6f6db,color:#103d2d,stroke:#55aa80
    class notes,words,ref input
    class curve,tone pitch
    class phones,w9,bridge timing
    class direct,codec,wav voice
```

The pitch model adds slides, vibrato and small pitch variations to your notes. W9 aligns the phonemes to those notes. A learned bridge passes the words, voicing and timing to the voice model at 25 frames per second. The voice model combines them with the reference and a pitch guide, then generates a vocal in 50 sampling steps. It renders each part of a chord separately and mixes the parts on the score timeline.

## Install

Use Python 3.12 and a recent PyTorch build for your hardware. The renderer selects CUDA, Apple Silicon (MPS) or CPU, in that order. CPU inference needs more memory and can be slow.

```bash
git clone https://github.com/neumosys/neume-singer-flash.git
cd neume-singer-flash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python setup_models.py
python setup_models.py --check
```

Setup downloads about 6.2 GB into `models/`. The last command verifies every file against [the manifest](model_files.json) offline. You can set `MODEL_DIR` to store the files elsewhere. If you skip setup, the server downloads missing files on the first render.

### With Docker (Linux with an NVIDIA GPU)

```bash
docker build -t neume-singer-flash .
```

```bash
docker run --gpus all -p 127.0.0.1:8766:8766 -v flash-data:/data neume-singer-flash
```

Then open http://localhost:8766. The models are downloaded into the `/data` volume on the first Sing, and your voices,
projects and takes are kept there too. You need the NVIDIA Container Toolkit for `--gpus all`. On a Mac, use the pip
install above: Docker cannot use the Apple GPU.

## Use it

### In the browser

```bash
python server.py
```

Open http://localhost:8766 in Chrome. Add an 8–12 second solo voice clip under Singers before your first render.

1. **Notes.** Click the grid to add a note, open a `.mid` file, or press Record and play on a MIDI keyboard or the
   computer keys. Notes that sound together are sung as separate voices and mixed.
2. **Words.** Double-click a note and type its word. Space moves to the next note; `~` holds the word before it on a
   new pitch.
3. **Singers.** Select notes and pick who sings them from the Singer menu. Add your own voices under Singers.
4. **Sing.** Each take is saved with its project and can be played, loaded back or downloaded.

The server keeps the models loaded between renders.

MIDI keyboards work only when the page is opened on `localhost`, because browsers require a secure context for Web MIDI.
To reach the page from other devices on your network, start it with `HOST=0.0.0.0 python server.py`. There is no
password, so do this only on a network you trust.

### From a script or an AI agent

Everything the page does is also one HTTP call or one command, so a local agent can write a score and get a WAV back.
Start the server once with `python server.py`. Add a reference with `python cli.py --add-voice clip.wav --name Asha`.

A score is JSON, with time in beats:

```json
{
  "bpm": 112,
  "notes": [
    {"beat": 0,   "len": 0.5, "pitch": "A3", "word": "आज"},
    {"beat": 0.5, "len": 0.5, "pitch": "B3", "word": "~"},
    {"beat": 1,   "len": 1,   "pitch": "D4", "word": "फेरि"},
    {"beat": 1,   "len": 1,   "pitch": "B3"}
  ]
}
```

- `bpm`: tempo. Default 112.
- `singer`: the default singer, by id or name. List them with `GET /api/voices` or `python cli.py --voices`. Left
  out, the first voice is used.
- `devanagari`: `"ne"` (default) or `"hi"`: whether Devanagari words are sung as Nepali or Hindi. Words in Latin
  letters are sung as English.
- `seed`: change it for a different take of the same score. Default 2.
- `fit_octave`: `true` moves each line to its singer's octave.
- `notes`, each with:
  - `beat` and `len`: where the note starts and how long it is, in beats.
  - `pitch`: a name such as `C#4` or `Db4` (C4 is middle C, MIDI 60), or a MIDI number.
  - `word`: the word sung on this note. `~` holds the word before it on a new pitch. Put a whole word on its first
    note, not one syllable per note.
  - `singer`: who sings this note, if not the default.
  - `new_line`: `true` to start a new sung line at this note.

Rules worth knowing:

- A line is one singer's run of notes with no rest of a beat or more in it. A line can be at most 12 seconds long, so
  leave a rest of at least one beat between phrases, or set `new_line`.
- Notes of one singer that sound together are a chord: each becomes its own voice, sung apart and mixed. A harmony note
  with no `word` sings the word it sounds with.
- Keep each singer near the range of their clip. Notes far outside it can shift octaves.

Sing it with one call. It answers when the audio is ready:

```bash
curl -s -X POST http://localhost:8766/api/score -H 'Content-Type: application/json' -d @example_score.json
```

```json
{"id": "1214-174050", "state": "done", "secs": 7.4, "url": "/jobs/1214-174050/v1.wav", "file": "/path/to/jobs/1214-174050/v1.wav"}
```

Add `?return=wav` to get the audio itself as the response (44.1 kHz mono WAV). Add `?wait=0` to get the id at once and
poll `GET /api/job/<id>` instead. A score that cannot be sung answers with status 400 and `{"error": "..."}` saying
what to change. Add `"project": "<id>"` (from `GET /api/projects`) to make the take show up in that project on the page.

The same from the command line:

```bash
python cli.py example_score.json -o out.wav
```

```bash
python cli.py --voices
```

```bash
python cli.py --add-voice clip.wav --name Asha
```

`cli.py` uses the running server if there is one, and otherwise loads the singer itself for each call.

### From Python

```python
from singer.engine import Singer

singer = Singer("models")  # Put my_voice.wav in models/voices/
wav, start = singer.sing_line(
    [["आज", [[0.5, 0.75, 57], [0.77, 1.02, 59]]], ["फेरि", [[1.04, 1.55, 62]]]],
    lang="ne", voice="my_voice",
)
```

This is the lowest level: one line, one singer, times in seconds, words as `[word, [[start, end, MIDI pitch], ...]]`.

## Your own voices

A voice is a short clip of one person singing or speaking with no music behind it. 8 to 12 seconds is best; 3 seconds
is the least. Add one under Singers in the page, with `python cli.py --add-voice`, or with
`POST /api/voices?name=<name>&ext=<wav|mp3|flac|m4a>` and the audio file as the body. The clip is trimmed to its best
12 seconds and kept in `voices/` on your own computer. Use only voices you have the right to use.

Keep the melody inside the singer's comfortable range. Notes far above or below the clip can sound strained or land in the wrong octave. The page has octave up and down buttons in Settings.

## Languages

The editor and score interface support English, Nepali and Hindi. Enter Hindi and Nepali in Devanagari and choose the correct language. Latin letters are treated as English.

The voice model was fine-tuned on 15 languages. The other 12 are experimental through `Singer.sing_line` with an explicit language code. They are Arabic, German, Spanish, French, Indonesian, Italian, Korean, Punjabi, Portuguese, Russian, Turkish and Mandarin. Only English, Hindi and Nepali have been evaluated by ear.

## Models

| Component | Download |
|---|---:|
| Words and pitch models | 260 MB |
| Direct 2B voice model and bridge | 4.37 GB |
| Text encoder and audio codec | 1.54 GB |

The [Flash weights](https://huggingface.co/neumosys/neume-singer-flash) include the Direct 2B checkpoint at step 17,712. Neumosys used a private collection of songs with timed lyrics for training and fine-tuning. This repository contains inference code only.

## Limits and known problems

- Split lines longer than 12 seconds at a rest or with `new_line`.
- Words can blur together. Very short notes (under about 150 ms) can swallow a consonant.
- The words model rejects unfamiliar phonemes and reports the sounds and input words.
- The same seed can give different audio on different hardware.

## Licence

The project code is GPL-3.0. See [LICENSE](LICENSE). Individual source files retain their stated terms, including [Apache 2.0](licenses/Apache-2.0.txt).

Neumosys weights and adaptations are licensed separately under CC BY-NC 4.0. You may use, share and adapt them for non-commercial purposes with credit to Neumosys. Commercial use needs a licence from Neumosys. See [MODEL_LICENSE](MODEL_LICENSE).

### Neume name and logo

The Neume name, logo and icons in `web/brand` and `web/favicon.*` are trademarks and copyrighted works of Neumosys,
all rights reserved. They are not covered by the GPL-3.0 licence of the code. You may run and share unmodified copies
with them in place; a modified version, a fork under another name, or a product built on this code must remove or
replace them. See `web/brand/NOTICE.md`.

The fonts in `web/fonts` (Unbounded and Inter Tight) are used under the SIL Open Font License 1.1.

## Responsible use

Do not use this to imitate a real person's voice without their permission, or to pass off generated singing as a
recording of a real artist.
