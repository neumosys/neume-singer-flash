

# Neume Singer Flash

Notes and lyrics in, singing out.

You give it a melody (notes) and the words. It sings them in the voice of a short reference clip you supply.
It runs on a laptop: about 8 seconds per sung line on an Apple M5 Max once the models are loaded, and about 6 seconds
on an NVIDIA RTX A4000.

https://github.com/user-attachments/assets/cd00552d-2ef6-41b6-bd71-621aaa762388

Flash is the fast, single-pass singer from [Neume](https://neume.io). The code is released under GPL-3.0. Its models are released
under CC BY-NC 4.0 (non-commercial) and were trained on proprietary data (see Models).

## What it does

- Sings a melody you write, note for note, with the words you write.
- Takes notes from a piano-roll page in the browser, a MIDI keyboard, a `.mid` file, or a JSON score.
- Several singers in one song, and chords sung as separate voices.
- Copies the voice from a clip of about 10 seconds of someone singing or speaking.
- Adds a human pitch line (slides, vibrato, small drifts) instead of flat, stepped notes.

## What it does not do

- No backing music. It makes the voice only.
- No melody writing. You bring the notes.
- One line at a time: a sung phrase can be up to 12 seconds. Longer songs are sung line by line and joined.
- Words are usually clear, but the tone has some buzz and can sound a little robotic on long held notes.

## How it works

```
words ──► phonemes (espeak-ng) ─┐
                                ├─► words model ──► speech features ─┐
notes ──► pitch-curve model ────┘                                    ├─► Seed-VC ──► singing
                                                  reference clip ────┘
```

1. **Phonemes.** espeak-ng turns each word into its sounds.
2. **Pitch curve.** A small flow model turns the written notes into the pitch line a singer would actually produce.
3. **Words model.** A flow model produces speech features (the kind a speech recogniser hears) for those sounds, timed
   to the notes and shaped by the pitch line.
4. **Voice.** [Seed-VC](https://github.com/Plachtaa/seed-vc) (its 44 kHz singing model) renders those features at that
   pitch in the voice of your reference clip.

## Install

Python 3.10 or 3.11. A GPU is optional; Apple Silicon and CUDA both work.

```bash
git clone https://github.com/neumosys/neume-singer-flash.git
cd neume-singer-flash
python -m venv .venv && source .venv/bin/activate
pip install torch torchaudio
pip install -r requirements.txt
python setup_models.py
pip install -r seed-vc/requirements.txt
```

`setup_models.py` clones Seed-VC at the commit we tested and downloads the model files (about 0.3 GB of ours, plus
Seed-VC's own).

### With Docker (Linux with an NVIDIA GPU)

```bash
docker build -t neume-singer-flash .
```

```bash
docker run --gpus all -p 8766:8766 -v flash-data:/data neume-singer-flash
```

Then open http://localhost:8766. The models are downloaded into the `/data` volume on the first Sing, and your voices,
projects and takes are kept there too. You need the NVIDIA Container Toolkit for `--gpus all`. On a Mac, use the pip
install above: Docker cannot use the Apple GPU.

## Use it

### In the browser

```bash
python server.py
```

Open http://localhost:8766 in Chrome.

1. **Notes.** Click the grid to add a note, open a `.mid` file, or press Record and play on a MIDI keyboard or the
   computer keys. Notes that sound together are sung as separate voices and mixed.
2. **Words.** Double-click a note and type its word. Space moves to the next note; `~` holds the word before it on a
   new pitch.
3. **Singers.** Select notes and pick who sings them from the Singer menu. Add your own voices under Singers.
4. **Sing.** Each take is saved with its project and can be played, loaded back or downloaded.

The first request loads the models (about a minute and a half). After that a line takes a few seconds.

MIDI keyboards work only when the page is opened on `localhost`, because browsers require a secure context for Web MIDI.
To reach the page from other devices on your network, start it with `HOST=0.0.0.0 python server.py`. There is no
password, so do this only on a network you trust.

### From a script or an AI agent

Everything the page does is also one HTTP call or one command, so a local agent can write a score and get a WAV back.
Start the server once (`python server.py`) and keep it running; the singer then stays loaded.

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
- Keep each singer near the range of their clip. Notes far outside it come out hoarse.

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

`cli.py` uses the running server if there is one, and otherwise loads the singer itself, which takes a minute or two
each time.

### From Python

```python
from singer.engine import Singer

singer = Singer("models", "seed-vc")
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

Keep the melody inside the singer's comfortable range. Notes far above or below what the clip covers come out hoarse
or strained. The page has octave up and down buttons in Settings.

## Languages

The words model was trained on sung lines in 16 languages: English, Hindi, Nepali, Arabic, Spanish, Korean, Turkish,
Portuguese, French, Russian, Hebrew, Indonesian, Italian, Chinese, German and Punjabi.

We have listened to and rated only English, Hindi and Nepali. Treat the others as untested.

Write Hindi and Nepali in Devanagari. Romanized text is read as English and will sound wrong.

## Models

| Model | Size | What it is |
|---|---|---|
| Words model | 228 MB | Flow model, phonemes and pitch line to speech features |
| Pitch-curve model | 32 MB | Flow model, notes to a sung pitch line |
| Seed-VC | downloaded by its own code | Voice rendering, 44 kHz singing model |

### Training data

The words model and the pitch-curve model were trained by Neume on proprietary data: a private collection of songs
with timed lyrics. That data is not part of this release and cannot be shared. The code here runs the trained models;
training code is not included.

Seed-VC was trained by its authors; see its repository for details.

## Limits and known problems

- A line longer than 12 seconds is refused. Split it.
- Very short notes (under about 150 ms) can swallow a consonant.
- A sound that espeak-ng produces but the words model never saw is refused with a message naming the word.
- The same seed gives the same audio on the same machine. Different hardware can give slightly different audio.

## Licence

The code is GPL-3.0. See `LICENSE`. The model files and the Neume branding have their own terms, below.

This project depends on:

- [Seed-VC](https://github.com/Plachtaa/seed-vc), GPL-3.0. Cloned at setup, not copied into this repository.
- [espeak-ng](https://github.com/espeak-ng/espeak-ng), GPL-3.0.
- BigVGAN, RMVPE and Whisper, loaded by Seed-VC under their own licences.

The model files are licensed separately under CC BY-NC 4.0: free to use, share and adapt for non-commercial purposes,
with credit to Neumosys. Commercial use needs a licence from Neumosys. See `MODEL_LICENSE`.

### Neume name and logo

The Neume name, logo and icons in `web/brand` and `web/favicon.*` are trademarks and copyrighted works of Neumosys,
all rights reserved. They are not covered by the GPL-3.0 licence of the code. You may run and share unmodified copies
with them in place; a modified version, a fork under another name, or a product built on this code must remove or
replace them. See `web/brand/NOTICE.md`.

The fonts in `web/fonts` (Unbounded and Inter Tight) are used under the SIL Open Font License 1.1.

## Responsible use

Do not use this to imitate a real person's voice without their permission, or to pass off generated singing as a
recording of a real artist.
