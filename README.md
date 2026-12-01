# vlm-retagger

Re-tags a [PhotoPrism](https://www.photoprism.app/) library with a local vision-language model. PhotoPrism's built-in
classifier gives a few generic labels, often wrong ones (helicopters as "Hummingbird"). This script asks a vision model
on your own GPU for labels, a caption, a Subject and Notes for every photo and video, and writes them back to
PhotoPrism.

- **Nothing leaves your network.** The script pulls thumbnails from PhotoPrism and talks to a model server you run.
- **It keeps what matters.** Text a person typed (or emptied) and real captions from the files stay. The deliberate
  exceptions, for text from the files only: camera junk captions (`SDR` and the like) and binary garbage are replaced,
  a copyright line moves to the Copyright field, and a Subject (usually an event tag) moves to Keywords. The built-in
  classifier's labels, and labels an earlier run wrote, are retired where the new labels don't cover them; location
  labels and a person's labels stay. Labels PhotoPrism split in two over a spelling (Go-Kart beside Go Kart) are
  merged.
- **Every write is logged and can be undone,** photo by photo or run by run.
- **Videos count too:** frames are picked where the picture changes (a launch, a turn), not at even intervals.
- **Raws PhotoPrism can't show** (no thumbnail, only its placeholder icon) are shown to the model as the JPEG preview
  the raw file itself carries.
- **Search finds what it writes,** yours and your AI assistant's: PhotoPrism 261029's MCP server lets assistants
  search the library, and they find photos by the labels, caption and Subject this writes. (Notes aren't in
  PhotoPrism's search index.)

## What it writes

Three items from the library it was built for, with the model's answer as it went into PhotoPrism. Labels under 0.9
confidence are left out; the others are mapped to the vocabulary, with broad parents added.

### A video: eight frames picked where the picture changes

![Eight frames picked from a phone video of a model rocket launch: the rocket on its pad, liftoff, the climb until it
is a dot against the clouds, and the parachute](docs/examples/rocket-launch-frames.jpg)

- **Subject:** model rocket launch and recovery
- **Caption:** A red model rocket sits on a launch pad on a dirt road and lifts off with white smoke, climbing into an
  overcast sky. The rocket ascends high against clouds and later descends under a small parachute.
- **Notes:** The launch site is a muddy dirt track with puddles and green vegetation on both sides under a cloudy sky,
  consistent with early summer conditions. The rocket is on a small tripod launch pad with a wire leading to the
  ground. After liftoff a white exhaust plume is visible, and the rocket becomes a small dot high in the sky before a
  parachute deploys for descent.
- **Labels:** Rocket, Launch Pad, Dirt Road, Parachute, Sky, Cloud (puddle, 0.85, left out)

### A registration read off a helicopter in flight

![A helicopter in flight under a grey sky with a fertilizer spreader bucket hanging below it; its registration is on
the engine cowling](docs/examples/helicopter-registration.jpg)

- **Subject:** Helicopter carrying suspended cargo basket
- **Caption:** A helicopter with registration SE-JLH flies in an overcast sky while carrying a suspended cargo basket
  below it. Power lines and a blurred tree branch are visible in the foreground.
- **Notes:** The helicopter has blue and yellow markings on the tail and fuselage and is in flight against a cloudy
  sky. A metal basket with a funnel-shaped container hangs from a cable beneath the helicopter. The foreground shows
  out-of-focus power lines and foliage, suggesting a view from ground level.
- **Labels:** Helicopter, Aircraft (its parent), Cargo Basket, Sky, Power Line (tree, 0.7, left out)

It was a forest fertilization flight: the funnel-shaped container is the spreader.

### A raw PhotoPrism couldn't show

PhotoPrism had only its placeholder icon for this Nikon NEF. The model saw the JPEG preview the file itself carries:

![Wind turbines across a desert at dusk, seen from a moving car on a highway, with power lines
overhead](docs/examples/wind-farm-raw-preview.jpg)

- **Subject:** Wind farm viewed from highway at dusk
- **Caption:** A row of wind turbines stretches across a desert landscape with mountains in the background at dusk. A
  highway runs in the foreground with a blurred car on the shoulder and power lines overhead.
- **Notes:** The scene shows a large wind farm in a dry, scrubby desert area with low vegetation. The sky is pale with
  twilight colors near the horizon. Distant lights are visible behind the turbines. The road in the foreground has a
  yellow line and appears to be in motion blur, suggesting the photo was taken from a moving vehicle.
- **Labels:** Wind Turbine, Highway, Mountain, Desert (power line, 0.88, and car, 0.85, left out)

How accurate it is depends a lot on the model you use, but it should be far better than PhotoPrism's built-in
classifier.

Status: tested on PhotoPrism 261029 and 261007 with its SQLite database. Other PhotoPrism builds may behave
differently; what the code relies on is listed in [`classifier/AGENTS.md`](classifier/AGENTS.md).

## How it works

```
list  ──▶  frames (videos)  ──▶  infer (GPU)  ──▶  plan  ──▶  apply  (──▶  undo [--write])
```

1. **list** pages the library into a local SQLite store.
2. **frames** downloads each video, picks 8 informative frames (16 for videos over 5 minutes) in a locked-down container
   without network, and deletes the downloaded video.
3. **infer** sends each photo's 1280 px thumbnail (or a video's frames), with the month and place it was taken, to the
   model in one request, and stores the JSON answer: labels with confidences, caption, Subject, Notes.
4. **plan** reads each photo as it is now and plans its writes: labels are mapped to one vocabulary
   (`config/vocabulary.txt`), broad parents are added (Helicopter → Aircraft), labels under 90% confidence are dropped,
   and text is to be written with PhotoPrism's `vision` source tag, so a rescan of the files can't overwrite it. The
   plans go to a file, to read before anything is written.
5. **apply** writes a plans file's photos, each only while its plan is still the same: a photo someone edited since
   is left alone. Without a file it plans and writes in one go. Photos in PhotoPrism's review queue are written too;
   an edit takes them out of review.
6. **undo** reverts logged writes, newest first, checks each against PhotoPrism, and leaves alone anything a person
   changed since. Labels a person changed after a run are theirs: later runs leave them as they are.

frames, infer, plan and apply resume where they stopped, and stop cleanly at a set time, after N items, on a `STOP` file next
to the store, or on Ctrl-C. `roll` runs all three month by month, newest first, so a long run writes as it goes.

What it reads, writes and leaves alone, rule by rule, is in [`docs/spec.md`](docs/spec.md).

## Other ways to do this

As of late 2026, nothing else tags a PhotoPrism library this way:

- **PhotoPrism's own vision job** labels and captions photos with an Ollama or OpenAI-compatible model. It asks one
  photo at a time, with separate requests for the labels and the caption. It writes no Subject or Notes, doesn't
  describe videos, and has no vocabulary mapping and no undo. If none of that matters to you, it is the simpler route.
- **Scripts posted in [PhotoPrism issue #3438](https://github.com/photoprism/photoprism/issues/3438)** (2023–24) go
  through the REST API with Ollama or LocalAI, as this does. They are snippets: one photo at a time, with no guards,
  no undo and no video.
- **[photoprism-vision](https://github.com/photoprism/photoprism-vision)** is a proxy that PhotoPrism calls; its docs
  now call it a playground.
- **For other photo managers:** [photo-tagger](https://github.com/jbsilva/photo-tagger) writes XMP sidecars with a
  vocabulary and an undo, and [immich-analyze](https://github.com/timasoft/immich-analyze) describes Immich libraries
  with Ollama or llama.cpp.

## What you need

- **PhotoPrism** (tested on 261029 and 261007) and a shell in its container, to create the script's user and clients.
- **Python 3.14** (what it is developed and tested on; 3.12 or newer likely works) and `truststore`.
- **A model server** with an OpenAI-compatible API that takes images and enforces a JSON schema (below).
- **Docker,** for videos and for raws without a thumbnail.
- **A backup** before every write run: at least a copy of PhotoPrism's database (its `index.db` taken with the app
  stopped, or a dump if it runs on MariaDB), better a snapshot of its whole storage.
- **A GPU, or an Apple Silicon Mac,** with memory for a vision model: 8 GB is tight for a small one, 10–12 GB
  comfortable (below).

## Setup

1. **Install:** `python -m pip install --require-hashes -r requirements.txt`, then
   `python -m classifier.fetch_rules`. That fetches PhotoPrism's own label rules (`rules.yml` of build 261007,
   checked by SHA-256) into `config/`: the vocabulary uses them for terms of its own it doesn't know. They are
   PhotoPrism's, under its AGPL-3.0, and not part of this repo. You can put your own file in the same format there
   instead; an empty one turns that mapping off.
2. **PhotoPrism access.** In the PhotoPrism container, create a user for the script and two OAuth clients bound to it
   (a client keeps working with web login off; each command prints its ID and secret once):
   ```
   photoprism users add --name "Classifier" --role admin --no-login classifier
   photoprism clients add --name "classifier-read" --scope "photos labels read" classifier
   photoprism clients add --name "classifier-write" --scope "photos" classifier
   ```
   The read client also lists the library's labels, so that a label goes in under the spelling PhotoPrism already
   has. A read client made with `--scope "photos read"` gets the labels with
   `photoprism clients mod --scope "photos labels read" <client ID>` (flags before the ID).
   Put them in `temp.local/photoprism.env`:
   ```
   PHOTOPRISM_URL=https://photoprism.example:2342
   PHOTOPRISM_READ_CLIENT_ID=…
   PHOTOPRISM_READ_CLIENT_SECRET=…
   PHOTOPRISM_WRITE_CLIENT_ID=…
   PHOTOPRISM_WRITE_CLIENT_SECRET=…
   ```
   Then `python -m classifier.check_api` checks the read client: token, the label list, thumbnails, a video download,
   and that a write is refused.
3. **Turn PhotoPrism's own classifier off:** `PHOTOPRISM_LABELS_MODEL=none` in the app's environment (261007). While it
   is on, an index or `optimize` puts its labels back on photos the script has already written.
4. **A model server** (next section), named by environment variables: `MODEL_URL` (default
   `http://127.0.0.1:8095`), `MODEL_NAME` (default `glimmer`), `MODEL_KWARGS` (sent as `chat_template_kwargs`;
   default `{"reasoning_strength": "low"}`, which is Glimmer's; use `{}` for other models) and `MODEL_EXTRA` (more
   top-level request fields as JSON, such as Ollama's `{"reasoning_effort": "none"}`).
5. **The frames image,** for videos and raw previews:
   `docker build -t vlm-retagger-frames classifier/picker` (or name another local image with python3, numpy
   and ffmpeg in `FRAMES_IMAGE`). It is Alpine with ffmpeg, Python and numpy, a few hundred MB, and runs without
   network, as nobody, on a read-only root.

## The model

Which model and server is up to you: anything that serves `/v1/chat/completions` with image input and
`response_format: {"type": "json_schema", …}` will do. Check the answers on a few photos before a long run:
`infer --limit 3`, then `plan` and read the plans.

**What we used: llama.cpp.** The library above was answered through its `llama-server`:

```
llama-server -m <model.gguf> --mmproj <mmproj.gguf> --jinja -c 32768 --alias glimmer --port 8095
```

Add `--parallel N` and pass `infer --parallel N` to ask several photos at once.

**Probably easier: [Ollama](https://ollama.com/),** which serves the same OpenAI-compatible API. We tried it with
Ornith 1.5 9B on Ollama 0.40.13 (every answer came back valid under the schema, images included); your mileage may
vary:

```
ollama pull ornith-1.5:9b
set MODEL_URL=http://127.0.0.1:11434
set MODEL_NAME=ornith-1.5:9b
set MODEL_KWARGS={}
set MODEL_EXTRA={"reasoning_effort": "none"}
```

(In PowerShell `$env:MODEL_URL = "…"`, with single quotes around JSON: `$env:MODEL_EXTRA = '{"reasoning_effort":
"none"}'`; elsewhere `export MODEL_URL=…`.) `MODEL_EXTRA` turns Ornith's thinking off, which made it twice as fast
and its answers closer to Glimmer's. With 24 GB or more, `muse-glimmer:30b` instead (below).

**Models at the time of writing (November 2026).** Vision models move fast: check what is new and better before you
start, and compare on your own photos (`classifier.gold` builds a gold set and scores label precision and recall).
Whatever you pick, look at its first answers: a small model that always thinks first may return nothing at all
under the JSON schema (qwen3-vl:8b did). Nemotron Nano 12B v2 VL (llama.cpp, ~10 GB) was faster than Ornith on the
same items but misread and invented more.

| Model | Memory | Notes |
|---|---|---|
| Muse Glimmer 30B | 24 GB or more (Ollama: `muse-glimmer:30b`, 18 GB; `30b-mlx` for Macs) | What the examples above came from, through llama.cpp. The most accurate and the least inventive of the models we compared: it read local scenes and inscriptions the others got wrong. Thinks before it answers (reasoning strength "low" is its minimum). |
| Ornith 1.5 9B | about 7.2 GB on the card, so 8 GB is tight and 10–12 GB comfortable (Ollama: `ornith-1.5:9b`) | For the cards most people have. On a sample of the photos and videos above, with thinking off, its captions came close to Glimmer's: it read both helicopters' registrations and saw the parachute open, though it wrote fewer labels. With thinking on (Ollama's default) it was slower and less sure of its labels, so fewer passed the cut-off. |

## Running it

Run from the repo folder. One stage at a time:

```
python -m classifier.pipeline list                  # page the library into the store
python -m classifier.pipeline frames                # pick the videos' frames (Docker, no GPU)
python -m classifier.pipeline infer --until 06:30   # ask the model, and stop at next half past six
python -m classifier.pipeline plan                  # plan the writes into plans-<run>.jsonl next to the store
python -m classifier.pipeline apply temp.local/state/plans-<run>.jsonl   # write them, after a backup
python -m classifier.pipeline status                # how far each stage got, and the last runs
```

`apply` writes a photo only while its plan is still the one in the file: a photo someone edited since, or whose
answer or the rules changed, is left alone and counted, so what you read is what gets written. A plan that is
partly stale is still worth applying; `plan` again for the rest. Without a file, `apply` plans and writes the selected
photos in one go (`apply --uid …`).

Or all three stages together, month by month by date taken, newest month first, so a long run writes as it goes:

```
python -m classifier.pipeline roll --write --until 06:30
```

And back:

```
python -m classifier.pipeline undo --run 12           # list what undoing run 12 would revert
python -m classifier.pipeline undo --run 12 --write   # revert it in PhotoPrism
```

Start small: one photo (`--uid`, or `--limit 1`), look at it in PhotoPrism, undo it, then a folder, then a month.

**What each command does, and what it does when run again.** All of them keep their state in the store
(`temp.local/state/pipeline.db`). Only one command runs at a time on a store; `status` can run alongside.

| Command | What it does |
|---|---|
| `list` | Pages the whole library through PhotoPrism's API: every photo and video but archived ones, hidden ones too. Run again, it updates the store. It adds new photos. A photo whose file was replaced loses its answer and frames, so it goes through frames and infer again. Photos no longer listed (deleted or archived) are marked gone, and every stage skips them. It stores nothing unless the whole listing came through, and refuses a listing 10% shorter than the store (say, while PhotoPrism is reindexing). `list --new` pages newest first and stops at the first page it already knows: quick, but it only adds. |
| `frames` | For each video without frames: downloads it, picks 8 frames (16 if it is over 5 minutes) in the container, keeps them under `temp.local/state/frames/` and deletes the download. Run again, it does only the videos still without frames. If the picker fails on a video, infer shows the model the video's still instead; `--retry` tries the picker again. A failed download or Docker error is simply tried again next run. Live photos go as stills and need no frames. |
| `infer` | Asks the model about each photo and video without an answer and stores the answer. First it checks that the server answers a couple of test requests correctly. Run again, it asks only the items still without an answer: an answer is kept until the photo's file changes. A bad answer is asked again a few minutes later, up to three times; after that the item is left alone until `--retry`. A photo PhotoPrism hasn't rendered a thumbnail of yet (still indexing, or stopped before it got there) isn't sent to the model and costs no try: every infer checks it again, and `status` counts those waiting. A raw goes as the JPEG preview its own file carries instead. |
| `plan` | Reads each answered photo as it is now in PhotoPrism and writes the writes it would make to `plans-<run>.jsonl` (with a summary in `-summary.json`) next to the store. It changes nothing in PhotoPrism, and every run makes a new file. It skips photos already applied unless `--reapply`. |
| `apply` | Writes to PhotoPrism: a plans file's photos, each only while its plan is still the same, or without a file the selected photos, planned and written in one go. It logs every write before sending it, so it can be undone. Run again without a file, it does only the photos not yet applied (or failed); `--reapply` takes the applied ones too, after a change to the rules. |
| `roll` | frames, infer and apply month by month by date taken, newest month first, each month a run of its own. Infer of the next month runs while the previous one is written. Run again, it goes on where it stopped, as the stages do. Without `--write` it only plans. |
| `undo` | Reverts the logged writes of a run (`--run`) or a photo (`--uid`), newest first. Values a person changed since are left as they are. Without `--write` it only lists what it would revert. |
| `status` | How far each stage got, how long infer needs for the rest at its recent pace, and the last runs. Reads only. |
| `import FILE.jsonl` | Stores answers made elsewhere (rows with uid, valid, answer, prompt, model, size), as if infer had made them. |

**Stopping and going on.** frames, infer, plan, apply and roll stop cleanly:
- at `--until HH:MM`, the next time the clock shows that time: today, or tomorrow if it has already passed. Started in
  the evening, `infer --until 06:30` runs through the night and stops at half past six, say to free the GPU for the
  day;
- after `--limit N` items;
- when a file named `STOP` appears next to the store (`temp.local/state/STOP`; it is removed once seen);
- on Ctrl-C (a second Ctrl-C aborts at once).

They finish and store the items in flight first. The same command run again goes on where it stopped: a photo with an
answer isn't asked again, and an applied one isn't written again.

**Options.**

| Option | With | What it does |
|---|---|---|
| `plans-<run>.jsonl` | apply | Writes the photos `plan` put in that file, each only while its plan is still the same. Other selection options narrow it further. |
| `--write` | roll, undo | Changes PhotoPrism, through the write client. Without it, roll only plans each month and undo only lists what it would revert. (`apply` always writes, `plan` never.) |
| `--until HH:MM` | frames, infer, plan, apply, roll | Stops at that time, as above. |
| `--infer-until HH:MM` | roll | Stops only infer at that time, to free the GPU; frames and the writes go on until `--until` or the end. |
| `--limit N` | frames, infer, plan, apply | Stops after N items. |
| `--parallel N` | infer, roll | Model requests at a time: the server's slots (`llama-server --parallel N`). Default 1. |
| `--from YYYY-MM` | roll | Starts at this month taken instead of the newest, and goes back from there. |
| `--uid UID` | frames, infer, plan, apply, undo | Only this photo or video, by its PhotoPrism UID: the Info tab of its edit dialog shows it (a click copies it), and the plans files list them. Repeatable. |
| `--folder PATH` | frames, infer, plan, apply | Only this folder of originals and its subfolders, e.g. `2019/summer`. |
| `--type photo\|video` | frames, infer, plan, apply | `photo` is everything but videos; live photos go as stills. |
| `--added DATE` | frames, infer, plan, apply | By date added to PhotoPrism (UTC): `2026-10`, `2026-09..2026-10`, `2026-09..`, `..2025`. |
| `--taken DATE` | frames, infer, plan, apply | By date taken (local time), in the same forms: `2009..2012`. |
| `--retry` | frames, infer | Also items that failed before: a video whose frames failed, or an item with three bad answers. |
| `--reapply` | plan, apply | Also photos already applied: after a change to the rules or the vocabulary, it writes what changed. |
| `--run N` | undo | Every write of that run. The number is in the plans file's name and in `status`. |
| `--new` | list | Only photos added since the last listing: it pages newest first until a whole page is known. |
| `--db FILE` | all | Another store, such as a scratch one to try things on. |

`import FILE.jsonl` stores answers made elsewhere (rows with uid, valid, answer, prompt, model, size).
`python -m classifier.pipeline <command> --help` lists a command's options.

**Speed.** PhotoPrism sets the pace, not the model: after every label change or text save it recounts labels, places and
people over the whole library. On a low-power NAS that makes every write slow: inference may well take only a third of
the time the writes do, and a large library takes days of writes; `roll --write --until …` spreads them over nights.
Writes PhotoPrism refuses while it is busy (an index running, "database is locked") rest and are tried again.

**Afterwards.** PhotoPrism re-checks every photo every three days on its own: its metadata worker redoes each photo's
title, keyword index and quality. With many more labels and longer captions per photo, that routine pass has more to go
through, so expect the server to stay busier than before the run, in blocks of a day or so on a low-power NAS. Nothing
is wrong: it is the same pass, with more to read.

**A shortcut we tried.** With PhotoPrism stopped, the writes can also go straight into a copy of its SQLite database, in
minutes instead of days. But PhotoPrism's `optimize` has to run over them afterwards, and on the NAS that took about as
long as the API writes would have. It did gain some: the machine running the script was free in minutes, and the rest
ran on the server with nothing to watch. It needs PhotoPrism's own code and some care, so it isn't part of this repo for
now.

## What `temp.local/` holds

It is git-ignored and holds personal data:
- `photoprism.env`: the client secrets; `state/token-*.json`: cached access tokens.
- `state/pipeline.db`: the listing, every answer, and **the undo log**. Back it up; never delete it.
- `state/plans-<run>.jsonl` and `-summary.json`: what each plan or apply planned. `state/frames/`: video frames.
- `state/STOP`: create it to stop a running stage.

## Tests

```
python -m unittest
```

They run offline in seconds, against an in-memory PhotoPrism that follows the real server's source and a stand-in
model. No network, GPU or Docker needed.

## Layout

- `classifier/`: the pipeline, the rules, writes and undo, the clients, and the evaluation tools (dry run, gold set).
- `config/`: the label vocabulary (edit it for your library) and the camera junk captions; PhotoPrism's own rules
  land here at setup.
- `tests/`: unit and end-to-end tests.
- `docs/`: the spec and the README's example images.
- `AGENTS.md` files: the code's contracts, for people and coding agents working on it.

## License

MIT, see [`LICENSE`](LICENSE). PhotoPrism's `rules.yml`, which setup fetches, stays under PhotoPrism's AGPL-3.0.
This project isn't affiliated with or endorsed by PhotoPrism; PhotoPrism is a trademark of its owners.
