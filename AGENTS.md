# AGENTS.md — vlm-retagger

Re-tags a PhotoPrism library with a local vision-language model. A script on the owner's GPU machine reads photos
through PhotoPrism's REST API, asks the model for labels, a caption, a Subject and Notes, and writes them back under
guards that never overwrite file metadata or a person's edits. Every write is logged and can be undone.

These rules apply to every agent (Claude Code, Codex, OpenCode, pi) and to people working on the code. `classifier/`,
`config/` and `tests/` each have an `AGENTS.md` with their own contracts (Claude Code loads them through `CLAUDE.md`);
read the one for the folder you touch. Rules cited as D-numbers: `docs/spec.md`. "The owner" is whoever runs
the script on their library.

## 0. Never

- **Never write to PhotoPrism unless the owner asked for that batch.** Only `pipeline apply`,
  `pipeline roll --write` and `pipeline undo --write` change the library (through the write client), and only after a
  backup of PhotoPrism's storage (a ZFS snapshot or the like) that the owner has taken. A `roll --write` the owner
  started covers the months it rolls through.
- **Never print, log, paste or commit a secret.** `temp.local/photoprism.env` holds the OAuth client IDs and secrets;
  tokens are cached in `temp.local/state/`. The owner creates clients and tokens; you give them the commands.
- **Never put library content in git** (photos, frames, captions, places, people's or folder names, UIDs): it stays in
  `temp.local/`. Tests and docs use invented data. The one exception is the examples the owner chose for
  `docs/examples/` and the README: no people, no place names, images re-encoded without metadata.
- **Never start or stop the model server or other GPU work** unless the owner asked: the GPU may be shared.
- **Never run PhotoPrism server or NAS commands, or change firewall and network settings:** write the commands for the
  owner (D14).
- **Never delete or recreate `temp.local/state/pipeline.db`.** It is the run's state and the only undo log. Never
  delete anything permanently: move it, or give the owner the command.

## 1. How it works

```
list  ──▶  frames (videos)  ──▶  infer (GPU)  ──▶  plan  ──▶  apply  ──▶  undo [--write]
```

- `classifier/pipeline.py` runs each stage over the store. `frames`, `infer`, `plan` and `apply` resume where the last
  run stopped and stop cleanly on `--until`, `--limit`, a `STOP` file next to the store, or Ctrl-C.
- `classifier/rules.py` decides every write (`rules.plan`). The 50-item dry run, the gold set, `plan` and `apply` all call
  it, so what `plan` shows is what `apply` does, and `apply` with a plans file writes a photo only while its plan is
  still the one in the file. `classifier/writes.py` executes the writes and the undo.
- **The store is live data.** `list`, `frames`, `infer`, `import` and even `plan` change it; `frames`
  downloads videos (hundreds of GB for a whole library) and `infer` needs the GPU. Against the real store run them
  only as asked and narrowed (`--uid`, `--limit`, `--added`). To experiment, use a scratch store under `temp.local/`
  (it holds personal data): `--db temp.local/scratch/s.db`, filled with `pipeline list --db …`, or a copy of
  `pipeline.db` taken while no stage runs.

## 2. Quickref

Run from the repo root. Commands you give the owner must work in their shell (on Windows, cmd or PowerShell).

```
python -m pip install --require-hashes -r requirements.txt
python -m classifier.fetch_rules                             # PhotoPrism's rules.yml into config/ (D38)
python -m unittest                                            # all tests, offline, seconds
python -m unittest tests.test_rules.PlanTest                  # one class (or one test: ...PlanTest.test_name)
python -m classifier.pipeline status
python -m classifier.pipeline list [--new]
python -m classifier.pipeline frames --added 2026-10
python -m classifier.pipeline infer --added 2026-10 [--parallel N] [--until 06:30]
python -m classifier.pipeline plan --added 2026-10                     # plans only, plans-<run>.jsonl
python -m classifier.pipeline apply temp.local/state/plans-<run>.jsonl   # writes those plans: see section 0
python -m classifier.pipeline apply --uid <uid>                        # plans and writes in one go: see section 0
python -m classifier.pipeline roll --write [--from 2026-09] [--until 06:30] [--infer-until 09:20]   # newest first
python -m classifier.pipeline undo --uid <uid> [--write]
```

`temp.local/photoprism.env` holds `PHOTOPRISM_URL` and `PHOTOPRISM_READ_CLIENT_ID` / `_SECRET` (`WRITE_…` for writes).
Environment variables (not that file): `MODEL_URL` (default `http://127.0.0.1:8095`), `MODEL_NAME` (`glimmer`),
`MODEL_KWARGS` (JSON, default `{"reasoning_strength": "low"}`), `MODEL_EXTRA` (more top-level request fields as JSON,
e.g. `{"reasoning_effort": "none"}` for Ollama), `FRAMES_IMAGE` (default `vlm-retagger-frames`, built from
`classifier/picker/Dockerfile`).

## 3. Contracts

- **Comments say what breaks** if the line or block below changes, in about one sentence. **Docstrings of exports**
  (modules, public functions, classes, constants) state the contract: what goes in, what comes out, what it changes or
  raises. No history or reasoning in code: that goes in the docs, and code may cite a D-number.
- **Rules change in one place:** `rules.py` or `config/`, with a test in `tests/test_rules.py` and, for a decision, a
  rule in `docs/spec.md` with the next free D-number. Any such change changes `rules.version()`. `plan --reapply` then replans the applied
  photos into `plans-<run>.jsonl`; `apply` with that file (only when the owner asks) rewrites them. Undone photos are
  left alone unless they're named with `--uid`.
- **Log before you write.** Every apply write goes through `writes.Log` before it is sent; undo steps are recorded on
  the row they revert. Both are checked against PhotoPrism's answer and retried only if repeating them ends in the same
  state. A photo is applied only when all its writes are.
- **The store only grows:** new columns go into `store.SCHEMA` (`connect` adds them to an existing file); never drop or
  rename one.
- **Bump `PROMPT_VERSION`** (`classifier/prompt.py`) with any change to the prompt or its schema.
- **TLS goes through `truststore`:** never disable verification or use Python's own certificate store.
- **Dependencies:** the standard library plus `truststore` (pinned by hash). Ask the owner before adding any.

## 4. Verification

- `python -m unittest` covers the pipeline modules against an in-memory PhotoPrism (`tests/fakes.py`, which follows
  PhotoPrism 261007's source) and a stand-in model, and the evaluation tools' helpers. Not `check_api.py` or the picker
  script. It needs no network, GPU or Docker.
- Not covered: the real PhotoPrism (`python -m classifier.check_api` checks the read side), the real model, and the
  frame picker in its container (try one video: `pipeline frames --uid <uid> --db <scratch store>`).
- Before saying a stage works on real data, ask the owner, run it narrowed (`--uid`, `--limit 3`; infer only while the
  GPU is free for it; never `apply` unasked) and read `status`.

## 5. Docs

- `README.md`: setup and use. `docs/spec.md`: what it does and guarantees, by topic, each rule with its D-number.
- `classifier/AGENTS.md`: modules, the store, the PhotoPrism behaviour relied on. `config/AGENTS.md`: the vocabulary
  and junk lists. `tests/AGENTS.md`: test conventions.
