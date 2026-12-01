# AGENTS.md — tests/

Inherits the root `AGENTS.md`. Read it first.

## Conventions

- `unittest` from the standard library: `python -m unittest` from the repo root, or one module, class or test by name
  (`python -m unittest tests.test_pipeline.UndoTest`). No network, GPU, Docker or `temp.local/`: every test works in a
  temporary folder it removes.
- **Invented data only:** no real UIDs, captions, places, names or paths from the library.
- `fakes.py` holds `FakePhotoPrism`, an in-memory server with the behaviour listed in `classifier/AGENTS.md`, except
  title links and the quality and title PhotoPrism recomputes on save. When the real server turns out to behave
  differently, change the fake first, then the code, so the tests describe the real server. `fail()` raises before or
  after a call takes effect (exact path, or a prefix ending in '/'); `drop()` answers 200 without storing;
  `no_thumbs` holds UIDs whose thumbnails come back as PhotoPrism's placeholder icon.
  `unlink_on_save = True` makes a save drop the links whose word is gone, as a rescan does (the API's save never
  does): only for tests of how undo copes with that.
- Pipeline tests drive the command line (`pipeline.main`) and patch `pipeline.PhotoPrism`, `pipeline.FRAMES_DIR`,
  `writes.time.sleep`, and `pipeline.model.up` / `.ready` / `.ask`. `frames.pick` and `preview.still` are stood in
  for; their containers aren't run (`test_preview` covers the preview's pure parts on invented bytes).
- The tests read `tests/photoprism-rules.yml`, an invented stand-in for PhotoPrism's (`tests/__init__.py` points
  `rules.PP_RULES` at it): none may depend on the real file's content (D38).
