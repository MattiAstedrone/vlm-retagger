# AGENTS.md — classifier/

Inherits the root `AGENTS.md`. Read it first.

## Modules

| Module | Role |
|---|---|
| `pipeline.py` | The command line and the stages: `list`, `frames`, `infer`, `plan`, `apply`, `roll`, `undo`, `import`, `status` |
| `writes.py` | Writes to PhotoPrism, their checks and retries, the undo log (`Log`) and `undo_step` |
| `rules.py` | Every write decision (`plan`, `text_action`) and the vocabulary (`Vocabulary`) |
| `fetch_rules.py` | Fetches PhotoPrism's `rules.yml` into `config/` at setup, pinned by SHA-256 (D38) |
| `store.py` | The SQLite schema, `connect` and the one-process `lock` |
| `prompt.py` | The request text, the JSON schema, `check` for answers, the context line, `PROMPT_VERSION` |
| `model.py` | The model client (OpenAI-compatible `/v1/chat/completions`) |
| `ppapi.py` | The PhotoPrism client: OAuth2 client credentials, token cache, TLS through `truststore`, redaction |
| `frames.py`, `picker/` | Video download and frame picking; `picker/sample_frames.py` runs inside a container |
| `preview.py` | The still for a raw PhotoPrism has no thumbnail of: the file's own embedded JPEG, fitted by ffmpeg in the frames container (D37) |
| `inventory.py` | Paging the library (`listing`, `record`), and a standalone inventory report |
| `dryrun.py`, `gold.py`, `check_api.py` | Evaluation tools: the 50-item dry run, the gold set (M2), the API checks (M1) |

## Contracts

- **`rules.plan` is pure:** the photo as PhotoPrism returns it now plus a checked answer give the actions. No I/O.
- **Stage state lives in `photos`:** inferred = `answer_id` set, applied = `applied_answer = answer_id`. A changed file
  hash clears the answer and frames; `gone` marks items missing from a full listing, 404 or archived.
- **Worker threads never touch the store.** `infer` runs model calls in a pool and stores results on the main thread.
  `apply` and `undo` are single-threaded: one writer, as PhotoPrism's own SQLite needs.
- **Which labels are ours** (`pipeline.owned`): a label is ours while it has the uncertainty our last done write left
  (writes replayed, then undos). One that changed since, or is gone, was handled by a person and stays as they left
  it. Only ours and built-in ones are ever retired; ours go to uncertainty 100, built-in ones are deleted. A
  duplicate (`rules.duplicate_of`) is ours by the slug of the label it duplicates, and merges don't count: the label
  merged into does, and an undone add gives the duplicate back its ownership (D43).
- **Undo restores values, not label sources.** Text fields get their old value and source; added and linked labels
  are removed; other labels get their old uncertainty but stay `manual`; labels the undo itself made vanish come back.
  A value changed since is left alone, and a photo with a write a later run rewrote waits for that run's undo. A
  run's text goes back in one PUT, before its labels: a PUT that still carried our caption or Subject would link the
  labels their words name, and a save never unlinks. For the same reason a failed step leaves the photo's later steps
  to the next undo. Whether the keywords are as the run left them, and the labels shown, are judged at the first
  attempt and kept, so a failed attempt's own changes never count as a person's.
- **Review photos are written like any other** (D28): an edit takes them out of PhotoPrism's review queue.
- **The evaluation tools are a record** of M1 and M2 (read client only, data in `temp.local/m1/`, `dryrun/` and
  `gold/`); `gold review` is still in use.

## PhotoPrism behaviour relied on (builds 261007 and 261029)

Read in PhotoPrism's source at tag `261007-65faaae5d`; `tests/fakes.py` mirrors it. A write test on two photos
(M1) confirmed the write path on the real server. 261029 moved its database layer from GORM 1.9 to 1.31 but kept the
API handlers; on it, two written photos undone and written again came back as they were, and a save still didn't
unlink (2026-12-02).
- Search offsets count file rows, not photos: page until an empty page and join a photo's files by UID. `order=added`
  is newest first.
- `GET /api/v1/photos/{uid}` answers archived photos too (`DeletedAt` set). `/api/v1/photos/view?uid=…` gives the
  thumbnail URLs and `DownloadUrl` with the session's tokens; hidden photos need `hidden=true`. A photo PhotoPrism
  has no thumbnail of (seen on raws it didn't convert) still gets the URLs; they answer 200 with a 24×24 SVG icon
  (checked on the real server, 2026-10-31). The cached sizes (`fit_1280` among them) are served only from the thumbnail
  cache unless thumbnails are uncached, so a photo whose thumbnails aren't rendered yet answers with an icon too.
  261029 answers the icon with 400, 404 or 500 only to a request with `download=` (its Export dialog); a plain
  thumbnail request, as the script makes, still gets 200 (read in 261029's `abortThumb`).
- `POST /photos/{uid}/label` stores a new label as `manual`; an existing one only gets a lower uncertainty (and becomes
  `manual`). It doesn't touch Keywords. It answers 200 even when PhotoPrism logged a failure, so check the answer.
- `DELETE /photos/{uid}/label/{id}`: a manual or batch label below 100 is deleted (a second DELETE answers 404); at 100
  nothing happens; any other source is kept at 100 as `manual`. Then every keyword contained in the label's name goes
  ("Outdoor" also removes "door"), whatever KeywordsSrc says.
- `PUT /photos/{uid}/label/{id}` with `{"Uncertainty": n}` sets it; the source can't be set, except that 0 makes a
  label `manual`. Labels match by exact name, then by slug; a renamed label keeps its old slug.
- `PUT /photos/{uid}` fills its form from the stored photo, so top-level fields not sent stay. Details are applied only
  with `Details.PhotoID`, and then all twelve Details fields are copied, so a field not sent becomes empty. No source
  priority is checked. Keywords become sorted unique words without numbers or single letters. Each PUT sets EditedAt,
  which lifts a photo's quality to 3 (out of review), regenerates an `auto` title, and links words of the title,
  caption, Subject and Keywords to existing labels the photo doesn't have (sources `title` 10, `caption` 15,
  `subject` 20, `keyword` 25, the first one wins). It never unlinks: `UpdateLabels` deletes the links whose word is
  gone, but `Photo.Save` then re-saves the labels the form loaded, and GORM 1.9's `Save` inserts a row its UPDATE no
  longer finds. That save also sets `updated_at` on those labels (not on deleted ones or the new links).
- The links (`UpdateLabels`) use `txt.UniqueKeywords` (no stopwords, no unknown 1-3 letter words) and find a label by
  its name, then its slug or custom slug. Title words link only from a source of priority `name` or higher, caption
  words from `image` up (uncertainty 20 below `meta`), Subject words from `meta` up. Only a form save or indexing
  makes them; only a rescan unlinks.
- Every label call ends in `SaveLabels`: title, keyword index and quality are redone at once, and the photo is saved
  with its files that aren't deleted (their `updated_at`), not with its labels. Checked on one photo against copies of
  `index.db` taken before and after its write.
- `POST …/label` reuses a label by its exact name as PhotoPrism capitalizes it (`Go-kart` is looked up as `Go-Kart`),
  else by a slug whose label has the same name in any case or was renamed. Otherwise it makes a label with slug and
  custom slug from its name, plus a hash suffix if another label has that slug (`go-kart-` and 8 hex digits), and a UID
  `l` + 6 base-36 time digits + 9 random ones. So a name differing from an existing label's only in spaces or hyphens
  makes a second label beside it; `writes` sends the existing spelling (D42), and `plan` merges such duplicates
  (D43). A slug over 71 characters is clipped before the suffix. Same code in 261007 and 261029.
- `GET /api/v1/labels?all=true` lists the labels with a photo count, deleted ones aside: on a photo below uncertainty
  100 that isn't hidden, private or archived (a category counts its labels' photos). `order=slug` keeps pages stable. It needs `labels` in the client's scope: `photos read` alone
  answers 403.
- After every label change or form save PhotoPrism recounts places, people and labels over the whole library
  (`UpdateCountsAsync`): on the NAS's Atom that recount, not the network, makes a write take ~1 s.
- The metadata worker (every wakeup interval, and `photoprism optimize`) recomputes title, keyword index and quality
  for photos whose `checked_at` is empty or 3 days old (`Photo.Optimize`). It doesn't make the links or write YAML.
