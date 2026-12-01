# What it does: the spec

What vlm-retagger reads, what it writes, what it leaves alone, and how its runs behave. Each rule carries the
number the code cites it by (D8, D23…). Numbers missing from the sequence belong to rules that were dropped or that
only concern one setup.

## 1. What it covers

- **A script outside PhotoPrism, through its API:** it reads the photos, asks a model on a machine of the owner's,
  and writes the results back. PhotoPrism's own vision job isn't used (D2).
- **Every photo and video PhotoPrism lists, except archived ones,** hidden ones and those in PhotoPrism's review queue
  included (D13). Review photos are written like any other; an edit takes them out of review (D28).
- **A photo is taken as soon as PhotoPrism lists it,** with no waiting time after it is added (D40).
- **A photo whose file is replaced is answered again.** `list` and `apply` both notice the new file and drop the old
  answer. This also covers a file that changes once PhotoPrism's indexing finishes, such as a raw's converted JPEG or
  a video's still (D40).
- **A photo deleted or archived since** is marked gone, and the stages skip it while it stays gone.

## 2. What the model sees

- **One request per photo or video,** with the month and place it was taken. The answer holds labels with
  confidences, a caption, a Subject and Notes, under a JSON schema the server must enforce.
- **The server** is any one with an OpenAI-compatible chat API that takes images and enforces a JSON schema, such as
  llama.cpp's `llama-server` or Ollama (D1).
- **Photos** go as PhotoPrism's 1280 px thumbnail (D27).
- **Videos** go as 8 frames, or 16 for a video over 5 minutes, at 720 px (D27). The frames are picked where the
  picture changes, not at even intervals (D5), in a container without network on the machine that runs the script
  (D21).
- **A raw PhotoPrism has no thumbnail of** goes as the JPEG preview its own file carries, fitted upright to 1280×1024
  (D37). Hidden photos (files PhotoPrism couldn't read) have no thumbnail either; a raw among them is answered the same
  way (D28).
- **A photo PhotoPrism hasn't rendered a thumbnail of yet** isn't sent to the model, and that costs it no try. Every
  infer checks it again, however long PhotoPrism takes (D35, D40).
- **A confidence written as a number in a string** ("0.8") is read as that number. Anything else that isn't a number
  makes the answer invalid (D30).

## 3. Labels

- **One vocabulary.** The model's labels are mapped to the names in `config/vocabulary.txt`: synonyms, plurals and
  leading adjectives fold into one name. Terms it doesn't know go through PhotoPrism's own `rules.yml`, fetched at setup
  (D38). A specific label adds its broad parent (Helicopter → Aircraft) only where the child always implies it.
- **Only confident labels are written:** confidence 0.9 or more, which is PhotoPrism uncertainty 10 or less. Weaker
  ones are dropped (D23).
- **New labels are added** as PhotoPrism stores them through its API, as `manual`. A label the photo already has at a
  higher uncertainty is confirmed at the model's.
- **A label goes in under the spelling PhotoPrism already has for it:** the photo's own label's name, else that of the
  library's label with the same slug (Go Kart for the vocabulary's Go-kart). PhotoPrism finds a posted label by its
  name, so a name that differs from an existing label's only in spaces or hyphens would make a second label beside it.
  `apply` reads the library's labels once, with the read client; if PhotoPrism refuses that list, names go in as the
  vocabulary has them (D42).
- **A duplicate label is merged into the label it duplicates.** Where PhotoPrism made a second label under another
  spelling (Go-Kart beside Go Kart: its slug is the other's plus a hash) and the model names that label, the photo
  gets the original at the lower of the two uncertainties, then the duplicate goes to uncertainty 100, whoever wrote
  it. The duplicate's row and the photo's keywords stay, so undo can put it back. A merge needs the label list, and a
  photo that shows the original or a library label of its spelling; without them the photo isn't written (D43).
- **PhotoPrism's renames count only where they are always true.** Its `rules.yml` was made for an image classifier.
  A word that is a kind of its label keeps its own name and gains the label as a parent: Laptop with Computer, Stone
  Wall with Wall. A label that only often goes with the word (a stove and Cooking, a pot and Plant), or that comes from
  another sense of it (a kite as a bird), is dropped, and the word stands alone. Synonyms still map (D41).
- **Portrait and Landscape are never written,** and the built-in labels by those names are retired (D26).
- **The built-in classifier's labels** (sources `image` and `onnx`) are retired as the new labels are written (D8).
  Turn that classifier off, or an index puts them back.
- **A label this tool wrote stays its own** while it has the uncertainty the tool left. A later answer that no longer
  gives it retires it, at uncertainty 100. A label a person changed or removed since is theirs, and stays as they left
  it.
- **No other label is ever removed,** except a merged duplicate, which lives on as the label it duplicated (D43).

## 4. Text fields

- **Caption, Subject and Notes are written with the source `vision`** (priority 64), so a rescan of the files can't
  overwrite them; a person's edit (`manual`) still wins (D25).
- **A field is written only when** it is empty, holds text from a source ranked below file metadata, or holds this
  tool's own earlier text. Text from the file (`meta`, `xmp`), a person's text, and a field a person emptied are kept.
- **Three file values are treated differently:**
  - camera junk captions (`sdr`, `dig`…, listed in `config/junk-captions.txt`) count as empty and are replaced (D18);
  - a copyright line in the file's Caption, Subject or Notes moves to the Copyright field (D20);
  - a Subject from the file is an event or selection tag: its words move to Keywords (PhotoPrism drops numbers there),
    and the Subject gets the model's phrase (D24).
- **Captions PhotoPrism builds from recognised faces** (source `auto`) are kept (D19).
- **PhotoPrism itself, on every save,** regenerates an automatic title and links words of the caption, Subject and
  Keywords to labels that already exist.

## 5. Planning, writing and undo

- **Planning and writing are two commands.** `plan` writes `plans-<run>.jsonl` and changes nothing in PhotoPrism.
  `apply` with that file writes its photos, each only while a fresh plan of it is the one in the file: a photo someone
  edited since, or whose answer or the rules changed, is left alone and counted; one the file already wrote counts as
  already written, so a stopped batch reruns with the same file. What was read is what gets written.
  `apply` without a file plans and writes in one go, as `roll --write` does each month (D39).
- **Every write is logged before it is sent,** and checked against PhotoPrism's answer. A photo counts as applied only
  when all its writes are.
- **Undo** reverts a run's or a photo's writes, newest first. Text fields get their old value and source back; added
  labels are removed; confirmed and retired ones get their old uncertainty, though they stay `manual` (the API can't
  set a source). A value someone changed since is left alone.
- **One SQLite file** holds the listing, every answer and the undo log (D22).
- **Server-side steps** (backups, settings, upgrades) are the owner's; the script only uses PhotoPrism's API (D14).

## 6. Runs and failures

- **Stopping and going on.** A stage stops cleanly at `--until`, after `--limit`, on a `STOP` file next to the store,
  or on Ctrl-C, after the items in flight. Run again, it goes on where it stopped.
- **The model server is checked first.** Infer starts only once the server answers check requests right, as many at
  once as `--parallel`, two rounds in a row. A server that doesn't is waited for as one that is down (D33).
- **A bad answer** is asked again five minutes later in the same run, or once the run's list is done, up to three
  tries (D34). Five failed items in a row stop a stage; items that had failed before don't count toward that (D30).
- **In a roll, writes PhotoPrism refuses** (five photos in a row) stop only the writes: they rest ten minutes and the
  month is tried again, while frames and infer go on. Once infer is done, three rests in a row end the writes, and
  what is left is written by a later `apply` (D31).
- **In a roll, infer has its own stop** (`--infer-until`, or its failures): the month it was on is written as far as
  it got, and frames and the writes go on without it, so the GPU can be handed back (D32).

## 7. Checking a model

- **The gold set's pass bar:** no mix-ups between aircraft types, and no invented names, dates or places (D12). It was
  set for the library this was built on; `classifier.gold` checks it.

## 8. License

- **The repo is MIT-licensed** and carries none of PhotoPrism's code or data. PhotoPrism's `rules.yml` (AGPL-3.0) is
  fetched at setup from PhotoPrism's GitHub, at the build the vocabulary was tuned for, and checked by SHA-256 (D38).
