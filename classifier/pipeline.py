"""Re-tags a PhotoPrism library in stages over one SQLite store; each stage resumes where the last run stopped.

  list [--new]          page the library (all but archived) into the store; --new: only the newest additions
  frames                videos: download, pick frames in a container, delete the video
  infer [--parallel N]  ask the model about every item without an answer (needs the model server, and its answers
                        to N check pings at once, twice in a row); a bad answer's item is asked again RETRY_AFTER
                        seconds later, or once the list is done, up to MAX_TRIES; a raw PhotoPrism has no
                        thumbnail of is shown as its own embedded JPEG preview, and any other item without one, or a
                        raw without a preview, is skipped without counting a try and checked again by the next infer
  plan                  plan each photo's writes from its answer and its current state into plans-<run>.jsonl next
                        to the store; nothing is written
  apply [PLANS]         write: with a plans file, the photos it names, each only while its plan is still the same;
                        without one, plan and write the selected photos in one go
  roll [--write]        frames, infer and apply month by month (date taken), newest month first; without --write
                        the months are only planned
  undo [--write]        revert logged writes, newest first (--uid or --run)
  import FILE.jsonl     store answers made elsewhere (JSONL rows with uid, valid, answer, prompt, model, size)
  status                how far each stage got

frames, infer, plan and apply select with --uid, --folder, --type photo|video, --added and --taken (2026-10,
2026-09..2026-10, 2026-09.., ..2005; added in UTC, taken in local time), and stop on --limit N, --until HH:MM, a file
named STOP next to the store, or Ctrl-C, after the items in flight. Order: photos before videos, oldest added first.
Only apply, roll --write and undo --write change PhotoPrism, through the write client; everything else reads."""
import argparse, collections, concurrent.futures as cf, contextlib, datetime, glob, http.client, json, os, pathlib, queue, shutil, signal, sys, threading, time
from . import frames, model, preview, rules, store, writes
from .inventory import listing, record
from .ppapi import LOCAL, ApiError, NoThumbnail, PhotoPrism
from .prompt import PROMPT_VERSION, check, context_for, request, tidy
from .writes import Gone, retry

STATE = os.path.join(LOCAL, "state")
FRAMES_DIR = os.path.join(STATE, "frames")
RAW_DIR = os.path.join(STATE, "raw")   # a raw original while its preview is taken out, removed after (D37)
PHOTO_SIZE = 1280         # D27: 720 misses registration-like text
FRAMES_N = 8
LONG_VIDEO, LONG_FRAMES = 300, 16   # seconds, frames: 8 frames can't show what happens in a long video
MAX_TRIES = 3              # bad answers before an item is left alone: more burns GPU time on hopeless items
RETRY_AFTER = 300          # seconds before a bad answer's item is asked again in the same run: sooner meets the same fault
OUTAGE = 3                 # failures in a row, of the model server or of PhotoPrism, that stop infer
FAILS_IN_A_ROW = 5         # failed items in a row that stop a stage: more burns tries and time on a broken setup
MAX_PICK = 1800            # seconds: a longer duration from PhotoPrism would leave a hung picker running for hours
MODEL_WAIT, MODEL_RETRIES = 120, 5   # the model container restarts itself in about 2 min: a roll waits, not stops
FRAMES_AHEAD = 1           # months picked and waiting for infer; 0 means no limit, and frames would run months ahead
REFUSED_WAIT = 600         # seconds a roll's writes rest after PhotoPrism refused a month's: less adds failing saves to its load
REFUSED_TRIES = 3          # rests in a row after infer is done before a roll leaves its writes: more keeps a dead roll open
NO_THUMBNAIL = "images: PhotoPrism has no thumbnail, only its placeholder icon"   # status counts items by this text


class Stop:
    """Decides when a stage stops: --limit, --until, the STOP file (consumed), or Ctrl-C. A second Ctrl-C aborts."""

    def __init__(self, args):
        self.limit, self.why, self.until = args.limit, "", args.until and next_time(args.until)
        self.stop_file = os.path.join(os.path.dirname(os.path.abspath(args.db)), "STOP")
        signal.signal(signal.SIGINT, self._sigint)

    def _sigint(self, *_):
        if self.why == "Ctrl-C":
            raise KeyboardInterrupt
        self.why = "Ctrl-C"
        print("stopping after the items in flight (Ctrl-C again to abort)", flush=True)

    def __call__(self, done=0):
        """True once the stage should stop; done is the number of items finished or in flight."""
        if not self.why:
            if self.limit and done >= self.limit:
                self.why = f"--limit {self.limit}"
            elif self.until and datetime.datetime.now() >= self.until:
                self.why = f"--until {self.until:%H:%M}"
            elif os.path.exists(self.stop_file):
                try:
                    os.remove(self.stop_file)
                except FileNotFoundError:   # another process took it first
                    pass
                self.why = "STOP file"
        return bool(self.why)


def next_time(hhmm):
    """The next time the clock shows HH:MM: today, or tomorrow once it has passed."""
    h, m = map(int, hhmm.split(":"))
    t = datetime.datetime.now().replace(hour=h, minute=m, second=0, microsecond=0)
    return t if t > datetime.datetime.now() else t + datetime.timedelta(days=1)


class StageStop:
    """A roll stage's own Stop: it stops when the roll's does, and at its own HH:MM if given; its own stop (that time,
    its failures in a row, a model server that stays down) leaves the roll and the other stages running."""

    def __init__(self, roll, until=None):
        self.roll, self.why, self.until = roll, "", until and next_time(until)

    def __call__(self, done=0):
        if not self.why:
            if self.roll(done):
                self.why = self.roll.why
            elif self.until and datetime.datetime.now() >= self.until:
                self.why = f"its own stop at {self.until:%H:%M}"
        return bool(self.why)


def select(db, stage, args):
    """The photos a stage still has to do (any stage name selects all live photos), in run order."""
    where, params = ["gone = 0"], []
    if stage == "frames":
        where += ["type = 'video'", "frames_dir IS NULL"] + ([] if args.retry else ["frames_error IS NULL"])
    elif stage == "infer":
        where += ["answer_id IS NULL", "(type != 'video' OR frames_dir IS NOT NULL OR frames_error IS NOT NULL)"]
        if not args.retry:
            where.append(f"infer_tries < {MAX_TRIES}")
    elif stage == "apply":
        where.append("answer_id IS NOT NULL")
        if not args.reapply:
            where.append("applied_answer IS NOT answer_id")
        if not (args.uid or getattr(args, "plans", None)):   # undone on purpose: only naming the photo redoes it
            where.append("undone_run IS NULL")
    if args.uid:
        where.append(f"uid IN ({', '.join('?' * len(args.uid))})")
        params += args.uid
    if args.folder:
        folder = args.folder.rstrip("/")
        escaped = folder.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
        where.append("(path = ? OR path LIKE ? ESCAPE '\\')")
        params += [folder, escaped + "/%"]
    if args.type:
        where.append("type = 'video'" if args.type == "video" else "type != 'video'")
    for col, value in (("added", args.added), ("json_extract(rec, '$.taken')", args.taken)):
        if value:   # prefixes of ISO dates: '2026-10' covers the month whatever the time
            lo, dots, hi = value.partition("..")
            hi = hi if dots else lo
            if lo:
                where.append(f"substr({col}, 1, {len(lo)}) >= ?")
                params.append(lo)
            if hi:
                where.append(f"substr({col}, 1, {len(hi)}) <= ?")
                params.append(hi)
    return db.execute(f"SELECT * FROM photos WHERE {' AND '.join(where)} ORDER BY type = 'video', added, uid",
                      params).fetchall()


# ---- list ---------------------------------------------------------------------------------------------------------

def cmd_list(db, args, run):
    """Stores nothing unless the whole listing succeeded; refuses a full listing 10% shorter than the store."""
    pp = PhotoPrism("read")
    known = {r["uid"]: r["hash"] for r in db.execute("SELECT uid, hash FROM photos")}
    new = {"known": known, "order": "added"} if args.new else {}   # --new: newest first, until a page is all known
    default, hidden = listing(pp, **new), listing(pp, hidden="true", **new)
    found = {u: (p, True) for u, p in hidden.items()} | {u: (p, False) for u, p in default.items()}
    live = db.execute("SELECT COUNT(*) FROM photos WHERE gone = 0").fetchone()[0]
    if not args.new and live and len(found) < 0.9 * live:
        raise SystemExit(f"the listing returned {len(found)} items but the store has {live}; nothing changed")
    n, stale = collections.Counter(), []
    db.execute("BEGIN")
    with db:   # commits, or rolls back on any exception (Ctrl-C too)
        upsert(db, found, known, n, stale, full=not args.new)
    for uid in stale:
        forget_frames(uid)
    print("listed:", dict(n))
    return dict(n)


def forget_frames(uid):
    """Deletes an item's frames and any leftover download: download_video would reuse a download of a replaced file."""
    shutil.rmtree(os.path.join(FRAMES_DIR, f"{uid}-frames"), ignore_errors=True)
    for f in glob.glob(os.path.join(FRAMES_DIR, glob.escape(uid) + ".*")):
        os.remove(f)


def upsert(db, found, known, n, stale, full):
    for uid, (p, is_hidden) in found.items():
        rec = record(p, is_hidden)
        try:   # UIDs and hashes become file names in FRAMES_DIR
            frames.check(uid, rec["hash"] or "x")
        except ValueError:
            n["unsafe name, skipped"] += 1
            continue
        cols = (rec["type"], rec["path"], rec["name"], rec["added"], rec["hash"], json.dumps(rec, ensure_ascii=False),
                store.now())
        if uid not in known:
            db.execute("INSERT INTO photos(type, path, name, added, hash, rec, listed_at, uid) VALUES (?,?,?,?,?,?,?,?)",
                       cols + (uid,))
            n["new"] += 1
            continue
        if known[uid] != rec["hash"]:   # the file was replaced: its answer and frames describe the old one
            db.execute("UPDATE photos SET answer_id = NULL, infer_tries = 0, infer_error = NULL, frames_dir = NULL, "
                       "frames_error = NULL WHERE uid = ?", (uid,))
            stale.append(uid)
            n["file changed"] += 1
        db.execute("UPDATE photos SET type=?, path=?, name=?, added=?, hash=?, rec=?, listed_at=?, gone=0 WHERE uid=?",
                   cols + (uid,))
        n["known"] += 1
    if full:
        for uid in set(known) - set(found):
            n["gone"] += db.execute("UPDATE photos SET gone = 1 WHERE uid = ? AND gone = 0", (uid,)).rowcount


# ---- frames -------------------------------------------------------------------------------------------------------

def download_video(pp, row):
    """The longest video file of the item into FRAMES_DIR: (file name, seconds). A download a stopped run left is reused."""
    rec = json.loads(row["rec"])
    vf = max((f for f in rec["files"] if f["media"] == "video"), key=lambda f: f["duration"] or 0, default=None)
    if not vf:
        raise ValueError("no video file in the listing")
    frames.check(row["uid"], vf["hash"], vf["type"] or "mp4")
    name = f"{row['uid']}.{vf['type'] or 'mp4'}"
    if not os.path.exists(os.path.join(FRAMES_DIR, name)):
        if not retry(lambda: frames.download(pp, row["uid"], vf["hash"], os.path.join(FRAMES_DIR, name),
                                             rec.get("hidden")), "download"):
            raise Gone(row["uid"])
    return name, (vf["duration"] or 0) / 1e9


def cmd_frames(db, args, run):
    """Downloads the next video while the current one's frames are picked. A picker failure marks the video (infer
    then uses its still); a Docker or download failure doesn't, so the next run tries again."""
    todo = select(db, "frames", args)
    print(f"frames: {len(todo)} videos to do", flush=True)
    os.makedirs(FRAMES_DIR, exist_ok=True)
    pp, stop, n, fails, out = PhotoPrism("read"), args.stop, 0, 0, collections.Counter()
    with cf.ThreadPoolExecutor(1) as dl:
        nxt = dl.submit(download_video, pp, todo[0]) if todo and not stop() else None
        for i, row in enumerate(todo):
            if stop(n):   # sticky: a download not started because of it means no next item
                break
            more = i + 1 < len(todo) and not stop(n + 1)
            fut, nxt = nxt, dl.submit(download_video, pp, todo[i + 1]) if more else None
            t, uid, err, kind = time.time(), row["uid"], "", "done"
            try:
                name, secs = fut.result()
                err = frames.pick(FRAMES_DIR, name, uid, LONG_FRAMES if secs > LONG_VIDEO else FRAMES_N,
                                  timeout=min(300 + int(secs), MAX_PICK))
                if err:
                    kind = "failed"
                    if os.path.exists(os.path.join(FRAMES_DIR, name)):
                        os.remove(os.path.join(FRAMES_DIR, name))
            except Gone:
                db.execute("UPDATE photos SET gone = 1 WHERE uid = ?", (uid,))
                out["gone"] += 1
                continue
            except frames.DockerError as e:
                err, kind = f"docker: {e}", "docker unavailable"
            except ValueError as e:
                err, kind = str(e), "failed"
            except (ApiError, OSError, http.client.HTTPException) as e:
                err, kind = f"download: {type(e).__name__}: {e}", "download failed"
            if kind == "failed":
                db.execute("UPDATE photos SET frames_error = ? WHERE uid = ?", (err, uid))
            elif kind == "done":
                db.execute("UPDATE photos SET frames_dir = ?, frames_error = NULL WHERE uid = ?", (f"{uid}-frames", uid))
            out[kind] += 1
            fails = 0 if kind == "done" else fails + 1
            n += 1
            print(f"{n:5}/{len(todo)} {uid} {time.time() - t:6.1f}s {(kind + ': ' + err[-120:]) if err else 'ok'}",
                  flush=True)
            if fails >= FAILS_IN_A_ROW and not stop.why:
                stop.why = f"{fails} videos failed in a row (last: {kind})"
        if nxt is not None:
            nxt.cancel()
    print(f"frames: {dict(out)}" + (f"; stopped: {stop.why}" if stop.why else ""))
    return dict(out, stopped=stop.why)


# ---- infer --------------------------------------------------------------------------------------------------------

def ask_one(pp, row):
    """In a worker thread: fetch the images and ask the model; never touches the store. The result's 'outage' names a
    server that is down (its failure isn't the item's fault and doesn't count as a try); 'no_thumbnail' an item
    PhotoPrism has only its placeholder icon for and that isn't a raw with a JPEG preview of its own (D37), which the
    model isn't asked about."""
    rec = json.loads(row["rec"])
    ctx = context_for(rec)
    out = {"uid": row["uid"], "hash": row["hash"], "context": ctx.strip()}
    imgs, times = [], None
    if row["type"] == "video" and row["frames_dir"]:
        try:
            paths, times = frames.read(os.path.join(FRAMES_DIR, row["frames_dir"]))
            imgs, out["size"] = [pathlib.Path(p).read_bytes() for p in paths], 720
        except (OSError, ValueError, KeyError) as e:   # deleted or broken here, not in PhotoPrism: pick them again
            return dict(out, error=f"frames: {type(e).__name__}: {e}", frames_missing=True)
    try:
        if not imgs:   # photos, and videos whose frames failed: the still
            try:
                imgs = [retry(lambda: pp.thumb(row["uid"], f"fit_{PHOTO_SIZE}", rec.get("hidden")), "thumbnail")]
            except NoThumbnail:
                if row["type"] != "raw" or not (raw := preview.raw_file(rec)):
                    raise
                imgs = [preview.still(pp, row["uid"], raw, RAW_DIR, rec.get("hidden"))]   # D37
            times, out["size"] = None, PHOTO_SIZE
        text, b64 = request(imgs, ctx, times)
    except LookupError:
        return dict(out, gone=True)
    except NoThumbnail:
        return dict(out, error=NO_THUMBNAIL, no_thumbnail=True)
    except frames.DockerError as e:   # Docker itself, not the photo: no try counts
        return dict(out, error=f"images: {e}", outage="Docker")
    except ApiError as e:
        return dict(out, error=f"images: {e}", **({"outage": "PhotoPrism"} if e.status >= 500 or e.status == 429 else {}))
    except (OSError, http.client.HTTPException) as e:
        return dict(out, error=f"images: {type(e).__name__}: {e}", outage="PhotoPrism")
    except Exception as e:
        return dict(out, error=f"images: {type(e).__name__}: {e}")
    out["frames"] = len(imgs)
    try:
        answer, raw, secs = model.ask(text, b64)
    except Exception as e:
        return dict(out, error=f"model: {type(e).__name__}: {e}", **({} if model.up() else {"outage": "the model server"}))
    out.update(answer=tidy(answer), secs=secs)
    if answer is None:
        out.update(raw=raw[:1000], error="no valid JSON in the answer")
    elif problem := check(answer):
        out.update(answer=None, raw=raw[:1000], error=f"answer: {problem}")
    return out


def store_answer(db, run, r):
    """Stores every answer; attaches a valid one only if the photo's file is still the one it was made for."""
    if r.get("gone"):
        db.execute("UPDATE photos SET gone = 1 WHERE uid = ?", (r["uid"],))
        return
    if r.get("frames_missing"):
        db.execute("UPDATE photos SET frames_dir = NULL, infer_error = ? WHERE uid = ?", (r["error"], r["uid"]))
        return
    if r.get("no_thumbnail"):   # no try: PhotoPrism may still render it, and the next infer checks again (D40)
        db.execute("UPDATE photos SET infer_error = ? WHERE uid = ?", (r["error"], r["uid"]))
        return
    valid = r.get("answer") is not None
    aid = db.execute("INSERT INTO answers(uid, hash, prompt, model, size, frames, context, answer, raw, secs, valid, "
                     "error, run, at) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                     (r["uid"], r["hash"], PROMPT_VERSION, model.NAME, r.get("size"), r.get("frames"), r["context"],
                      json.dumps(r["answer"], ensure_ascii=False) if valid else None, r.get("raw"), r.get("secs"),
                      int(valid), r.get("error"), run, store.now())).lastrowid
    if valid:
        db.execute("UPDATE photos SET answer_id = ?, infer_tries = 0, infer_error = NULL WHERE uid = ? AND hash IS ?",
                   (aid, r["uid"], r["hash"]))
    else:
        db.execute("UPDATE photos SET infer_error = ?, infer_tries = infer_tries + ? WHERE uid = ?",
                   (r["error"], 0 if r.get("outage") else 1, r["uid"]))


def cmd_infer(db, args, run):
    todo = select(db, "infer", args)
    print(f"infer: {len(todo)} items to do, {args.parallel} at a time", flush=True)
    if not todo:
        return {}
    if not model.up():
        raise SystemExit(f"the model server at {model.URL} isn't answering; nothing changed")
    if not model.ready(args.parallel):   # "answering" makes a roll wait for the server as for one that is down
        raise SystemExit(f"the model server at {model.URL} isn't answering its pings right; nothing changed")
    pp, stop, it = PhotoPrism("read"), args.stop, iter(todo)
    pp.token()   # once, before the worker threads share the client
    n, outage, fails, out, running, later = 0, (None, 0), 0, collections.Counter(), {}, collections.deque()
    tries = {row["uid"]: row["infer_tries"] for row in todo}
    tried = {uid for uid, t in tries.items() if t}   # not counted in fails: hard leftovers would stop a roll

    def next_row():   # a bad answer's item once it is due, else the next item, else (the list done) one not yet due
        if later and later[0][0] <= time.time():
            return later.popleft()[1]
        row = next(it, None)
        return later.popleft()[1] if row is None and later else row

    with cf.ThreadPoolExecutor(args.parallel) as pool:
        def fill():   # up to --parallel calls in flight; --limit counts them
            while len(running) < args.parallel and not stop(n + len(running)) and (row := next_row()) is not None:
                running[pool.submit(ask_one, pp, row)] = row
        fill()
        while running:
            finished, _ = cf.wait(running, timeout=1, return_when=cf.FIRST_COMPLETED)
            for f in finished:
                row, r = running.pop(f), f.result()
                store_answer(db, run, r)
                n += 1
                down = r.get("outage")
                outage = (down, outage[1] + 1 if down and down == outage[0] else int(bool(down)))
                kind = ("gone" if r.get("gone") else "no thumbnail" if r.get("no_thumbnail") else
                        "ok" if r.get("answer") else "error")
                out[kind] += 1
                if r["uid"] not in tried and kind != "no thumbnail":   # an unconverted shoot would stop a roll
                    fails = 0 if kind in ("ok", "gone") else fails + 1
                if kind == "error" and not (down or r.get("frames_missing")):   # a try, as stored
                    tries[r["uid"]] += 1
                    tried.add(r["uid"])
                    if tries[r["uid"]] < MAX_TRIES:
                        later.append((time.time() + RETRY_AFTER, row))
                        out["asked again"] += 1
                text = str((r.get("answer") or {}).get("subject") or r.get("error") or "")
                print(f"{n:5}/{len(todo)} {r['uid']} {r.get('frames', 0):2} img {r.get('secs') or 0:5.1f}s {text[:80]}",
                      flush=True)
                if outage[1] >= OUTAGE and not stop.why:
                    stop.why = f"{outage[0]} stopped answering"
                elif fails >= FAILS_IN_A_ROW and not stop.why:
                    stop.why = f"{fails} items failed in a row (last: {r.get('error')})"
            fill()
    print(f"infer: {dict(out)}" + (f"; stopped: {stop.why}" if stop.why else ""))
    return dict(out, stopped=stop.why)


# ---- apply --------------------------------------------------------------------------------------------------------

def owned(db, uid):
    """{label slug: uncertainty} of the labels this tool owns on a photo: its done label writes and the undos that
    reverted them, replayed in the order they ran (run ids count apply and undo runs alike). An undone confirm or retire
    leaves the label ours if it was ours or built-in before (undo can't give back the source, and D8 must still retire
    it); an undone add leaves what was ours before it (a duplicate's, D43), else nothing; a removed linked label stays
    ours at 100, so a later answer can bring it back. Merges don't count: the label they merge into does."""
    events, ours, before = [], {}, {}
    for r in db.execute("SELECT * FROM writes WHERE uid = ? AND op IN ('add_label', 'confirm_label', 'retire_label', "
                        "'linked_label')", (uid,)):
        if r["status"] == "done" and r["op"] != "linked_label":
            events.append(((r["run"], r["id"]), False, r))
        if r["reverted"]:
            events.append(((r["undone_run"], -r["id"]), True, r))
    for _, undo, r in sorted(events, key=lambda e: e[0]):
        key, old = rules.slug(r["label"]), json.loads(r["old"] or "null")
        if not undo:
            before[r["id"]] = ours.get(key)
            ours[key] = json.loads(r["new"])["Uncertainty"]
        elif r["op"] == "linked_label" and old is None:
            ours[key] = 100
        elif old and r["op"] != "linked_label" and (before.get(r["id"]) is not None
                                                    or old.get("LabelSrc") in rules.RETIRE):
            ours[key] = old["Uncertainty"]
        elif r["op"] == "add_label" and before.get(r["id"]) is not None:
            ours[key] = before[r["id"]]
        else:
            ours.pop(key, None)
    return ours


def primary_hash(photo):
    return next((f.get("Hash") for f in photo.get("Files") or [] if f.get("Primary")), None)


def summarise(plans):
    ops, labels, new, retired, kept, merged = (collections.Counter() for _ in range(6))
    for acts in plans:
        for a in acts:
            if a["op"] in ("set", "keep") and not a["field"].startswith("label "):
                ops[f"{a['op']} {a['field']}"] += 1
                if a["op"] == "keep":
                    kept[f"{a['field']}: {a['why']}"] += 1
            elif a["op"] not in ("map_label", "drop_label", "note", "keep"):
                ops[a["op"]] += 1
            if a["op"] in ("add_label", "confirm_label"):
                labels[a["name"]] += 1
            if a["op"] == "map_label" and a["why"].startswith("new label"):
                new[a["to"]] += 1
            if a["op"] == "retire_label":
                retired[a["name"]] += 1
            if a["op"] == "merge_label":
                merged[f"{a['name']} > {a['into']}"] += 1
    return {"photos": len(plans), "ops": dict(ops.most_common()), "labels_distinct": len(labels),
            "labels_top": dict(labels.most_common(40)), "new_labels_distinct": len(new),
            "new_labels_top": dict(new.most_common(40)), "retired_top": dict(retired.most_common(20)),
            "merged_top": dict(merged.most_common(20)), "kept": dict(kept.most_common())}


def read_plans(path):
    """{uid: {answer_id, rules, acts}} of a plans file that plan or apply wrote (rules None in a file without them);
    SystemExit if a line isn't a plan."""
    plans = {}
    with open(path, encoding="utf-8") as f:
        for n, line in enumerate(f, 1):
            try:
                p = json.loads(line)
                plans[p["uid"]] = {"answer_id": p["answer_id"], "rules": p.get("rules"), "acts": p["acts"]}
            except (ValueError, TypeError, KeyError):
                raise SystemExit(f"{path}:{n} is not a plan: give a plans-<run>.jsonl that plan wrote") from None
    return plans


def cmd_apply(db, args, run):
    """plan, or with args.write apply: plans every selected photo into plans-<run>.jsonl, and apply also executes the
    plans. With args.plans (a plans file) only the photos it names, undone ones too, and each is written only while its
    plan now is the one in the file: a photo changed since (in PhotoPrism, its answer or the rules) is left alone and
    counted, as "already written" if its answer was applied under the file's rules and not undone since. A photo
    counts as applied only when all its writes succeeded. An answer made for an older file is dropped,
    and the photo goes back to frames and infer."""
    name = "apply" if args.write else "plan"
    reviewed = read_plans(args.plans) if getattr(args, "plans", None) else None
    if reviewed is not None:
        args.reapply = True   # a photo applied since its plan is replanned, differs, and is counted below
    # filtered here, not by --uid in SQL: a whole library's plans file would pass SQLite's limit on parameters
    todo = [r for r in select(db, "apply", args) if reviewed is None or r["uid"] in reviewed]
    version, junk, vocab = rules.version(), rules.load_junk(), rules.Vocabulary()
    path = os.path.join(os.path.dirname(os.path.abspath(args.db)), f"plans-{run}.jsonl")
    print(f"{name}: {len(todo)} photos" + (f" of the {len(reviewed)} in {args.plans}" if reviewed is not None else "")
          + f", rules {version}, " + ("WRITING to PhotoPrism" if args.write else f"plans to {path}"), flush=True)
    stop, fails, plans, out = args.stop, 0, [], collections.Counter()
    spell = writes.Spellings(PhotoPrism("read").labels if args.write else None)   # the write client can't list labels
    with open(path, "w", encoding="utf-8") as f, client(args) as pp:
        for n, row in enumerate(todo):
            if stop(n):
                break
            uid, t = row["uid"], time.time()
            ans = db.execute("SELECT answer, hash FROM answers WHERE id = ?", (row["answer_id"],)).fetchone()
            try:
                detail = writes.get_photo(pp, uid)
                if ans["hash"] and primary_hash(detail) and ans["hash"] != primary_hash(detail):
                    rec = json.loads(row["rec"])
                    rec.update(hash=primary_hash(detail), files=record(detail, rec.get("hidden"))["files"])
                    db.execute("UPDATE photos SET answer_id = NULL, hash = ?, rec = ?, frames_dir = NULL, "
                               "frames_error = NULL, apply_error = ? WHERE uid = ?",
                               (rec["hash"], json.dumps(rec, ensure_ascii=False), "the file changed: infer again", uid))
                    forget_frames(uid)
                    out["file changed"] += 1
                    continue
                answer = json.loads(ans["answer"])
                if problem := check(answer):
                    raise ValueError(f"stored answer: {problem}")
                acts = rules.plan(detail, answer, junk, vocab, ours=owned(db, uid))
                if reviewed is not None and (reviewed[uid]["answer_id"] != row["answer_id"]
                                             or reviewed[uid]["acts"] != json.loads(json.dumps(acts))):
                    p = reviewed[uid]
                    # without this a rerun of the same file reports every photo it already wrote as changed
                    done = (row["answer_id"] == row["applied_answer"] == p["answer_id"] and not row["undone_run"]
                            and row["applied_rules"] == p["rules"])
                    what = "already written" if done else "changed since the plan"
                    out[what] += 1
                    print(f"{n + 1:5}/{len(todo)} {uid} {what}" + ("" if done else ": left alone"), flush=True)
                    continue
                f.write(json.dumps({"uid": uid, "type": row["type"], "path": row["path"], "name": row["name"],
                                    "answer_id": row["answer_id"], "rules": version, "write": args.write,
                                    "acts": acts}, ensure_ascii=False) + "\n")
                plans.append(acts)
                planned = [a for a in acts if a["op"] in writes.LABEL_OPS + ("set",)]
                if args.write:
                    if planned:
                        writes.write_photo(pp, writes.Log(db, run, uid, row["answer_id"], version), uid, detail, acts,
                                           spell)
                    db.execute("UPDATE photos SET applied_answer = ?, applied_rules = ?, applied_at = ?, "
                               "apply_error = NULL, undone_run = NULL WHERE uid = ?",
                               (row["answer_id"], version, store.now(), uid))
                out["applied" if args.write else "planned"] += 1
                fails = 0
                print(f"{n + 1:5}/{len(todo)} {uid} {len(planned):2} writes {time.time() - t:5.1f}s", flush=True)
            except Gone:
                db.execute("UPDATE photos SET gone = 1 WHERE uid = ?", (uid,))
                out["gone"] += 1
            except Exception as e:   # the next apply redoes the photo; its writes are idempotent
                db.execute("UPDATE photos SET apply_error = ? WHERE uid = ?", (f"{type(e).__name__}: {e}", uid))
                out["failed"] += 1
                fails += 1
                print(f"{n + 1:5}/{len(todo)} {uid} FAILED {type(e).__name__}: {str(e)[:150]}", flush=True)
                if fails >= FAILS_IN_A_ROW and not stop.why:
                    stop.why = f"{fails} photos failed in a row"
    s = summarise(plans)
    with open(path.replace(".jsonl", "-summary.json"), "w", encoding="utf-8") as f:
        json.dump(s, f, ensure_ascii=False, indent=1)
    print(f"{name}: {dict(out)}" + (f"; stopped: {stop.why}" if stop.why else ""))
    print("  writes:", ", ".join(f"{k} {v}" for k, v in s["ops"].items()))
    print(f"  labels: {s['labels_distinct']} distinct; new to both vocabularies: {s['new_labels_distinct']}")
    print("  retired:", ", ".join(f"{k} {v}" for k, v in s["retired_top"].items()))
    if s["merged_top"]:
        print("  merged:", ", ".join(f"{k} {v}" for k, v in s["merged_top"].items()))
    return dict(out, stopped=stop.why, plans=path)


# ---- roll ---------------------------------------------------------------------------------------------------------

def cmd_roll(db, args, run):
    """Month by month by date taken, newest first (or from --from back). One thread picks frames up to FRAMES_AHEAD
    months ahead of infer, another infers month after month without waiting for the writes, so the GPU idles neither on
    video downloads nor on PhotoPrism; apply takes each month when its infer is done, and what isn't written by the end
    is written by the next roll. Each stage of each month is its own run, so `undo --run` takes one month's writes
    back. --until, STOP, Ctrl-C and failed frames stop the roll, each thread after its current stage. A model server
    that is down gets MODEL_RETRIES waits of MODEL_WAIT seconds before the month's infer is tried again. Infer's own
    stop (--infer-until, or the failures infer stops on) ends only infer: the month it was on is written as far as it
    got, and frames go on through every month. Writes
    PhotoPrism refuses (FAILS_IN_A_ROW photos in a row) stop only the writes: they rest REFUSED_WAIT seconds and the
    month is tried again. Once infer is done, REFUSED_TRIES such rests in a row end the writes, and the months left are
    written by a later apply (D31)."""
    months = [m for (m,) in db.execute("SELECT DISTINCT substr(json_extract(rec, '$.taken'), 1, 7) AS m FROM photos "
                                       "WHERE gone = 0 ORDER BY m DESC") if m and (not args.start or m <= args.start)]
    print(f"roll: {len(months)} months, {months[0] if months else '-'} back to {months[-1] if months else '-'}", flush=True)
    picked, ready, inferred = queue.Queue(FRAMES_AHEAD), queue.Queue(), threading.Event()

    def pick():   # each thread its own store connection: a connection can't cross threads
        try:
            with contextlib.closing(store.connect(args.db)) as pdb:
                for month in months:
                    run_stage(pdb, "frames", cmd_frames, month_args(args, month), run)
                    if args.stop():
                        break
                    picked.put(month)
        except BaseException as e:
            args.stop.why = args.stop.why or f"frames failed: {type(e).__name__}: {e}"
        finally:
            picked.put(None)

    def infer():
        month, own = "", StageStop(args.stop, args.infer_until)
        try:
            with contextlib.closing(store.connect(args.db)) as pdb:
                while (month := picked.get()) is not None:
                    sub = month_args(args, month)
                    sub.stop = own   # the shared Stop would end frames and apply with infer
                    infer_waiting(pdb, sub, run)
                    if args.stop():
                        break
                    ready.put(month)   # after infer's own stop too: what it answered of the month gets written
                    if own():
                        break
        except BaseException as e:
            args.stop.why = args.stop.why or f"infer failed: {type(e).__name__}: {e}"
        finally:
            inferred.set()
            while month is not None:   # frames go on through every month; the roll can't exit mid-download
                month = picked.get()
            ready.put(None)

    threading.Thread(target=pick, daemon=True).start()
    threading.Thread(target=infer, daemon=True).start()
    done, left, refusals = [], [], 0
    while (month := ready.get()) is not None:
        while refusals <= REFUSED_TRIES and not args.stop():
            sub = month_args(args, month)
            sub.stop = StageStop(args.stop)   # the shared Stop would end frames and infer with the writes
            run_stage(db, "apply" if args.write else "plan", cmd_apply, sub, run)
            if not sub.stop.why:
                refusals = 0
                break
            refusals += inferred.is_set()   # while infer runs, resting costs the roll nothing
            for _ in range(REFUSED_WAIT // 5 if refusals <= REFUSED_TRIES else 0):   # STOP, --until, Ctrl-C still count
                if args.stop():
                    break
                time.sleep(5)
        if args.stop():
            while ready.get() is not None:   # let the other thread finish its stage
                pass
            break
        (left if refusals > REFUSED_TRIES else done).append(month)
    print(f"roll: months written: {', '.join(done) or 'none'}"
          + (f"; refused by PhotoPrism, left to a later apply: {', '.join(left)}" if left else "")
          + (f"; stopped ({args.stop.why})" if args.stop.why else ""))
    return {"months done": done, "left": left, "stopped": args.stop.why}


def month_args(args, month):
    return argparse.Namespace(**vars(args) | dict(taken=month, uid=None, folder=None, type=None, added=None, limit=None,
                                                  retry=False, reapply=False, plans=None))


def run_stage(db, stage, fn, sub, roll):
    """fn as its own run, recorded in runs with the month and the roll's run id; returns its summary."""
    print(f"== {sub.taken} {stage}", flush=True)
    r, summary = store.start_run(db, stage, {k: v for k, v in vars(sub).items() if k != "stop"} | {"roll": roll}), {}
    try:
        summary = fn(db, sub, r)
    finally:
        store.end_run(db, r, summary)
    return summary


def infer_waiting(db, sub, roll):
    """Infer for one month; while the model server is down or answers its pings wrong, waits MODEL_WAIT seconds up to
    MODEL_RETRIES times."""
    for attempt in range(MODEL_RETRIES + 1):
        try:
            summary = run_stage(db, "infer", cmd_infer, sub, roll)
        except SystemExit as e:   # "the model server isn't answering"
            summary = {"stopped": str(e)}
        if "answering" not in str(summary.get("stopped") or "") or attempt == MODEL_RETRIES:
            return
        if sub.stop.why == summary.get("stopped"):
            sub.stop.why = ""
        for _ in range(MODEL_WAIT // 5):   # a STOP, --until or Ctrl-C during the wait still counts
            if sub.stop():
                return
            time.sleep(5)


# ---- undo ---------------------------------------------------------------------------------------------------------

def write_key(w):
    """What a logged write changed: rows with the same key overwrite each other."""
    if w["op"] == "keywords":
        return ("keywords",)
    if w["op"] == "set":
        return ("field", w["field"])
    return ("label", rules.slug(w["label"]))


def keywords_unchanged(photo, w):
    """True if the photo's Keywords are as the run left them; False when that is unknown (the run was killed)."""
    new = json.loads(w["new"] or "null")
    return new is not None and writes.field_value(photo, "Keywords") == (new["Keywords"], new["KeywordsSrc"])


def cmd_undo(db, args, run):
    """Reverts the selected writes, newest first, run by run, each checked against PhotoPrism's answer; a run's text
    fields go back together in one PUT. A photo with a write a later run rewrote waits whole until that run is undone;
    a value changed since is left alone and marked undone with the reason; after a failed step the photo's later steps
    wait for the next undo. Keywords a label removal strips are put back when the run's own keywords can't be."""
    if not (args.uid or args.run):
        raise SystemExit("undo needs --uid or --run")
    where, params = ["undone_at IS NULL"], []
    if args.uid:
        where.append(f"uid IN ({', '.join('?' * len(args.uid))})")
        params += args.uid
    if args.run:
        where.append("run = ?")
        params.append(args.run)
    rows = db.execute(f"SELECT * FROM writes WHERE {' AND '.join(where)} ORDER BY id DESC", params).fetchall()
    chosen = {w["id"] for w in rows}
    by_uid = {}
    for w in rows:
        by_uid.setdefault(w["uid"], []).append(w)
    print(f"undo: {len(rows)} writes on {len(by_uid)} photos" + ("" if args.write else
          " (dry run, add --write; later steps are checked against the photo as it is now)"))
    out = collections.Counter()
    with client(args) as pp:
        for uid, ws in by_uid.items():
            try:
                photo = writes.get_photo(pp, uid)
            except Gone:
                print(f"  {uid}: gone")
                continue
            later = {}
            for r in db.execute("SELECT * FROM writes WHERE uid = ? AND undone_at IS NULL", (uid,)):
                if r["id"] not in chosen:
                    later[write_key(r)] = max(later.get(write_key(r), (0, 0)), (r["id"], r["run"]))
            waits = [later[write_key(w)][1] for w in ws if later.get(write_key(w), (0, 0))[0] > w["id"]]
            if waits:
                print(f"  {uid}: rewritten by run {max(waits)}; undo that run first")
                out["waiting for a later run"] += len(ws)
                continue
            kw_ok, group, shown, handled = True, None, {}, set()
            for w in ws:
                if w["id"] in handled:
                    continue
                if w["run"] != group:   # checked before any of that run's steps change the photo
                    group = w["run"]
                    kws = [k for k in ws if k["run"] == group and k["op"] == "keywords"]
                    kw_ok = bool(kws) and all(keywords_unchanged(photo, k) for k in kws)
                    shown = writes.labels_shown(photo)
                    for k in kws:   # as before the first attempt: a failed one may have stripped keywords and labels
                        if k["undo_kw_ok"] is not None:
                            kw_ok = bool(k["undo_kw_ok"])
                        if k["undo_shown"]:
                            shown = json.loads(k["undo_shown"])
                    if args.write:
                        for k in kws:
                            db.execute("UPDATE writes SET undo_shown = COALESCE(undo_shown, ?), undo_kw_ok = "
                                       "COALESCE(undo_kw_ok, ?) WHERE id = ?", (json.dumps(shown), int(kw_ok), k["id"]))
                if w["op"] == "set":   # the run's text in one PUT (writes.undo_text says why)
                    sets = [k for k in ws if k["run"] == group and k["op"] == "set"]
                    handled.update(k["id"] for k in sets)
                    calls, notes, check = writes.undo_text(photo, sets)
                    step = [(k, *notes[k["id"]]) for k in sets]
                else:
                    calls, note, check = writes.undo_step(photo, w, kw_ok)
                    step = [(w, note, bool(calls))]
                for k, note, _ in step:
                    print(f"  {uid} #{k['id']} {k['op']}: {note}")
                if not args.write:
                    continue
                note = "; ".join(n for _, n, _ in step)
                try:
                    if calls:
                        keep_kw = None if kw_ok else writes.field_value(photo, "Keywords")
                        photo = retry(lambda: undo_calls(pp, uid, calls, check, note), "undo")
                        if keep_kw and writes.field_value(photo, "Keywords") != keep_kw:   # a DELETE stripped them
                            photo = retry(lambda: undo_calls(pp, uid, [("PUT", f"/api/v1/photos/{uid}", writes.text_body(
                                photo, {"Keywords": keep_kw}))], lambda p: writes.stored(p, "Keywords", *keep_kw),
                                "keywords kept"), "undo")
                    if w["op"] == "keywords":   # the run's last row: labels its undo made vanish come back as they were
                        for name, unc in json.loads(w["old"]).get("Labels", {}).items():
                            if name in shown and name not in writes.labels_shown(photo):
                                body = {"Name": name, "Uncertainty": unc, "Priority": 0}
                                photo = retry(lambda: undo_calls(pp, uid, [("POST", f"/api/v1/photos/{uid}/label", body)],
                                                                 None, f"label {name}"), "undo")
                                print(f"  {uid}: label {name} back at uncertainty {unc}")
                except Exception as e:   # the rows stay to do, and so do the photo's later ones: a later PUT would
                    print(f"    FAILED {type(e).__name__}: {e}; the rest of {uid} waits for the next undo")
                    out["failed"] += len(step)   # carry our text and link labels its words name again
                    break
                for k, note, reverted in step:
                    db.execute("UPDATE writes SET undone_run = ?, undone_at = ?, undo_note = ?, reverted = ? "
                               "WHERE id = ?", (run, store.now(), note, int(reverted), k["id"]))
                    out["undone" if reverted else "left alone"] += 1
            if args.write:   # stays applied, and a library-wide apply leaves it alone; apply --reapply --uid redoes it
                db.execute("UPDATE photos SET apply_error = ?, undone_run = ? WHERE uid = ?",
                           (f"undone in run {run}", run, uid))
    print("undo:", dict(out) if args.write else "nothing written")
    return dict(out)


def client(args):
    """The PhotoPrism plan, apply and undo work on, as a context: the write client for apply and undo --write (where
    args.write), else the read client."""
    return contextlib.nullcontext(PhotoPrism("write" if args.write else "read"))


def undo_calls(pp, uid, calls, check, note):
    """Sends one undo step's calls and returns the photo after; a label already gone counts as done, and NotStored
    (retried) if check() says the photo didn't take it."""
    for method, path, body in calls:
        try:
            pp.call(method, path, body=body)
        except ApiError as e:
            if not (e.status == 404 and "/label/" in path):
                raise
    photo = writes.get_photo(pp, uid)
    if check and not check(photo):
        raise writes.NotStored(note)
    return photo


# ---- import, status -----------------------------------------------------------------------------------------------

def cmd_import(db, args, run):
    """Stores answers from a JSONL file (rows with uid, valid, answer, prompt, model, size, frames, context, secs) for
    listed photos without an answer. Answers that fail check() are skipped."""
    out = collections.Counter()
    with open(args.file, encoding="utf-8") as f:
        rows = [json.loads(l) for l in f if l.strip()]
    for r in rows:
        p = db.execute("SELECT * FROM photos WHERE uid = ?", (r.get("uid"),)).fetchone()
        if not r.get("valid") or check(r.get("answer")):
            out["no valid answer"] += 1
        elif p is None:
            out["not listed"] += 1
        elif p["answer_id"]:
            out["already answered"] += 1
        else:
            aid = db.execute("INSERT INTO answers(uid, hash, prompt, model, size, frames, context, answer, secs, valid, "
                             "run, at) VALUES (?,?,?,?,?,?,?,?,?,1,?,?)",
                             (r["uid"], p["hash"], r.get("prompt"), r.get("model"), r.get("size") or 720,
                              r.get("frames"), r.get("context"), json.dumps(r["answer"], ensure_ascii=False),
                              r.get("secs"), run, store.now())).lastrowid
            db.execute("UPDATE photos SET answer_id = ?, infer_tries = 0, infer_error = NULL WHERE uid = ?",
                       (aid, r["uid"]))
            out["imported"] += 1
    print("import:", dict(out))
    return dict(out)


def cmd_status(db, args):
    q = lambda sql, *p: db.execute(sql, p).fetchone()[0]
    live = "gone = 0"
    print(f"store: {args.db}")
    types = db.execute(f"SELECT type, COUNT(*) FROM photos WHERE {live} GROUP BY type ORDER BY 2 DESC").fetchall()
    print(f"listed: {q(f'SELECT COUNT(*) FROM photos WHERE {live}')} ({', '.join(f'{t} {c}' for t, c in types)}); "
          f"gone since: {q('SELECT COUNT(*) FROM photos WHERE gone = 1')}")
    v = f"{live} AND type = 'video'"
    print(f"frames: {q(f'SELECT COUNT(*) FROM photos WHERE {v} AND frames_dir IS NOT NULL')} done, "
          f"{q(f'SELECT COUNT(*) FROM photos WHERE {v} AND frames_error IS NOT NULL AND frames_dir IS NULL')} failed, "
          f"{q(f'SELECT COUNT(*) FROM photos WHERE {v} AND frames_dir IS NULL AND frames_error IS NULL')} to do")
    waiting = f"{live} AND answer_id IS NULL AND infer_tries < {MAX_TRIES}"
    todo = q(f"SELECT COUNT(*) FROM photos WHERE {waiting} AND infer_error IS NOT ?", NO_THUMBNAIL)
    print(f"infer: {q(f'SELECT COUNT(*) FROM photos WHERE {live} AND answer_id IS NOT NULL')} answered, "
          f"{q(f'SELECT COUNT(*) FROM photos WHERE {live} AND answer_id IS NULL AND infer_tries >= {MAX_TRIES}')} "
          f"failed {MAX_TRIES} times, {q(f'SELECT COUNT(*) FROM photos WHERE {waiting} AND infer_error = ?', NO_THUMBNAIL)}"
          f" waiting for a thumbnail in PhotoPrism, {todo} to do")
    # time between answers within a run, not the model's secs: parallel calls overlap, and gaps between runs aren't infer
    span, gaps = db.execute(
        "SELECT SUM(span), SUM(n - 1) FROM (SELECT (julianday(MAX(at)) - julianday(MIN(at))) * 86400 AS span, "
        "COUNT(*) AS n FROM (SELECT run, at FROM answers WHERE run IN (SELECT id FROM runs WHERE cmd = 'infer') "
        "ORDER BY id DESC LIMIT 500) GROUP BY run)").fetchone()
    if gaps and span:
        speed = span / gaps
        print(f"  {speed:.2f} s per item lately: {todo * speed / 3600:.1f} h for the rest at that pace")
    applied = f"{live} AND applied_answer = answer_id"
    print(f"apply: {q(f'SELECT COUNT(*) FROM photos WHERE {applied}')} applied "
          f"({q(f'SELECT COUNT(*) FROM photos WHERE {applied} AND applied_rules != ?', rules.version())} under older "
          f"rules), {q(f'SELECT COUNT(*) FROM photos WHERE {live} AND answer_id IS NOT NULL AND applied_answer IS NOT answer_id')}"
          f" to do ({q(f'SELECT COUNT(*) FROM photos WHERE {live} AND apply_error IS NOT NULL AND applied_answer IS NOT answer_id')}"
          f" failed), {q(f'SELECT COUNT(*) FROM photos WHERE {live} AND undone_run IS NOT NULL')} undone")
    w = db.execute("SELECT status, undone_at IS NOT NULL, COUNT(*) FROM writes WHERE op != 'keywords' GROUP BY 1, 2").fetchall()
    print("writes:", ", ".join(f"{s}{' undone' if u else ''} {c}" for s, u, c in w) or "none")
    for r in db.execute("SELECT * FROM runs ORDER BY id DESC LIMIT 5").fetchall()[::-1]:
        print(f"  run {r['id']} {r['cmd']:6} {r['started']} -> {r['ended'] or 'running or aborted'} {r['summary'] or ''}"[:200])


def main():
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--db", default=store.PATH, help="the store (default temp.local/state/pipeline.db); a scratch "
                                                         "file for experiments")
    sel = argparse.ArgumentParser(add_help=False)
    # PhotoPrism shows a UID in capitals but stores it lower-case: as typed from the screen it would select nothing
    sel.add_argument("--uid", action="append", type=str.lower, help="only this item (repeatable)")
    sel.add_argument("--folder", help="only this folder and its subfolders, e.g. 2019/summer")
    sel.add_argument("--type", choices=("photo", "video"), help="photo: everything but videos (live photos go as stills)")
    sel.add_argument("--added", metavar="DATE[..DATE]", help="by date added (UTC): 2026-10, 2026-09..2026-10, 2026-09..")
    sel.add_argument("--taken", metavar="DATE[..DATE]", help="by date taken (local time), same forms: 2005, ..2009-06")
    sel.add_argument("--limit", type=int, help="stop after N items")
    sel.add_argument("--until", metavar="HH:MM", help="stop at this time (tomorrow if it has passed today)")
    ap = argparse.ArgumentParser(prog="python -m classifier.pipeline", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True, metavar="command")
    sub.add_parser("list", parents=[common], help="page the library into the store").add_argument(
        "--new", action="store_true", help="only the newest additions, until a page is all known")
    p = sub.add_parser("frames", parents=[common, sel], help="pick video frames (Docker, no GPU)")
    p.add_argument("--retry", action="store_true", help="also videos whose frames failed")
    p = sub.add_parser("infer", parents=[common, sel], help="ask the model (needs the model server)")
    p.add_argument("--parallel", type=int, default=1, help="model calls at a time (the server's slots)")
    p.add_argument("--retry", action="store_true", help=f"also items that failed {MAX_TRIES} times")
    p = sub.add_parser("plan", parents=[common, sel], help="plan the writes into plans-<run>.jsonl; nothing is written")
    p.add_argument("--reapply", action="store_true",
                   help="also photos already applied (after a rules change); undone ones only with --uid")
    p.set_defaults(write=False, plans=None)
    p = sub.add_parser("apply", parents=[common, sel], help="write to PhotoPrism (write client): a plans file, or the "
                                                             "selected photos planned and written in one go")
    p.add_argument("plans", nargs="?", metavar="PLANS",
                   help="a plans-<run>.jsonl from plan: write its photos, each only while its plan is still the same")
    p.add_argument("--reapply", action="store_true",
                   help="also photos already applied (after a rules change); undone ones only with --uid")
    p.set_defaults(write=True)
    p = sub.add_parser("undo", parents=[common], help="revert logged writes; --write executes")
    p.add_argument("--uid", action="append", type=str.lower, help="this item's writes (repeatable)")   # as above
    p.add_argument("--run", type=int, help="every write of this apply run")
    p.add_argument("--write", action="store_true", help="revert in PhotoPrism; default: list what would be reverted")
    p = sub.add_parser("import", parents=[common], help="store answers from a JSONL file")
    p.add_argument("file", help="JSONL rows with uid, valid, answer, prompt, model, size")
    p = sub.add_parser("roll", parents=[common], help="frames, infer and apply month by month, newest first")
    p.add_argument("--from", dest="start", metavar="YYYY-MM", help="start at this month taken (default: the newest)")
    p.add_argument("--write", action="store_true", help="write each month to PhotoPrism; default: plans only")
    p.add_argument("--parallel", type=int, default=1, help="model calls at a time (the server's slots)")
    p.add_argument("--until", metavar="HH:MM", help="stop at this time (tomorrow if it has passed today)")
    p.add_argument("--infer-until", metavar="HH:MM", help="stop infer at this time; frames and apply go on")
    p.set_defaults(limit=None)
    sub.add_parser("status", parents=[common], help="how far each stage got")
    args = ap.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")
    if args.cmd == "status":   # no lock: status reads while a stage runs
        with contextlib.closing(store.connect(args.db)) as db:
            return cmd_status(db, args)
    cmd = {"list": cmd_list, "frames": cmd_frames, "infer": cmd_infer, "plan": cmd_apply, "apply": cmd_apply,
           "undo": cmd_undo, "import": cmd_import, "roll": cmd_roll}[args.cmd]
    if args.cmd in ("frames", "infer", "plan", "apply", "roll"):
        args.stop = Stop(args)
    os.makedirs(os.path.dirname(os.path.abspath(args.db)), exist_ok=True)
    with store.lock(args.db), contextlib.closing(store.connect(args.db)) as db:
        run, summary = store.start_run(db, args.cmd, {k: v for k, v in vars(args).items() if k != "stop"}), {"aborted": True}
        try:
            summary = cmd(db, args, run)
        finally:
            store.end_run(db, run, summary)


if __name__ == "__main__":
    main()
