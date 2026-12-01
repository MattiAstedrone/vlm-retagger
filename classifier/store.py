"""The run's state: one SQLite file, temp.local/state/pipeline.db.

  photos   one row per library item: the listing record (rec) and each stage's progress. Inferred: answer_id is set.
           Applied: applied_answer = answer_id.
  answers  every model answer, valid or not, with prompt version, model, image size, context and file hash
  writes   the undo log: every write to PhotoPrism with its old and new value, logged before it is sent
  runs     each command with its arguments, start, end and summary

connect() creates missing tables and columns, so SCHEMA may only grow. lock() keeps a second command off the store."""
import contextlib, json, os, re, sqlite3, time
from .ppapi import LOCAL

PATH = os.path.join(LOCAL, "state", "pipeline.db")
BUSY_SECS = 120   # a roll's threads write on their own connections: one slow commit outlasting it stops the roll
SCHEMA = """
CREATE TABLE IF NOT EXISTS photos (
  uid TEXT PRIMARY KEY, type TEXT, path TEXT, name TEXT, added TEXT, hash TEXT, rec TEXT, listed_at TEXT,
  gone INTEGER NOT NULL DEFAULT 0,
  frames_dir TEXT, frames_error TEXT,
  answer_id INTEGER, infer_tries INTEGER NOT NULL DEFAULT 0, infer_error TEXT,
  applied_answer INTEGER, applied_rules TEXT, applied_at TEXT, apply_error TEXT, undone_run INTEGER);
CREATE TABLE IF NOT EXISTS answers (
  id INTEGER PRIMARY KEY, uid TEXT NOT NULL, hash TEXT, prompt TEXT, model TEXT, size INTEGER, frames INTEGER,
  context TEXT, answer TEXT, raw TEXT, secs REAL, valid INTEGER, error TEXT, run INTEGER, at TEXT);
CREATE TABLE IF NOT EXISTS writes (
  id INTEGER PRIMARY KEY, run INTEGER, uid TEXT NOT NULL, op TEXT, field TEXT, label TEXT, label_id INTEGER,
  old TEXT, new TEXT, answer_id INTEGER, rules TEXT, status TEXT, error TEXT, ms INTEGER, at TEXT,
  undone_run INTEGER, undone_at TEXT, undo_note TEXT, reverted INTEGER, undo_shown TEXT, undo_kw_ok INTEGER);
CREATE TABLE IF NOT EXISTS runs (id INTEGER PRIMARY KEY, cmd TEXT, args TEXT, started TEXT, ended TEXT, summary TEXT);
CREATE INDEX IF NOT EXISTS answers_uid ON answers(uid);
CREATE INDEX IF NOT EXISTS writes_uid ON writes(uid);
"""


def now():
    """Local time, no zone: 2026-10-28T14:35:03."""
    return time.strftime("%Y-%m-%dT%H:%M:%S")


def connect(path=PATH):
    """An autocommit connection (each stored answer and logged write is on disk at once), in WAL mode so status can
    read while a stage runs. Adds columns SCHEMA has and the file lacks."""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    db = sqlite3.connect(path, isolation_level=None)
    db.row_factory = sqlite3.Row
    db.execute("PRAGMA journal_mode=WAL")
    db.execute(f"PRAGMA busy_timeout={BUSY_SECS * 1000}")
    db.executescript(SCHEMA)
    for table, body in re.findall(r"CREATE TABLE IF NOT EXISTS (\w+) \((.*?)\);", SCHEMA, re.S):
        have = {r[1] for r in db.execute(f"PRAGMA table_info({table})")}
        for col in (c.strip() for c in body.split(",")):
            if col.split()[0] not in have:
                db.execute(f"ALTER TABLE {table} ADD COLUMN {col}")
    return db


@contextlib.contextmanager
def lock(path=PATH):
    """Holds <path>.lock for the duration; SystemExit if another process holds it. The OS frees it if we crash."""
    f = open(path + ".lock", "a+")
    try:
        try:
            f.seek(0)   # every process must lock the same byte
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            raise SystemExit(f"another pipeline command is using {path}") from None
        yield
    finally:
        f.close()


def start_run(db, cmd, args):
    """Inserts a run; returns its id."""
    return db.execute("INSERT INTO runs(cmd, args, started) VALUES (?, ?, ?)",
                      (cmd, json.dumps(args, ensure_ascii=False, default=str), now())).lastrowid


def end_run(db, run, summary):
    db.execute("UPDATE runs SET ended = ?, summary = ? WHERE id = ?",
               (now(), json.dumps(summary, ensure_ascii=False, default=str), run))
