"""Gold set (M2): a sample through the model at 720 and 1280 px, reviewed by the owner, scored for precision and
recall.

  python -m classifier.gold pick          choose the sample: every Aircraft and Hummingbird item, then a spread by label,
                                          year and folder, live photos and a few other videos
  python -m classifier.gold prepare       fetch the 720 and 1280 px thumbnails, pick the video frames
  python -m classifier.gold run 720|1280  ask the model (needs the model server); resumable. Videos run at 720 only (their frames are
                                          720 px)
  python -m classifier.gold review        the review page on http://127.0.0.1:8766; every change is saved to review.jsonl
  python -m classifier.gold score         precision, recall and the D12 pass bar, as score.html

The labels judged are the ones apply would write: the model's labels after the vocabulary mapping, plus their parents
(classifier/rules.py), next to the photo's current labels. The reviewer marks each one right, wrong or vague (true but useless),
adds missing ones, and checks the caption, Subject and Notes of both sizes. Read client only. Everything stays in
temp.local/gold/ (personal data, never in git)."""
import collections, datetime, html, http.server, json, os, random, statistics, sys
from . import dryrun, frames, model, rules
from .inventory import listing, load as inventory
from .ppapi import LOCAL, PhotoPrism
from .prompt import PROMPT_VERSION, context_for, request

OUT = os.path.join(LOCAL, "gold")
MEDIA = os.path.join(OUT, "media")
REVIEW = os.path.join(OUT, "review.jsonl")
SIZES = (720, 1280)
PORT = 8766
STRATA = [("portrait", 8), ("people", 4), ("landscape", 4), ("animal", 4), ("building", 4), ("food", 4), ("vehicle", 4),
          ("water", 3), ("plant", 3), ("dining", 3), ("dog", 3)]
YEARS = [(1990, 2009), (2010, 2015), (2016, 2019), (2020, 2023), (2024, 2099)]
# D12: a wrong label among these is a mix-up ("no helicopter / fighter jet / airliner mix-ups").
AIRCRAFT_TYPES = {"helicopter", "fighter jet", "airliner", "airplane", "drone", "glider", "seaplane", "model aircraft",
                  "hot air balloon", "paraglider", "rocket"}


def load_jsonl(path):
    if not os.path.exists(path):
        return []
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def last_by_uid(path):
    return {r["uid"]: r for r in load_jsonl(path)}


def load_sample():
    with open(os.path.join(OUT, "sample.json"), encoding="utf-8") as f:
        return json.load(f)


def results_path(size):
    return os.path.join(OUT, f"results-{PROMPT_VERSION}-{size}.jsonl")


def thumb_path(uid, size):
    return os.path.join(MEDIA, f"{uid}-{size}.jpg")


def video_ok(r):
    """True if the item has a video file of at most 300 s and 600 MB."""
    v = [f for f in r["files"] if f.get("media") == "video"]
    return bool(v) and max((f.get("duration") or 0) for f in v) <= 300e9 and max((f.get("size") or 0) for f in v) <= 600e6


def pick(seed=28):
    rnd, pp, recs = random.Random(seed), PhotoPrism("read"), inventory()
    by_uid = {r["uid"]: r for r in recs}
    dry = os.path.join(dryrun.OUT, "sample.json")
    seen = set()
    if os.path.exists(dry):
        with open(dry, encoding="utf-8") as f:
            seen = {s["uid"] for s in json.load(f)}   # the prompt was tuned on these, so the spread avoids them
    chosen = collections.OrderedDict()
    top = lambda r: (r["path"] or "").split("/")[0]
    usable = lambda r: r["type"] != "video" or video_ok(r)

    def take(uids, k, why, fresh=True):
        pool = [u for u in uids if u in by_uid and u not in chosen and usable(by_uid[u]) and not (fresh and u in seen)]
        for u in rnd.sample(pool, k) if len(pool) > k else pool:
            chosen[u] = why

    labelled = lambda q: sorted(listing(pp, q=f"label:{q}"))
    take(labelled("aircraft"), 10 ** 6, "Aircraft label", fresh=False)
    take(labelled("hummingbird"), 10 ** 6, "Hummingbird label", fresh=False)
    for q, k in STRATA:
        take([u for u in labelled(q) if u in by_uid and by_uid[u]["type"] in ("image", "raw", "live")], k,
             f"{q.title()} label")
    for lo, hi in YEARS:
        pool = [r for r in recs if r["type"] in ("image", "raw") and (r["taken"] or "")[:4].isdigit()
                and lo <= int(r["taken"][:4]) <= hi]
        rnd.shuffle(pool)
        per, n = collections.Counter(), 0
        for r in pool:
            if n == 5:
                break
            if r["uid"] in chosen or r["uid"] in seen or per[top(r)] >= 2:
                continue
            chosen[r["uid"]], per[top(r)], n = f"taken {lo}-{min(hi, 2026)}", per[top(r)] + 1, n + 1
    take([r["uid"] for r in recs if r["type"] == "live"], 3, "live photo")
    take([r["uid"] for r in recs if r["type"] == "video"], 4, "video")
    sample = [{"uid": u, "why": w, "type": by_uid[u]["type"], "path": by_uid[u]["path"], "name": by_uid[u]["name"]}
              for u, w in chosen.items()]
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, "sample.json"), "w", encoding="utf-8") as f:
        json.dump(sample, f, ensure_ascii=False, indent=1)
    print(f"sample: {len(sample)} items, {dict(collections.Counter(s['type'] for s in sample))}")
    print(" ", dict(collections.Counter(s["why"] for s in sample)))


def prepare():
    os.makedirs(MEDIA, exist_ok=True)
    pp, sample = PhotoPrism("read"), load_sample()
    for i, s in enumerate(sample, 1):
        for size in SIZES:
            frames.check(s["uid"])
            p = thumb_path(s["uid"], size)
            if not os.path.exists(p):
                with open(p, "wb") as f:
                    f.write(pp.thumb(s["uid"], f"fit_{size}"))
        if s["type"] == "video":
            paths, _ = dryrun.frames_for(pp, s["uid"], pp.photo(s["uid"]), MEDIA)
            print(f"{i:3}/{len(sample)} video {s['uid']}: {len(paths)} frames", flush=True)
    print("prepared:", MEDIA)


def model_labels(acts, answer, vocab):
    """The labels apply would write, each marked as named by the model or added as a parent."""
    own = set()
    for l in answer.get("labels") or []:
        name, _ = vocab.normalize(l.get("name"))
        if name:
            own.add(name.lower())
    names = [a["name"] for a in acts if a["op"] in ("add_label", "confirm_label")]
    names += [a["field"][6:] for a in acts if a["op"] == "keep" and a["field"].startswith("label ")]
    return [{"name": n, "own": n.lower() in own} for n in names]


def run(size="720"):
    size = int(size)
    if not model.up():
        raise SystemExit(f"the model server at {model.URL} isn't answering")
    pp, junk, vocab = PhotoPrism("read"), rules.load_junk(), rules.Vocabulary()
    by_uid = {r["uid"]: r for r in inventory()}
    sample, path = load_sample(), results_path(size)
    done = {u for u, r in last_by_uid(path).items() if r.get("valid")}
    todo = [s for s in sample if s["uid"] not in done and (s["type"] != "video" or size == 720)]
    with open(path, "a", encoding="utf-8") as out:
        for i, s in enumerate(todo, 1):
            detail = pp.photo(s["uid"])
            jpegs, times = [thumb_path(s["uid"], size)], None
            if s["type"] == "video":
                paths, times = dryrun.frames_for(pp, s["uid"], detail, MEDIA)
                jpegs = paths or jpegs
            ctx = context_for(by_uid.get(s["uid"], {}))
            imgs = []
            for p in jpegs:
                with open(p, "rb") as f:
                    imgs.append(f.read())
            text, b64 = request(imgs, ctx, times)
            row = {**s, "size": size, "context": ctx.strip(), "frames": len(imgs), "prompt": PROMPT_VERSION,
                   "model": model.NAME}
            try:
                answer, raw, secs = model.ask(text, b64)
                row.update(secs=secs, answer=answer, valid=answer is not None)
                if answer is None:
                    row["raw"] = raw[:1000]
                else:
                    row["labels"] = model_labels(rules.plan(detail, answer, junk, vocab), answer, vocab)
            except Exception as e:   # recorded in its row: one bad item mustn't end a run
                row.update(valid=False, error=f"{type(e).__name__}: {e}")
            row["current"] = [[(l.get("Label") or {}).get("Name"), l.get("LabelSrc") or "auto", l.get("Uncertainty")]
                              for l in detail.get("Labels") or [] if (l.get("Uncertainty") or 0) < 100]
            out.write(json.dumps(row, ensure_ascii=False) + "\n")
            out.flush()
            subj = (row.get("answer") or {}).get("subject") or row.get("error", "")
            print(f"{i:3}/{len(todo)} {s['type']:6} {row.get('secs', 0):6.1f}s {subj[:70]}", flush=True)


# ---- review ------------------------------------------------------------------------------------------------------

def review_items():
    """Everything the review page shows, per sample item."""
    res = {size: last_by_uid(results_path(size)) for size in SIZES}
    saved = last_by_uid(REVIEW)
    items = []
    for s in load_sample():
        rows = {size: res[size].get(s["uid"]) for size in SIZES}
        first = rows[720] or rows[1280] or {}
        chips = collections.OrderedDict()

        def add(name, tag):
            chips.setdefault(name.lower(), {"key": name.lower(), "name": name, "tags": []})["tags"].append(tag)
        for size in SIZES:
            for l in (rows[size] or {}).get("labels") or []:
                add(l["name"], str(size) if l["own"] else f"{size} parent")
        for name, src, unc in first.get("current") or []:
            if name:
                add(name, f"now {src}")
        texts = {str(size): {k: ((rows[size] or {}).get("answer") or {}).get(k, "") for k in ("caption", "subject", "notes")}
                 for size in SIZES if (rows[size] or {}).get("answer")}
        fdir = os.path.join(MEDIA, f"{s['uid']}-frames")
        frames = sorted(n for n in os.listdir(fdir) if n.endswith(".jpg")) if os.path.isdir(fdir) else []
        items.append({"uid": s["uid"], "type": s["type"], "why": s["why"], "file": f"{s['path']}/{s['name']}",
                      "context": dryrun.short_context(first.get("context")), "chips": list(chips.values()),
                      "texts": texts, "frames": [f"media/{s['uid']}-frames/{n}" for n in frames],
                      "errors": {str(z): (rows[z] or {}).get("error") for z in SIZES if rows[z] and not rows[z].get("valid")},
                      "saved": {k: v for k, v in saved.get(s["uid"], {}).items() if k not in ("uid", "time")}})
    return items


PAGE = """<!doctype html><html lang=en><head><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1">
<meta http-equiv=Content-Security-Policy content="default-src 'none'; img-src 'self'; style-src 'unsafe-inline'; script-src 'unsafe-inline'; connect-src 'self'">
<title>Gold set review</title><style>
:root{--bg:#fafaf8;--fg:#1c1c1a;--dim:#6b6b66;--card:#fff;--line:#e4e2dc;--ok:#1f7a3f;--bad:#b3261e;--vague:#8a6d00;--accent:#1a5fb4}
@media (prefers-color-scheme:dark){:root{--bg:#161615;--fg:#ecebe6;--dim:#9b9a94;--card:#1f1f1d;--line:#33322f;--ok:#6fd08c;--bad:#ff8a80;--vague:#e0c060;--accent:#8ab4ff}}
body{background:var(--bg);color:var(--fg);font:15px/1.45 system-ui,sans-serif;margin:0 auto;max-width:1200px;padding:0 16px 40vh}
#top{position:sticky;top:0;background:var(--bg);border-bottom:1px solid var(--line);padding:10px 0;z-index:1;display:flex;gap:16px;flex-wrap:wrap;align-items:center}
#top b{font-size:17px} .dim{color:var(--dim);font-size:13px}
section{display:flex;gap:16px;background:var(--card);border:1px solid var(--line);border-left:4px solid var(--accent);border-radius:8px;padding:12px;margin:12px 0}
section.done{border-left-color:var(--ok)} body.hide section.done{display:none}
.imgs{flex:0 0 340px;display:flex;flex-wrap:wrap;gap:4px;align-content:flex-start} .imgs img{max-width:100%;border-radius:4px;cursor:zoom-in}
.imgs.frames img{max-width:calc(50% - 2px);cursor:default}
.body{flex:1;min-width:0} h2{font-size:15px;margin:0;overflow-wrap:anywhere}
.chips{display:flex;flex-wrap:wrap;gap:6px;margin:8px 0}
.chip{border:1px solid var(--line);border-radius:14px;padding:3px 10px;cursor:pointer;user-select:none;background:var(--bg);color:var(--fg);font:inherit}
.chip small{color:var(--dim);margin-left:6px;font-size:11px}
.chip.wrong{border-color:var(--bad);color:var(--bad);text-decoration:line-through}
.chip.vague{border-color:var(--vague);color:var(--vague);font-style:italic}
.texts{display:grid;grid-template-columns:repeat(auto-fit,minmax(260px,1fr));gap:10px;margin:8px 0}
.texts>div{border:1px solid var(--line);border-radius:6px;padding:8px}
.t{display:flex;gap:8px;align-items:flex-start;margin:4px 0} .t span{flex:1;overflow-wrap:anywhere}
.v{border:1px solid var(--line);border-radius:4px;background:var(--bg);color:var(--ok);cursor:pointer;min-width:30px;font:inherit}
.v.wrong{color:var(--bad);border-color:var(--bad)}
input[type=text]{width:100%;box-sizing:border-box;padding:6px;border:1px solid var(--line);border-radius:4px;background:var(--bg);color:var(--fg);font:inherit;margin:3px 0}
button.done{background:var(--accent);color:var(--bg);border:0;border-radius:6px;padding:8px 16px;font:inherit;cursor:pointer;margin-top:6px}
.err{color:var(--bad)}
@media (max-width:760px){section{flex-direction:column} .imgs{flex-basis:auto}}
</style></head><body>
<div id=top><b id=progress></b><label><input type=checkbox id=hide> hide reviewed</label><button id=next>next unreviewed</button>
<a href=score target=_blank>score</a>
<span class=dim>Label chips: tap once = wrong, twice = true but vague/useless, three times = right again. Untouched counts as right.
"parent" = added by the vocabulary (Helicopter adds Aircraft); "now" = PhotoPrism's current label and its source.</span></div>
<div id=cards></div>
<script>
const ITEMS = __ITEMS__;
const N = ITEMS.length, state = {}, timers = {};
const el = (tag, cls, text) => { const e = document.createElement(tag); if (cls) e.className = cls; if (text != null) e.textContent = text; return e; };
function st(it) {
  return state[it.uid] ||= Object.assign({labels: {}, missing: "", text: {}, better: "", comment: "", reviewed: false}, it.saved);
}
function save(it, now) {
  clearTimeout(timers[it.uid]);
  const go = () => fetch("save", {method: "POST", headers: {"Content-Type": "application/json"},
    body: JSON.stringify(Object.assign({uid: it.uid}, st(it)))})
    .then(r => { if (!r.ok) alert("not saved: HTTP " + r.status); }, e => alert("not saved: " + e));
  if (now) return go(); timers[it.uid] = setTimeout(go, 400);
}
function progress() {
  const done = ITEMS.filter(it => st(it).reviewed).length;
  document.getElementById("progress").textContent = `${done} / ${N} reviewed`;
}
const CYCLE = {ok: "wrong", wrong: "vague", vague: "ok"};
function card(it) {
  const s = st(it), sec = el("section"); sec.id = it.uid; if (s.reviewed) sec.classList.add("done");
  const imgs = el("div", "imgs");
  if (it.frames.length) { imgs.classList.add("frames"); it.frames.forEach(f => { const i = el("img"); i.loading = "lazy"; i.src = f; imgs.append(i); }); }
  else { const i = el("img"); i.loading = "lazy"; i.src = `media/${it.uid}-720.jpg`; i.title = "click: 1280 px";
         i.onclick = () => { i.src = i.src.includes("-720.") ? `media/${it.uid}-1280.jpg` : `media/${it.uid}-720.jpg`; }; imgs.append(i); }
  const body = el("div", "body");
  body.append(el("h2", null, it.file), el("div", "dim", `${it.type} · ${it.why}${it.context ? " · " + it.context : ""} · ${it.uid}`));
  for (const [z, e] of Object.entries(it.errors)) if (e) body.append(el("div", "err", `${z}: ${e}`));
  const chips = el("div", "chips");
  it.chips.forEach(c => {
    const b = el("button", "chip", c.name); b.append(el("small", null, c.tags.join(" · ")));
    const paint = () => { b.className = "chip " + (s.labels[c.key] || "ok"); };
    b.onclick = () => { const v = CYCLE[s.labels[c.key] || "ok"]; if (v === "ok") delete s.labels[c.key]; else s.labels[c.key] = v; paint(); save(it); };
    paint(); chips.append(b);
  });
  body.append(chips);
  const miss = el("input"); miss.type = "text"; miss.placeholder = "missing labels, comma separated"; miss.value = s.missing;
  miss.oninput = () => { s.missing = miss.value; save(it); }; body.append(miss);
  const texts = el("div", "texts"), sizes = Object.keys(it.texts);
  sizes.forEach(z => {
    const box = el("div"), t = s.text[z] ||= {};
    box.append(el("div", "dim", `${z} px`));
    ["caption", "subject", "notes"].forEach(k => {
      const row = el("div", "t"), b = el("button", "v");
      const paint = () => { b.textContent = t[k] === "wrong" ? "✗" : "✓"; b.className = "v" + (t[k] === "wrong" ? " wrong" : ""); };
      b.title = `${k}: tap if it states something wrong`;
      b.onclick = () => { t[k] = t[k] === "wrong" ? "ok" : "wrong"; paint(); save(it); };
      paint(); row.append(b, el("span", null, (k === "caption" ? "" : k + ": ") + (it.texts[z][k] || "—"))); box.append(row);
    });
    const inv = el("label"), cb = el("input"); cb.type = "checkbox"; cb.checked = !!t.invented;
    cb.onchange = () => { t.invented = cb.checked; save(it); };
    inv.append(cb, " invents a name, date or place"); box.append(inv); texts.append(box);
  });
  body.append(texts);
  if (sizes.length > 1) {
    const r = el("div", "dim"); r.append("Better text: ");
    ["720", "1280", "same"].forEach(v => { const l = el("label"), o = el("input"); o.type = "radio"; o.name = "b" + it.uid;
      o.checked = s.better === v; o.onchange = () => { s.better = v; save(it); }; l.append(o, ` ${v}  `); r.append(l); });
    body.append(r);
  }
  const com = el("input"); com.type = "text"; com.placeholder = "comment (optional)"; com.value = s.comment;
  com.oninput = () => { s.comment = com.value; save(it); }; body.append(com);
  const done = el("button", "done", s.reviewed ? "Reviewed ✓ (again)" : "Done ✓");
  done.onclick = () => { s.reviewed = true; sec.classList.add("done"); done.textContent = "Reviewed ✓ (again)"; save(it, true); progress(); next(it.uid); };
  body.append(done);
  sec.append(imgs, body); return sec;
}
function next(after) {
  const i = ITEMS.findIndex(it => it.uid === after);
  const n = ITEMS.slice(i + 1).concat(ITEMS.slice(0, i + 1)).find(it => !st(it).reviewed);
  if (n) document.getElementById(n.uid).scrollIntoView({behavior: "smooth", block: "start"});
}
const cards = document.getElementById("cards"); ITEMS.forEach(it => cards.append(card(it))); progress();
document.getElementById("hide").onchange = e => document.body.classList.toggle("hide", e.target.checked);
document.getElementById("next").onclick = () => next(null);
</script></body></html>"""


def media_file(path):
    """The JPEG under MEDIA that a /media/… URL path names, or None: nothing outside MEDIA is ever served."""
    f = os.path.normpath(os.path.join(OUT, path.lstrip("/")))
    if path.startswith("/media/") and f.startswith(MEDIA + os.sep) and f.endswith(".jpg") and os.path.isfile(f):
        return f
    return None


def valid_review(r):
    """True if a /save body has the review page's shape ({uid, labels: {name: ok|wrong|vague}, text: {720|1280:
    {caption|subject|notes: ok|wrong, invented: bool}}, better, missing, comment, reviewed}), so nothing else reaches
    review.jsonl or score.html."""
    s = lambda v: isinstance(v, str) and len(v) < 5000
    text_ok = lambda t: isinstance(t, dict) and all(
        (k == "invented" and isinstance(v, bool)) or (k in ("caption", "subject", "notes") and v in ("ok", "wrong"))
        for k, v in t.items())
    return (isinstance(r, dict) and isinstance(r.get("labels", {}), dict)
            and all(s(k) and v in ("ok", "wrong", "vague", "") for k, v in r.get("labels", {}).items())
            and r.get("better", "") in ("", "720", "1280", "same") and s(r.get("missing", ""))
            and s(r.get("comment", "")) and isinstance(r.get("reviewed", False), bool)
            and isinstance(r.get("text", {}), dict)
            and all(k in ("720", "1280") and text_ok(v) for k, v in r.get("text", {}).items()))


class Review(http.server.BaseHTTPRequestHandler):
    """The review page on 127.0.0.1 only. Requests naming another host (DNS rebinding) and saves from another origin
    or without a JSON body (cross-site forms) are refused."""

    def allowed(self):
        hosts = {f"127.0.0.1:{PORT}", f"localhost:{PORT}"}
        origin = self.headers.get("Origin")
        return self.headers.get("Host") in hosts and (origin is None or origin.split("//")[-1] in hosts)

    def send(self, code, body, ctype):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("X-Frame-Options", "DENY")   # a hostile page could frame it and steer the clicks
        self.send_header("Content-Security-Policy", "frame-ancestors 'none'")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if not self.allowed():
            return self.send(403, b"forbidden", "text/plain")
        path = self.path.split("?")[0]
        if path == "/":
            items = json.dumps(review_items(), ensure_ascii=False).replace("<", "\\u003c")   # no tag can end the script
            return self.send(200, PAGE.replace("__ITEMS__", items).encode(), "text/html; charset=utf-8")
        if path == "/score":   # rebuilt on every visit, so it always counts the latest reviews
            score()
            with open(os.path.join(OUT, "score.html"), "rb") as fh:
                return self.send(200, fh.read(), "text/html; charset=utf-8")
        f = media_file(path)
        if f:
            with open(f, "rb") as fh:
                return self.send(200, fh.read(), "image/jpeg")
        self.send(404, b"not found", "text/plain")

    def do_POST(self):
        if not self.allowed() or not (self.headers.get("Content-Type") or "").startswith("application/json"):
            return self.send(403, b"forbidden", "text/plain")
        if self.path != "/save":
            return self.send(404, b"not found", "text/plain")
        try:
            size = int(self.headers.get("Content-Length", 0))
            if not 0 < size < 1_000_000:
                raise ValueError("bad size")
            r = json.loads(self.rfile.read(size))
            if not valid_review(r) or r.get("uid") not in {s["uid"] for s in load_sample()}:
                raise ValueError("not a review")
        except Exception as e:
            return self.send(400, str(e).encode(), "text/plain")
        r["time"] = datetime.datetime.now().isoformat(timespec="seconds")
        with open(REVIEW, "a", encoding="utf-8") as f:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
        self.send(200, b'{"ok":true}', "application/json")

    def log_message(self, *args):
        pass


def review():
    sys.stdout.reconfigure(errors="replace")   # score() prints; a Windows console can't show every character
    print(f"review page: http://127.0.0.1:{PORT}/  (Ctrl-C stops; answers are saved as you go)", flush=True)
    http.server.ThreadingHTTPServer(("127.0.0.1", PORT), Review).serve_forever()


# ---- score -------------------------------------------------------------------------------------------------------

def pct(a, b):
    return f"{100 * a / b:.0f}%" if b else "–"


BANDS = [(0, 5), (6, 10), (11, 20), (21, 40), (41, 100)]


def label_uncertainty(row, vocab):
    """Uncertainty per written label (lower case), as rules.plan sets it: the model's own, a parent the surest child's."""
    out = {}
    for l in (row.get("answer") or {}).get("labels") or []:
        name, _ = vocab.normalize(l.get("name"))
        if name:
            u = rules.uncertainty(l.get("confidence"))
            for n in [name] + vocab.with_parents(name):
                out[n.lower()] = min(out.get(n.lower(), 999), u)
    return out


def score():
    vocab = rules.Vocabulary()
    sample = {s["uid"]: s for s in load_sample()}
    res = {size: last_by_uid(results_path(size)) for size in SIZES}
    rev = {u: r for u, r in last_by_uid(REVIEW).items() if r.get("reviewed") and u in sample}
    verdict = lambda u, name: rev[u].get("labels", {}).get(name.lower(), "ok")

    def truth(u):
        """Labels the reviewer accepted from any source, plus the ones they added (mapped through the vocabulary)."""
        t = set()
        for size in SIZES:
            t |= {l["name"].lower() for l in (res[size].get(u) or {}).get("labels") or [] if verdict(u, l["name"]) == "ok"}
        t |= {n.lower() for n, _, _ in (res[720].get(u) or res[1280].get(u) or {}).get("current") or []
              if n and verdict(u, n) == "ok"}
        for m in (rev[u].get("missing") or "").split(","):
            if m.strip():
                t.add((vocab.normalize(m)[0] or m.strip()).lower())
        return t

    def tally(sets):
        """sets: {uid: [label names]} -> counts of ok / wrong / vague, precision and recall."""
        c = collections.Counter(verdict(u, n) for u, names in sets.items() for n in names)
        hit = sum(len({n.lower() for n in names} & truth(u)) for u, names in sets.items())
        total = sum(len(truth(u)) for u in sets)
        return {"labels": sum(c.values()), "per item": round(sum(c.values()) / max(len(sets), 1), 1), "ok": c["ok"],
                "wrong": c["wrong"], "vague": c["vague"], "precision": pct(c["ok"], c["ok"] + c["wrong"]),
                "vague share": pct(c["vague"], sum(c.values())), "recall": pct(hit, total)}

    photos = [u for u in rev if res[720].get(u, {}).get("valid") and res[1280].get(u, {}).get("valid")]
    allv = [u for u in rev if res[720].get(u, {}).get("valid")]
    unc = {size: {u: label_uncertainty(r, vocab) for u, r in res[size].items() if r.get("valid")} for size in SIZES}
    bands = {}   # precision by the model's uncertainty, own labels only: where do the guesses start?
    for size in SIZES:
        for u in (allv if size == 720 else photos):
            for l in res[size][u]["labels"]:
                if l["own"]:
                    x = unc[size][u].get(l["name"].lower(), 999)
                    band = next((f"{a}-{b}" for a, b in BANDS if a <= x <= b), "?")
                    bands.setdefault((size, band), collections.Counter())[verdict(u, l["name"])] += 1
    cur = lambda u: (res[720].get(u) or {}).get("current") or []
    rows = {
        f"720 px, model's own labels ({len(allv)} items)": tally({u: [l["name"] for l in res[720][u]["labels"] if l["own"]] for u in allv}),
        "720 px, as written (with parents)": tally({u: [l["name"] for l in res[720][u]["labels"]] for u in allv}),
        f"720 px, own, photos only ({len(photos)})": tally({u: [l["name"] for l in res[720][u]["labels"] if l["own"]] for u in photos}),
        f"1280 px, own, photos only ({len(photos)})": tally({u: [l["name"] for l in res[1280][u]["labels"] if l["own"]] for u in photos}),
        "1280 px, as written, photos only": tally({u: [l["name"] for l in res[1280][u]["labels"]] for u in photos}),
        "720 px, own, uncertainty <= 10 only": tally({u: [l["name"] for l in res[720][u]["labels"] if l["own"] and
                                                       unc[720][u].get(l["name"].lower(), 999) <= 10] for u in allv}),
        "now: built-in classifier (image, onnx)": tally({u: [n for n, s, _ in cur(u) if n and s in rules.RETIRE] for u in allv}),
        "now: all current labels": tally({u: [n for n, _, _ in cur(u) if n] for u in allv}),
    }
    mixups, invented, wrong_text = collections.defaultdict(list), collections.defaultdict(list), collections.Counter()
    for u in rev:
        for size in SIZES:
            r = res[size].get(u)
            if not r or not r.get("valid"):
                continue
            for l in r["labels"]:
                if l["own"] and l["name"].lower() in AIRCRAFT_TYPES and verdict(u, l["name"]) == "wrong":
                    mixups[size].append((u, l["name"], rev[u].get("missing", "")))
            t = (rev[u].get("text") or {}).get(str(size)) or {}
            if t.get("invented"):
                invented[size].append((u, (r.get("answer") or {}).get("notes", "")))
            for k in ("caption", "subject", "notes"):
                if t.get(k) == "wrong":
                    wrong_text[(size, k)] += 1
    better = collections.Counter(rev[u].get("better") or "not chosen" for u in photos)
    portrait = [u for u in allv if any((n or "").lower() == "portrait" for n, _, _ in cur(u))]
    pv = collections.Counter(verdict(u, "Portrait") for u in portrait)
    people = sum(1 for u in portrait if any(l["name"].lower() == "people" for l in res[720][u]["labels"]))
    secs = {size: [r["secs"] for r in res[size].values() if r.get("secs")] for size in SIZES}

    e = html.escape
    lines = [f"Reviewed {len(rev)} of {len(sample)} items; {len(photos)} photos have both sizes."]
    out = [f"<h1>Gold set score</h1><p class=dim>{e(lines[0])} Prompt {e(PROMPT_VERSION)}, model {e(model.NAME)}, "
           f"{datetime.datetime.now():%Y-%m-%d %H:%M}.</p><h2>Labels</h2><table><tr><th></th>"
           + "".join(f"<th>{k}</th>" for k in next(iter(rows.values()))) + "</tr>"]
    for name, t in rows.items():
        out.append(f"<tr><th>{e(name)}</th>" + "".join(f"<td>{v}</td>" for v in t.values()) + "</tr>")
        lines.append(f"{name}: precision {t['precision']}, recall {t['recall']}, vague {t['vague share']}, "
                     f"{t['per item']} per item")
    out.append("</table><p class=dim>Precision = right / (right + wrong); vague labels are counted apart. Recall = share of "
               "the labels the reviewer accepted from any source, or added, that this set contains.</p>")
    out.append("<h2>By the model's uncertainty (own labels)</h2><table><tr><th>size</th><th>uncertainty</th><th>labels</th>"
               "<th>right</th><th>wrong</th><th>vague</th><th>precision</th><th>vague share</th></tr>")
    for size in SIZES:
        for a, b in BANDS:
            c = bands.get((size, f"{a}-{b}"), collections.Counter())
            n = sum(c.values())
            out.append(f"<tr><td>{size}</td><td>{a}-{b}</td><td>{n}</td><td>{c['ok']}</td><td>{c['wrong']}</td>"
                       f"<td>{c['vague']}</td><td>{pct(c['ok'], c['ok'] + c['wrong'])}</td><td>{pct(c['vague'], n)}</td></tr>")
            if n:
                lines.append(f"{size} px uncertainty {a}-{b}: {n} labels, precision {pct(c['ok'], c['ok'] + c['wrong'])}, "
                             f"vague {pct(c['vague'], n)}")
    out.append("</table>")
    out.append("<h2>D12 pass bar</h2><ul>")
    for size in SIZES:
        m, i = mixups[size], invented[size]
        out.append(f"<li><b>{size} px:</b> {len(m)} aircraft mix-ups, {len(i)} texts with an invented name, date or place"
                   + "".join(f"<br><span class=dim>{e(u)} {e(sample[u]['path'])}/{e(sample[u]['name'])}: "
                             f"{e(n)} (missing: {e(miss or '–')})</span>" for u, n, miss in m)
                   + "".join(f"<br><span class=dim>{e(u)} invented: {e(t[:200])}</span>" for u, t in i) + "</li>")
        lines.append(f"D12 {size} px: {len(m)} aircraft mix-ups, {len(i)} invented names/dates/places")
    out.append("</ul><h2>Texts marked wrong</h2><ul>" + "".join(
        f"<li>{size} px {k}: {wrong_text[(size, k)]}</li>" for size in SIZES for k in ("caption", "subject", "notes")) + "</ul>")
    out.append(f"<h2>720 vs 1280</h2><p>Better text: {', '.join(f'{html.escape(str(k))} {v}' for k, v in better.most_common())}. Median seconds "
               f"per item: " + ", ".join(f"{z} px {statistics.median(secs[z]):.1f}" for z in SIZES if secs[z]) + ".</p>")
    out.append(f"<h2>Portrait</h2><p>{len(portrait)} reviewed items carry the current Portrait label: right "
               f"{pv['ok']}, wrong {pv['wrong']}, vague {pv['vague']}. The 720 run writes People on {people} of them.</p>")
    lines += [f"720 vs 1280 better text: {dict(better)}", f"Portrait: {len(portrait)} items, {dict(pv)}, People written on {people}"]
    page = ("<!doctype html><html lang=en><head><meta charset=utf-8><meta name=viewport content='width=device-width,"
            "initial-scale=1'><meta http-equiv=Content-Security-Policy content=\"default-src 'none'; img-src data:; style-src 'unsafe-inline'\"><title>Gold set score</title><style>:root{--bg:#fafaf8;--fg:#1c1c1a;--dim:#6b6b66;"
            "--line:#e4e2dc}@media (prefers-color-scheme:dark){:root{--bg:#161615;--fg:#ecebe6;--dim:#9b9a94;"
            "--line:#33322f}}body{background:var(--bg);color:var(--fg);font:15px/1.45 system-ui,sans-serif;"
            "max-width:1100px;margin:0 auto;padding:16px}.dim{color:var(--dim);font-size:13px}table{border-collapse:"
            "collapse;font-size:13px;display:block;overflow-x:auto}th,td{border:1px solid var(--line);padding:4px 8px;"
            "text-align:left}</style></head><body>" + "".join(out) + "</body></html>")
    with open(os.path.join(OUT, "score.html"), "w", encoding="utf-8") as f:
        f.write(page)
    print("\n".join(lines))
    print("score:", os.path.join(OUT, "score.html"))


if __name__ == "__main__":
    cmd, arg = (sys.argv[1] if len(sys.argv) > 1 else "review"), (sys.argv[2] if len(sys.argv) > 2 else None)
    {"pick": pick, "prepare": prepare, "run": lambda: run(arg or "720"), "review": review, "score": score}[cmd]()
