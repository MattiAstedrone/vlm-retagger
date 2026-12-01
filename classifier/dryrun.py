"""Dry run: what the script would write for a sample of ~50 items, without writing anything.

  python -m classifier.dryrun prepare           pick the sample, fetch thumbnails, download videos and pick their frames
  python -m classifier.dryrun run               ask the model, apply the rules, write results + report (model server)
  python -m classifier.dryrun replan [version]  re-apply the current rules and vocabulary to stored answers (no model)
  python -m classifier.dryrun report [version]  re-render the HTML report

Uses only the read client. Everything goes to temp.local/dryrun/ (personal data, never in git): sample.json, media/,
results-<prompt version>.jsonl and report-<prompt version>.html. The report shows each item's current state, the model's
answer and the intended writes from classifier/rules.py, the same rules the pipeline's apply stage executes."""
import base64, collections, datetime, html, json, os, random, sys
from . import frames, model, rules
from .inventory import load as inventory
from .ppapi import LOCAL, PhotoPrism
from .prompt import PROMPT_VERSION, context_for, request

OUT = os.path.join(LOCAL, "dryrun")
MEDIA = os.path.join(OUT, "media")


def pick_sample(pp, n=50, seed=27):
    """A fixed, varied sample: the Hummingbird items, other aircraft, each kind of existing caption, short videos, live
    photos, RAW files, then random photos."""
    rnd, recs = random.Random(seed), inventory()
    by_uid = {r["uid"]: r for r in recs}
    chosen = collections.OrderedDict()

    def take(items, k, why):
        for r in rnd.sample(items, min(k, len(items))) if len(items) > k else items:
            if r["uid"] not in chosen and len(chosen) < n:
                chosen[r["uid"]] = why

    take([by_uid[p["UID"]] for p in pp.search(q="label:hummingbird", count=50, offset=0, merged="true")[0]
          if p["UID"] in by_uid], 10, "Hummingbird label")
    take([by_uid[p["UID"]] for p in pp.search(q="label:aircraft", count=200, offset=0, merged="true")[0]
          if p["UID"] in by_uid and by_uid[p["UID"]]["type"] in ("image", "raw")], 6, "Aircraft label")
    junk = rules.load_junk()
    for j in sorted(junk):
        take([r for r in recs if (r["caption"] or "").strip().lower() == j], 1, f"junk caption '{j}'")
    take([r for r in recs if (r["caption"] or "").startswith("(c)")], 2, "copyright caption")
    take([r for r in recs if "," in (r["caption"] or "") and r["type"] == "image"], 2, "people-name caption")
    short = lambda r: any(f["media"] == "video" and 8e9 <= (f["duration"] or 0) <= 60e9 and (f["size"] or 0) < 150e6
                          for f in r["files"])
    take([r for r in recs if r["type"] == "video" and short(r)], 3, "short video")
    take([r for r in recs if r["type"] == "live"], 2, "live photo")
    take([r for r in recs if r["type"] == "raw"], 4, "RAW")
    take([r for r in recs if r["type"] == "image"], n - len(chosen), "random photo")
    return [{"uid": u, "why": w, "type": by_uid[u]["type"], "path": by_uid[u]["path"], "name": by_uid[u]["name"]}
            for u, w in chosen.items()]


def frames_for(pp, uid, detail, media=MEDIA):
    """Download the video original and pick its frames. Returns (list of JPEG paths, list of times) or ([], [])."""
    vf = max((f for f in detail.get("Files") or [] if f.get("MediaType") == "video"),
             key=lambda f: f.get("Duration") or 0, default=None)
    if not vf:
        return [], []
    frames.check(uid, vf.get("Hash"), vf.get("FileType") or "mp4")
    video = os.path.join(media, f"{uid}.{vf.get('FileType') or 'mp4'}")
    fdir = os.path.join(media, f"{uid}-frames")
    if not os.path.exists(os.path.join(fdir, "frames.json")):
        if not os.path.exists(video) and not frames.download(pp, uid, vf["Hash"], video):
            return [], []
        err = frames.pick(media, os.path.basename(video), uid)
        if err:
            print(f"  frames failed for {uid}: {err}", flush=True)
            return [], []
    return frames.read(fdir)


def prepare():
    os.makedirs(MEDIA, exist_ok=True)
    pp = PhotoPrism("read")
    path = os.path.join(OUT, "sample.json")
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            sample = json.load(f)
    else:
        sample = pick_sample(pp)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(sample, f, ensure_ascii=False, indent=1)
    print(f"sample: {len(sample)} items, {dict(collections.Counter(s['type'] for s in sample))}", flush=True)
    for s in sample:
        frames.check(s["uid"])
        thumb = os.path.join(MEDIA, s["uid"] + ".jpg")
        if not os.path.exists(thumb):
            with open(thumb, "wb") as f:
                f.write(pp.thumb(s["uid"], "fit_720"))
        if s["type"] == "video":
            paths, _ = frames_for(pp, s["uid"], pp.photo(s["uid"]))
            print(f"  video {s['uid']}: {len(paths)} frames", flush=True)
    print("prepared:", MEDIA)


def results_path(version=PROMPT_VERSION):
    return os.path.join(OUT, f"results-{version}.jsonl")


def current_state(detail):
    d = detail.get("Details") or {}
    return {"Title": detail.get("Title"), "TitleSrc": detail.get("TitleSrc"), "Caption": detail.get("Caption"),
            "CaptionSrc": detail.get("CaptionSrc"), "Subject": d.get("Subject"), "Notes": d.get("Notes"),
            "Keywords": d.get("Keywords"),
            "Labels": [((l.get("Label") or {}).get("Name"), l.get("LabelSrc"), l.get("Uncertainty"))
                       for l in detail.get("Labels") or []]}


def replan(version=None):
    """Re-apply the current rules and vocabulary to stored answers (no model needed), then re-render the report."""
    path = results_path(version or PROMPT_VERSION)
    pp, junk, vocab = PhotoPrism("read"), rules.load_junk(), rules.Vocabulary()
    with open(path, encoding="utf-8") as f:
        rows = [json.loads(l) for l in f]
    for r in rows:
        if r.get("answer"):
            detail = pp.photo(r["uid"])
            r["actions"], r["current"] = rules.plan(detail, r["answer"], junk, vocab), current_state(detail)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    report(version)


def run():
    if not model.up():
        raise SystemExit(f"the model server at {model.URL} isn't answering")
    pp, junk, vocab = PhotoPrism("read"), rules.load_junk(), rules.Vocabulary()
    by_uid = {r["uid"]: r for r in inventory()}
    with open(os.path.join(OUT, "sample.json"), encoding="utf-8") as f:
        sample = json.load(f)
    out = open(results_path(), "w", encoding="utf-8")
    for i, s in enumerate(sample, 1):
        detail = pp.photo(s["uid"])
        jpegs, times = [os.path.join(MEDIA, s["uid"] + ".jpg")], None
        if s["type"] == "video":
            paths, times = frames_for(pp, s["uid"], detail)
            jpegs = paths or jpegs
        ctx = context_for(by_uid.get(s["uid"], {}))
        imgs = []
        for p in jpegs:
            with open(p, "rb") as f:
                imgs.append(f.read())
        text, b64 = request(imgs, ctx, times)
        row = {**s, "context": ctx.strip(), "frames": len(imgs), "prompt": PROMPT_VERSION, "model": model.NAME}
        try:
            answer, raw, secs = model.ask(text, b64)
            row.update(secs=secs, answer=answer, valid=answer is not None)
            if answer is None:
                row["raw"] = raw[:1000]
            else:
                row["actions"] = rules.plan(detail, answer, junk, vocab)
        except Exception as e:   # recorded in its row: one bad item mustn't end a run
            row.update(valid=False, error=f"{type(e).__name__}: {e}")
        row["current"] = current_state(detail)
        out.write(json.dumps(row, ensure_ascii=False) + "\n")
        out.flush()
        subj = (row.get("answer") or {}).get("subject") or row.get("error", "")
        print(f"{i:3}/{len(sample)} {s['type']:6} {row.get('secs', 0):6.1f}s {subj[:70]}", flush=True)
    out.close()
    report()


OP_STYLE = {"add_label": "add", "confirm_label": "confirm", "retire_label": "retire", "merge_label": "retire",
            "set": "set", "keep": "keep", "note": "note"}
QUIET = ("map_label", "drop_label")   # shown as one line each per card, not as list items


def act_html(a):
    e = html.escape
    if a["op"] == "add_label":
        return f"add label <b>{e(a['name'])}</b> <span class=dim>uncertainty {e(str(a['uncertainty']))}</span>"
    if a["op"] == "confirm_label":
        return f"confirm label <b>{e(a['name'])}</b> <span class=dim>{e(a['was'])} → manual {e(str(a['uncertainty']))}</span>"
    if a["op"] == "retire_label":
        return f"retire label <b>{e(a['name'])}</b> <span class=dim>{e(str(a['src']))} {e(str(a['uncertainty']))}</span>"
    if a["op"] == "merge_label":
        return (f"merge label <b>{e(a['name'])}</b> into <b>{e(a['into'])}</b> "
                f"<span class=dim>{e(str(a['src']))} {e(str(a['uncertainty']))}</span>")
    if a["op"] == "set":
        old = f" <span class=dim>(was “{e(a['old'])}” {e(a['old_src'] or 'auto')})</span>" if a["old"] else ""
        return f"set {e(a['field'])} <span class=dim>[{e(str(a['src']))}]</span>{old}: {e(a['value'])}<div class=why>{e(a['why'])}</div>"
    if a["op"] == "keep":
        old = f" “{e(a.get('old') or '')}”" if a.get("old") else ""
        return f"keep {e(a['field'])}{old}<div class=why>{e(a['why'])}</div>"
    return e(a["text"])


def data_uri(rel):
    """A data: URI of the JPEG at OUT/<rel>, or '' if it's missing."""
    p = os.path.join(OUT, rel)
    if not os.path.exists(p):
        return ""
    with open(p, "rb") as f:
        return "data:image/jpeg;base64," + base64.b64encode(f.read()).decode()


def short_context(c):
    """'taken July 2022 in Millbrook' out of the full context line."""
    c = c or ""
    if "metadata: " in c:
        c = c.split("metadata: ", 1)[1].split(". Use it", 1)[0]
    return c


def report(version=None):
    version = version or PROMPT_VERSION
    with open(results_path(version), encoding="utf-8") as f:
        rows = [json.loads(l) for l in f]
    e = html.escape
    ops = collections.Counter(a["op"] + (":" + a["field"] if a["op"] in ("set", "keep") and not a["field"].startswith("label") else "")
                              for r in rows for a in r.get("actions") or [] if a["op"] not in QUIET)
    added = collections.Counter(a["name"] for r in rows for a in r.get("actions") or [] if a["op"] == "add_label")
    final = collections.Counter(a["name"] for r in rows for a in r.get("actions") or []
                                if a["op"] in ("add_label", "confirm_label"))
    retired = collections.Counter(a["name"] for r in rows for a in r.get("actions") or [] if a["op"] == "retire_label")
    dropped = collections.Counter(f"{a['name']} ({a['why']})" for r in rows for a in r.get("actions") or []
                                  if a["op"] == "drop_label")
    secs = [r["secs"] for r in rows if r.get("secs")]
    cards = []
    for r in rows:
        imgs = [f"media/{r['uid']}.jpg"]
        fdir = os.path.join(MEDIA, f"{r['uid']}-frames")
        if r["type"] == "video" and os.path.isdir(fdir):
            imgs = [f"media/{r['uid']}-frames/{n}" for n in sorted(os.listdir(fdir)) if n.endswith(".jpg")][:8]
        cur, ans = r.get("current") or {}, r.get("answer") or {}
        labels = ", ".join(f"{e(str(n))} <span class=dim>{e(str(s or 'auto'))} {e(str(u))}</span>" for n, s, u in cur.get("Labels") or [])
        acts = "".join(f"<li class={OP_STYLE.get(a['op'], 'note')}>{act_html(a)}</li>" for a in r.get("actions") or []
                       if a["op"] not in QUIET)
        maps = [f"{e(a['name'])} → {e(a['to'])}" + (" (parent)" if a["why"] == "parent" else "")
                for a in r.get("actions") or [] if a["op"] == "map_label"]
        drops = [f"{e(a['name'])} ({e(a['why'])})" for a in r.get("actions") or [] if a["op"] == "drop_label"]
        if maps:
            acts += f"<li class=note>mapped: {', '.join(maps)}</li>"
        if drops:
            acts += f"<li class=note>dropped: {', '.join(drops)}</li>"
        if not r.get("valid"):
            acts = f"<li class=retire>no valid answer: {e(r.get('error') or r.get('raw') or '')}</li>"
        cards.append(f"""<section><div class=imgs>{''.join(f'<img src="{data_uri(i)}" alt="">' for i in imgs)}</div>
<div class=body><h2>{e(r['type'])} · {e((r.get('path') or '') + '/' + (r.get('name') or ''))}</h2>
<p class=dim>{e(r['uid'])} · why in sample: {e(r['why'])} · {r.get('frames', 1)} image(s) · {r.get('secs', '?')} s{(' · context: ' + e(short_context(r['context']))) if r.get('context') else ''}</p>
<p><b>Now:</b> “{e(cur.get('Title') or '')}” · labels: {labels or '<span class=dim>none</span>'}</p>
<p><b>Model:</b> {e(ans.get('subject') or '')} — {e(ans.get('caption') or '')}</p>
<ul>{acts}</ul></div></section>""")
    page = f"""<!doctype html><html lang=en><head><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1">
<meta http-equiv=Content-Security-Policy content="default-src 'none'; img-src data:; style-src 'unsafe-inline'">
<title>Classifier dry run</title><style>
:root{{--bg:#fafaf8;--fg:#1c1c1a;--dim:#6b6b66;--card:#fff;--line:#e4e2dc;--add:#1f7a3f;--retire:#b3261e;--set:#1a5fb4;--keep:#6b6b66;--confirm:#7a5c00}}
@media (prefers-color-scheme:dark){{:root{{--bg:#161615;--fg:#ecebe6;--dim:#9b9a94;--card:#1f1f1d;--line:#33322f;--add:#6fd08c;--retire:#ff8a80;--set:#8ab4ff;--keep:#9b9a94;--confirm:#e0c060}}}}
body{{background:var(--bg);color:var(--fg);font:15px/1.45 system-ui,sans-serif;margin:0 auto;max-width:1100px;padding:16px}}
h1{{font-size:22px}} h2{{font-size:15px;margin:0 0 4px}} .dim,.why{{color:var(--dim);font-size:13px}}
section{{display:flex;gap:16px;background:var(--card);border:1px solid var(--line);border-radius:8px;padding:12px;margin:12px 0}}
.imgs{{flex:0 0 260px;display:flex;flex-wrap:wrap;gap:4px;align-content:flex-start}} .imgs img{{max-width:100%;border-radius:4px}}
section:has(.imgs img:nth-child(2)) .imgs img{{max-width:calc(50% - 2px)}}
.body{{flex:1;min-width:0}} ul{{padding-left:18px;margin:6px 0}} li{{margin:2px 0}}
li.add{{color:var(--add)}} li.retire{{color:var(--retire)}} li.set{{color:var(--set)}} li.keep{{color:var(--keep)}} li.confirm{{color:var(--confirm)}}
li b{{color:var(--fg)}} h3{{font-size:14px;margin:0 0 4px}} p,li{{overflow-wrap:anywhere}}
.summary{{display:flex;flex-wrap:wrap;gap:12px}} .summary>div{{flex:1 1 240px;background:var(--card);border:1px solid var(--line);border-radius:8px;padding:10px;font-size:13px}}
@media (max-width:700px){{section{{flex-direction:column}} .imgs{{flex-basis:auto}}}}
</style></head><body>
<h1>Classifier dry run — nothing was written</h1>
<p class=dim>{len(rows)} items · prompt {e(version)} · model {e(model.NAME)} · {sum(1 for r in rows if r.get('valid'))} valid answers ·
median {sorted(secs)[len(secs) // 2] if secs else '?'} s per item · {datetime.datetime.now():%Y-%m-%d %H:%M}</p>
<div class=summary><div><h3>Intended writes</h3>{'<br>'.join(f'{e(k)}: {v}' for k, v in sorted(ops.items()))}</div>
<div><h3>Labels after the run ({len(final)} distinct, {len(added)} of them new on their photos)</h3>{', '.join(f'{e(k)} {v}' for k, v in final.most_common(80))}</div>
<div><h3>Labels retired</h3>{', '.join(f'{e(k)} {v}' for k, v in retired.most_common(40))}</div>
<div><h3>Model labels dropped</h3>{', '.join(f'{e(k)} {v}' for k, v in dropped.most_common(40)) or 'none'}</div></div>
{''.join(cards)}</body></html>"""
    path = os.path.join(OUT, f"report-{version}.html")
    with open(path, "w", encoding="utf-8") as f:
        f.write(page)
    print("report:", path)


if __name__ == "__main__":
    cmd, arg = (sys.argv[1] if len(sys.argv) > 1 else "run"), (sys.argv[2] if len(sys.argv) > 2 else None)
    {"prepare": prepare, "run": run, "report": lambda: report(arg), "replan": lambda: replan(arg)}[cmd]()
