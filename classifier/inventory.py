"""Pages the library: listing() returns every photo of one listing with its files joined, record() the fields the
pipeline keeps. Run as a script, it writes an inventory of all items but archived ones (D13) with a summary:

  python -m classifier.inventory      temp.local/inventory/photos.jsonl and summary.json (personal data)"""
import collections, datetime, json, os, statistics, time
from .ppapi import LOCAL, PhotoPrism

OUT = os.path.join(LOCAL, "inventory")
PAGE = 1000


def load():
    """The records written by the last inventory run."""
    with open(os.path.join(OUT, "photos.jsonl"), encoding="utf-8") as f:
        return [json.loads(l) for l in f]


def listing(pp, known=None, **flags):
    """All photos of one listing, merged per photo. Offsets count file rows, so a photo can straddle two pages;
    its file lists are joined by UID. With known (a set of UIDs), stops after the first page that is all known."""
    photos, offset, t0 = {}, 0, time.time()
    while True:
        rows, _ = pp.search(count=PAGE, offset=offset, merged="true", **flags)
        if not rows:
            break
        for r in rows:
            if r["UID"] in photos:
                photos[r["UID"]]["Files"] = (photos[r["UID"]].get("Files") or []) + (r.get("Files") or [])
            else:
                photos[r["UID"]] = r
        if known is not None and all(r["UID"] in known for r in rows):
            break
        offset += PAGE
        if offset % (10 * PAGE) == 0:
            print(f"  {flags or 'default'}: offset {offset}, {len(photos)} photos, {time.time() - t0:.0f}s", flush=True)
        time.sleep(0.3)   # back-to-back pages would keep a 1-CPU PhotoPrism busy for everyone else
    return photos


def record(p, hidden):
    """The fields the pipeline keeps from a merged search row: added is CreatedAt (UTC), taken is TakenAtLocal."""
    files = {f.get("UID"): f for f in p.get("Files") or []}.values()
    return {"uid": p["UID"], "type": p.get("Type"), "hidden": hidden, "quality": p.get("Quality"),
            "taken": p.get("TakenAtLocal"), "takenSrc": p.get("TakenSrc"), "added": p.get("CreatedAt"),
            "edited": p.get("EditedAt"), "title": p.get("Title"), "caption": p.get("Caption"),
            "lat": p.get("Lat"), "lng": p.get("Lng"), "placeSrc": p.get("PlaceSrc"), "place": p.get("PlaceLabel"),
            "city": p.get("PlaceCity"), "country": p.get("Country"), "path": p.get("Path"), "name": p.get("Name"),
            "root": p.get("FileRoot"), "w": p.get("Width"), "h": p.get("Height"), "private": p.get("Private"),
            "scan": p.get("Scan"), "panorama": p.get("Panorama"), "hash": p.get("Hash"),
            "files": [{"uid": f.get("UID"), "hash": f.get("Hash"), "type": f.get("FileType"),
                       "media": f.get("MediaType"), "primary": f.get("Primary"), "codec": f.get("Codec"),
                       "duration": f.get("Duration"), "size": f.get("Size"), "w": f.get("Width"),
                       "h": f.get("Height")} for f in files]}


def bucket(sec):
    for limit, name in ((10, "<10 s"), (30, "10-30 s"), (60, "30-60 s"), (120, "1-2 min"), (300, "2-5 min"),
                        (600, "5-10 min"), (1800, "10-30 min")):
        if sec < limit:
            return name
    return ">=30 min"


def summarise(recs, archived):
    c = collections.Counter
    now = datetime.datetime.now(datetime.timezone.utc)
    added = [datetime.datetime.fromisoformat(r["added"]) for r in recs if r.get("added")]
    s = {"in_scope": len(recs), "archived_not_in_scope": archived,
         "by_type": dict(c(r["type"] for r in recs).most_common()),
         "hidden": sum(r["hidden"] for r in recs),
         "review_quality_below_3": sum(0 <= (r["quality"] or 0) < 3 for r in recs),
         "with_gps": sum(bool(r["lat"] or r["lng"]) for r in recs),
         "place_src": dict(c(r["placeSrc"] or "-" for r in recs).most_common()),
         "with_caption": sum(bool(r["caption"]) for r in recs),
         "private": sum(bool(r["private"]) for r in recs),
         "taken_year": dict(sorted(c((r["taken"] or "")[:4] for r in recs).items())),
         "top_folders": dict(c((r["path"] or "").split("/")[0] or "(root)" for r in recs).most_common(40)),
         "folders_top_level": len({(r["path"] or "").split("/")[0] for r in recs}),
         "added_last_7_days": sum((now - a).days < 7 for a in added),
         "added_last_30_days": sum((now - a).days < 30 for a in added),
         "added_last_365_days": sum((now - a).days < 365 for a in added),
         "added_by_month_last_12": dict(sorted(c(a.strftime("%Y-%m") for a in added if (now - a).days < 366).items()))}
    videos = []
    for r in recs:
        vf = [f for f in r["files"] if f["media"] == "video" or (f["duration"] or 0) > 0]
        if vf:
            f = max(vf, key=lambda f: f["duration"] or 0)
            videos.append((r["type"], (f["duration"] or 0) / 1e9, f["size"] or 0, f["codec"], max(f["w"] or 0, f["h"] or 0)))
    for kind in ("video", "live", "animated"):
        v = [x for x in videos if x[0] == kind]
        if not v:
            continue
        d = sorted(x[1] for x in v)
        s[f"{kind}_survey"] = {
            "count": len(v), "with_duration": sum(x > 0 for x in d), "total_hours": round(sum(d) / 3600, 1),
            "median_s": round(statistics.median(d), 1), "p90_s": round(d[int(0.9 * (len(d) - 1))], 1),
            "max_s": round(d[-1], 1), "total_gb": round(sum(x[2] for x in v) / 1e9, 1),
            "duration_buckets": dict(c(bucket(x) for x in d)),
            "codecs": dict(c(x[3] or "-" for x in v).most_common()),
            "long_side": dict(c("<=720" if x[4] <= 720 else "<=1080" if x[4] <= 1080 else "<=2160" if x[4] <= 2160
                                else ">2160" for x in v))}
    return s


def main():
    os.makedirs(OUT, exist_ok=True)
    pp = PhotoPrism("read")
    t = time.time()
    default = listing(pp)
    hidden = listing(pp, hidden="true")
    archived = len(listing(pp, archived="true"))
    recs = [record(p, False) for u, p in default.items()] + [record(p, True) for u, p in hidden.items() if u not in default]
    with open(os.path.join(OUT, "photos.jsonl"), "w", encoding="utf-8") as f:
        for r in recs:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    s = summarise(recs, archived)
    s["generated"] = datetime.datetime.now().isoformat(timespec="seconds")
    s["seconds"] = round(time.time() - t)
    with open(os.path.join(OUT, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(s, f, ensure_ascii=False, indent=1)
    print(json.dumps(s, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
