"""Checks the PhotoPrism API with the read client: token, search, details, thumbnails, a video download, latency, and
that a write is refused (it goes to a UID that doesn't exist). Writes nothing.

  python -m classifier.check_api

Prints a short report and writes the details to temp.local/m1/check-api.json, both with tokens redacted."""
import json, os, statistics, struct, time
from .ppapi import LOCAL, ApiError, PhotoPrism, redact

OUT = os.path.join(LOCAL, "m1")
report = {}


def jpeg_size(b):
    """(width, height) from a JPEG's SOF marker, or None."""
    i = 2
    while i + 9 < len(b) and b[i] == 0xFF:
        marker, length = b[i + 1], struct.unpack(">H", b[i + 2:i + 4])[0]
        if marker in (0xC0, 0xC1, 0xC2):
            h, w = struct.unpack(">HH", b[i + 5:i + 9])
            return w, h
        i += 2 + length
    return None


def check(name, fn):
    t = time.time()
    try:
        result = fn()
        report[name] = {"ok": True, "result": result}
        print(f"ok    {name} ({time.time() - t:.2f}s): {redact(json.dumps(result, ensure_ascii=False))[:400]}")
        return result
    except Exception as e:
        report[name] = {"ok": False, "error": f"{type(e).__name__}: {e}"}
        print(f"FAIL  {name}: {type(e).__name__}: {redact(e)[:300]}")


def summary(p):
    d = p.get("Details") or {}
    return {"UID": p.get("UID"), "Type": p.get("Type"), "TakenAtLocal": p.get("TakenAtLocal"),
            "Title": p.get("Title"), "TitleSrc": p.get("TitleSrc"),
            "Caption": p.get("Caption"), "CaptionSrc": p.get("CaptionSrc"),
            "Subject": d.get("Subject"), "SubjectSrc": d.get("SubjectSrc"),
            "Notes": d.get("Notes"), "NotesSrc": d.get("NotesSrc"),
            "Keywords": d.get("Keywords"), "KeywordsSrc": d.get("KeywordsSrc"),
            "PlaceID": p.get("PlaceID"), "PlaceSrc": p.get("PlaceSrc"),
            "Labels": [(l.get("Label", {}).get("Name"), l.get("LabelSrc"), l.get("Uncertainty")) for l in p.get("Labels") or []],
            "Files": [(f.get("FileType"), f.get("MediaType"), f.get("Primary"), f.get("Duration")) for f in p.get("Files") or []]}


def main():
    os.makedirs(OUT, exist_ok=True)
    pp = PhotoPrism("read")
    check("token", lambda: {"scope": (pp.token(), pp.scope)[1], "valid_h": round((pp.expires - time.time()) / 3600, 1)})
    check("version", lambda: pp.get("/api/v1/config").get("version"))
    check("label list", lambda: {"labels": len(pp.labels())})   # apply's spellings (D42): 403 without the labels scope

    page = check("search", lambda: (lambda r: {"n": len(r[0]), "X-Count": r[1].get("X-Count"),
                                                "keys": sorted(r[0][0].keys()) if r[0] else []})(
        pp.search(count=5, offset=0, merged="true")))
    hb = check("label:hummingbird", lambda: [(p["UID"], p.get("Type"), p.get("Title")) for p in
                                             pp.search(q="label:hummingbird", count=20, offset=0, merged="true")[0]])
    view = check("viewer results", lambda: (lambda v: {"keys": sorted(v[0].keys()) if v else [],
                                                       "thumbs": sorted((v[0].get("Thumbs") or {}).keys()) if v else [],
                                                       "sample": v[0] if v else None})(
        pp.get("/api/v1/photos/view", count=1, offset=0, merged="true")))

    photo_uid = hb[0][0] if hb else None
    if not photo_uid:
        photo_uid = pp.search(count=1, offset=0, merged="true")[0][0]["UID"]
    detail = check("photo details", lambda: summary(pp.photo(photo_uid)))
    report["photo_raw"] = pp.photo(photo_uid)

    def thumb(size):
        v = pp.get("/api/v1/photos/view", uid=photo_uid, count=1, offset=0, merged="true")
        src = v[0]["Thumbs"][size]["src"]
        t = time.time()
        b, h = pp.fetch(src)
        return {"src": src, "type": h.get("Content-Type"), "bytes": len(b), "size": jpeg_size(b),
                "ms": round((time.time() - t) * 1000)}
    check("thumb fit_720", lambda: thumb("fit_720"))
    check("thumb fit_1280", lambda: thumb("fit_1280"))

    def video():
        v = pp.get("/api/v1/photos/view", video="true", count=1, offset=0, merged="true")[0]
        url = v.get("DownloadUrl") or ""
        b, h = pp.fetch(url, limit=1 << 20)
        return {"uid": v.get("UID"), "url": url, "type": h.get("Content-Type"), "length": h.get("Content-Length"),
                "read": len(b), "details": summary(pp.photo(v["UID"]))}
    check("video download (first 1 MB)", video)

    def refused():
        try:
            pp.call("POST", "/api/v1/photos/pzzzzzzzzzzzzzzz/label", body={"Name": "m1 scope probe", "Uncertainty": 100})
        except ApiError as e:
            if e.status in (401, 403):
                return f"refused with {e.status}"
            raise AssertionError(f"expected 403, got {e.status}: the read scope would allow writes") from None
        raise AssertionError("the write was accepted")
    check("write refused with read scope", refused)

    def latency():
        uids = [p["UID"] for p in pp.search(count=10, offset=100, merged="true")[0]]
        ms = []
        for u in uids:
            t = time.time()
            pp.photo(u)
            ms.append((time.time() - t) * 1000)
        return {"n": len(ms), "median_ms": round(statistics.median(ms)), "max_ms": round(max(ms))}
    check("photo details latency", latency)

    with open(os.path.join(OUT, "check-api.json"), "w", encoding="utf-8") as f:
        f.write(redact(json.dumps(report, ensure_ascii=False, indent=1, default=str)))
    failed = [k for k, v in report.items() if isinstance(v, dict) and v.get("ok") is False]
    print("\nall checks passed" if not failed else f"\n{len(failed)} failed: {', '.join(failed)}")


if __name__ == "__main__":
    main()
