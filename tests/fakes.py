"""Test doubles: an in-memory PhotoPrism and builders for photos and rows.

FakePhotoPrism follows PhotoPrism 261007's source where the pipeline depends on it (classifier/AGENTS.md):
  POST   /photos/{uid}/label       finds the label by its name as PhotoPrism capitalizes it, else by a slug whose label
                                   has that name in any case or was renamed; else makes it, with a hash-suffixed slug
                                   if another label has its slug. Adds it to the photo as manual, or lowers the
                                   photo's uncertainty of it and makes it manual; no keyword change
  GET    /labels                   labels(): the labels on a photo below uncertainty 100 (its photo count), with
                                   Name, Slug and CustomSlug
  DELETE /photos/{uid}/label/{id}  manual or batch below 100: the row goes; manual or batch at 100: nothing; any other
                                   source: kept at 100 as manual. Then every keyword contained in the label's name goes.
                                   A deleted row answers 404.
  PUT    /photos/{uid}/label/{id}  sets the uncertainty; 0 also makes the label manual
  PUT    /photos/{uid}             top-level fields as sent; Details only with Details.PhotoID, and then all of them,
                                   unsent ones blank; Keywords become sorted unique words; caption words that name a
                                   known label link it (source caption, uncertainty 15)
Failures: fail() raises before the call takes effect, or after it with after=True; drop() answers 200 without storing."""
import copy, hashlib, itertools, re, tempfile, unicodedata
from classifier.ppapi import ApiError, PhotoPrism

DETAILS = ("Keywords", "Notes", "Subject", "Artist", "Copyright", "License")


def words(s):
    """txt.Words as PhotoPrism 261007 has it, written apart from rules.keyword_words so each checks the other."""
    out = []
    for w in re.findall(r"[\w'-]+", (s or "").lower().replace("_", " ")):
        w = w.strip("-'")
        if w and not (w[0].isdigit() and w[-1].isdigit()) and not (len(w) == 1 and w.isascii()):
            out.append(w)
    return out


def slug(s):
    s = unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode().lower()
    return re.sub(r"[^a-z0-9]+", "-", s).strip("-")


def title(s):
    """A label name as PhotoPrism stores it (clean.NameCapitalized): every word, and every part after a hyphen or
    slash, starts upper case. PhotoPrism's special and small words aren't modelled."""
    s = " ".join(s.replace("_", " ").strip("/ -").split())
    return re.sub(r"(^|[\s/(-])(\w)", lambda m: m.group(1) + m.group(2).upper(), s)


_ids = itertools.count(1)


def tempdir(case):
    """A temporary folder removed when the test ends."""
    d = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
    case.addCleanup(d.cleanup)
    return d.name


def label(name, src="image", uncertainty=20, label_id=None):
    return {"LabelID": label_id, "LabelSrc": src, "Uncertainty": uncertainty, "Label": {"Name": name}}


def photo(uid, labels=(), caption="", caption_src="", title="Title", title_src="", quality=3, file_hash=None,
          **details):
    """details: Subject, SubjectSrc, Notes, NotesSrc, Keywords, KeywordsSrc, Copyright, Artist, License and their Src."""
    pid = next(_ids)
    d = {k: "" for f in DETAILS for k in (f, f + "Src")}
    d.update(details, PhotoID=pid)
    return {"ID": pid, "UID": uid, "Title": title, "TitleSrc": title_src, "Caption": caption, "CaptionSrc": caption_src,
            "Quality": quality, "Details": d, "Labels": [copy.deepcopy(l) for l in labels],
            "Files": [{"Hash": file_hash or uid + "-hash", "Primary": True}]}


def row(uid, type="image", added="2026-01-02T03:04:05Z", hash=None, taken="2025-07-01T12:00:00Z", taken_src="meta",
        path="folder", name=None, files=None, hidden=False, place="Millbrook, Northland", place_src="meta"):
    """One search result row, as /api/v1/photos?merged=true returns it."""
    files = files if files is not None else [{"UID": uid + "-f", "Hash": hash or uid + "-hash", "FileType": "jpg",
                                              "MediaType": "image", "Primary": True}]
    return {"UID": uid, "Type": type, "CreatedAt": added, "Hash": hash or uid + "-hash", "TakenAtLocal": taken,
            "TakenSrc": taken_src, "PlaceSrc": place_src, "PlaceLabel": place, "PlaceCity": "Millbrook",
            "Path": path, "Name": name or uid + ".jpg", "Files": files, "Quality": 3, "_hidden": hidden}


def video_file(uid, seconds=20, size=10_000_000, file_hash=None):
    return {"UID": uid + "-v", "Hash": file_hash or uid + "-vhash", "FileType": "mp4", "MediaType": "video",
            "Duration": int(seconds * 1e9), "Size": size}


class FakePhotoPrism:
    unlink_on_save = False   # True: a save drops the links whose word is gone, as a rescan does; the API's never does

    def __init__(self, photos=(), rows=()):
        self.photos, self.rows, self.label_ids, self.made = {}, list(rows), {}, {}   # made: {id: label} by POST
        self.calls = []           # (method, path, body) of every write, fetch and download
        self.searches = []        # the params of every search
        self.failures = []        # [method, path prefix, exception, times, after]
        self.no_thumbs = set()    # UIDs whose thumbnails are the placeholder icon (raws PhotoPrism didn't convert)
        self.add(*photos)

    def add(self, *photos):
        """Stores copies, so a test's own dict keeps the state it had."""
        for p in photos:
            p = copy.deepcopy(p)
            for l in p["Labels"]:
                l["LabelID"] = l["LabelID"] or self._label_id(l["Label"]["Name"])
                l["Label"].setdefault("Slug", slug(l["Label"]["Name"]))
                l["Label"].setdefault("CustomSlug", l["Label"]["Slug"])
            self.photos[p["UID"]] = p

    def fail(self, method, path, exc, times=1, after=False):
        """The next `times` calls to exactly this path (or under it, if it ends in '/') raise exc."""
        self.failures.append([method, path, exc, times, after])

    def drop(self, method, path, times=1):
        """The next `times` calls to this path answer 200 without storing anything."""
        self.failures.append([method, path, None, times, False])

    def _failing(self, method, path, after=False):
        """Raises the failure planned for this call; True for a planned drop()."""
        for f in self.failures:
            hit = path.startswith(f[1]) if f[1].endswith("/") else path == f[1]
            if f[0] == method and hit and f[3] > 0 and f[4] == after:
                f[3] -= 1
                if f[2] is not None:
                    raise f[2]
                return True
        return False

    def _label_id(self, name):
        return self.label_ids.setdefault(name.lower(), 1000 + len(self.label_ids))

    def _library(self):
        """{id: label} of every label: made by a POST, on a photo, or only named in label_ids (its name title-cased)."""
        labs = {lid: {"ID": lid, "Name": title(n), "Slug": slug(n), "CustomSlug": slug(n)}
                for n, lid in self.label_ids.items()}
        for p in self.photos.values():
            for l in p["Labels"]:
                lab = l["Label"]
                key = lab.get("Slug") or slug(lab["Name"])
                labs[l["LabelID"]] = {"ID": l["LabelID"], "Name": lab["Name"], "Slug": key,
                                      "CustomSlug": lab.get("CustomSlug") or key}
        return labs | copy.deepcopy(self.made)

    def _first_or_create(self, name):
        """The label a POST of this name lands on (FirstOrCreateLabel), made if new."""
        name, labs = title(name), sorted(self._library().values(), key=lambda l: l["ID"])
        same = lambda lab: lab["Name"].lower() == name.lower()
        by_slug = lambda key: next((l for l in labs if key in (l["CustomSlug"], l["Slug"])), None)
        key = slug(name)
        for lab in labs:
            if lab["Name"] == name:
                return lab
        hit = by_slug(key)
        if hit and (same(hit) or hit["Slug"] == key and hit["CustomSlug"] != key):
            return hit
        for attempt in itertools.count():   # only when another label has the slug
            if not hit or same(hit):
                break
            seed = name if attempt == 0 else f"{name}#{attempt}"
            key = f"{slug(name)}-{hashlib.sha256(seed.encode()).hexdigest()[:8]}"
            hit = by_slug(key)
        lid = self.label_ids[name.lower()] = 1000 + len(self.label_ids)
        self.made[lid] = {"ID": lid, "Name": name, "Slug": key, "CustomSlug": key}
        return self.made[lid]

    def labels(self, page=1000):
        self._failing("GET", "/api/v1/labels")
        on = {l["LabelID"] for p in self.photos.values() for l in p["Labels"] if l["Uncertainty"] < 100}
        return [lab for lid, lab in sorted(self._library().items()) if lid in on]

    def token(self, renew=False):
        return "token"

    # reads
    def photo(self, uid):
        self._failing("GET", f"/api/v1/photos/{uid}")
        if uid not in self.photos:
            raise ApiError(404, "GET", f"/api/v1/photos/{uid}", b'{"error":"Photo not found"}')
        return copy.deepcopy(self.photos[uid])

    def view(self, uid, hidden=False):
        self._failing("GET", "/api/v1/photos/view")
        if uid not in self.photos or (self.photos[uid]["Quality"] == -1) != bool(hidden):
            return None   # the default listing leaves hidden photos out; hidden=true shows only them
        return {"Thumbs": {f"fit_{s}": {"src": f"/api/v1/t/{uid}-hash/preview-token/fit_{s}"} for s in (720, 1280)},
                "DownloadUrl": f"/api/v1/dl/{uid}-hash?t=download-token"}

    def fetch(self, path, limit=None):
        self._failing("GET", path)
        self.calls.append(("FETCH", path, None))
        if any(path.startswith(f"/api/v1/t/{uid}-hash/") for uid in self.no_thumbs):
            return b'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24"></svg>', {}
        return b"\xff\xd8 jpeg " + path.encode(), {}

    thumb = PhotoPrism.thumb   # the real one, over the fake view() and fetch()

    def download_to(self, path, dest):
        self._failing("GET", path)
        self.calls.append(("DOWNLOAD", path, None))
        with open(dest, "wb") as fh:
            fh.write(b"video bytes")
        return dest

    def search(self, count, offset, merged=None, order=None, hidden=None, **flags):
        self.searches.append({"count": count, "offset": offset, "order": order, "hidden": hidden, **flags})
        self._failing("GET", "/api/v1/photos")
        rows = [r for r in self.rows if r["_hidden"] == (hidden == "true")]
        if order == "added":
            rows = sorted(rows, key=lambda r: r["CreatedAt"], reverse=True)
        return [{k: v for k, v in r.items() if k != "_hidden"} for r in rows[offset:offset + count]], {}

    # writes
    def call(self, method, path, params=None, body=None, raw=False, limit=None):
        self.calls.append((method, path, copy.deepcopy(body)))
        m = re.fullmatch(r"/api/v1/photos/(\w+)(/label(?:/(\d+))?)?", path)
        assert m, path
        uid, is_label, label_id = m.group(1), m.group(2), m.group(3)
        if self._failing(method, path):   # drop(): 200 without storing
            return copy.deepcopy(self.photos[uid]), {}
        if uid not in self.photos:
            raise ApiError(404, method, path, b'{"error":"Photo not found"}')
        p = self.photos[uid]
        if method == "POST" and is_label and not label_id:
            self._add_label(p, body)
        elif method == "DELETE" and label_id:
            self._remove_label(p, int(label_id), path)
        elif method == "PUT" and label_id:
            l = self._find(p, int(label_id), path)
            l["Uncertainty"] = body["Uncertainty"]
            if body["Uncertainty"] == 0:
                l["LabelSrc"] = "manual"
        elif method == "PUT" and not is_label:
            self._save_form(p, body)
        else:
            raise AssertionError(f"unexpected {method} {path}")
        self._failing(method, path, after=True)
        return copy.deepcopy(p), {}

    def _find(self, p, label_id, path):
        for l in p["Labels"]:
            if l["LabelID"] == label_id:
                return l
        raise ApiError(404, "DELETE", path, b'{"error":"Label not found"}')

    def _add_label(self, p, body):
        lab = self._first_or_create(body["Name"])
        for l in p["Labels"]:
            if l["LabelID"] == lab["ID"]:
                if l["Uncertainty"] > body["Uncertainty"]:
                    l.update(Uncertainty=body["Uncertainty"], LabelSrc="manual")
                return
        p["Labels"].append(label(lab["Name"], "manual", body["Uncertainty"], lab["ID"]))
        p["Labels"][-1]["Label"].update(Slug=lab["Slug"], CustomSlug=lab["CustomSlug"])

    def _remove_label(self, p, label_id, path):
        l = self._find(p, label_id, path)
        if l["LabelSrc"] in ("manual", "batch"):
            if l["Uncertainty"] < 100:
                p["Labels"].remove(l)
        else:
            l.update(Uncertainty=100, LabelSrc="manual")
        name = l["Label"]["Name"].lower()
        p["Details"]["Keywords"] = ", ".join(sorted({w for w in words(p["Details"]["Keywords"]) if w not in name}))

    def _save_form(self, p, body):
        for k in ("Caption", "CaptionSrc", "Title", "TitleSrc"):
            if k in body:
                p[k] = body[k]
        d = body.get("Details") or {}
        if d.get("PhotoID") == p["ID"]:
            for k in (k for f in DETAILS for k in (f, f + "Src")):
                p["Details"][k] = d.get(k, "")
            p["Details"]["Keywords"] = ", ".join(sorted(set(words(p["Details"]["Keywords"]))))
        for src, unc, text in (("caption", 15, p["Caption"]), ("subject", 20, p["Details"]["Subject"]),
                               ("keyword", 25, p["Details"]["Keywords"])):
            found = set(words(text))   # nothing is unlinked: Photo.Save puts back the stale links UpdateLabels deleted
            if self.unlink_on_save:
                p["Labels"] = [l for l in p["Labels"] if l["LabelSrc"] != src or l["Label"]["Name"].lower() in found]
            on_photo = {l["Label"]["Name"].lower() for l in p["Labels"]}
            for w in sorted(found & set(self.label_ids) - on_photo):
                p["Labels"].append(label(w.title(), src, unc, self.label_ids[w]))
