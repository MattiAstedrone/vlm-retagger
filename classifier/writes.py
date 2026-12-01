"""Writes to PhotoPrism and the undo log (the API behaviour relied on is in classifier/AGENTS.md).

write_photo() executes one photo's planned actions: labels, then retirements, then one PUT for the text fields. Every
write is logged in the store's writes table before it is sent, retried while PhotoPrism is busy, and checked against
PhotoPrism's answer. undo_step() turns one logged write into the calls that revert it and a check of the result, or
into the reason it can't."""
import http.client, json, time
from . import rules, store
from .ppapi import ApiError

DETAILS = ("Keywords", "Notes", "Subject", "Artist", "Copyright", "License")   # a field missing here is blanked by every text PUT
LABEL_OPS = ("add_label", "confirm_label", "retire_label", "merge_label")   # one missing here is never settled


class Gone(Exception):
    """The photo was deleted or archived since it was listed."""


class NotStored(Exception):
    """PhotoPrism answered 200 without storing the value."""


class NotMerged(Exception):
    """A duplicate label can't be merged (D43): no label list to spell the label it duplicates by, that label neither on
    the photo nor in the list, or not on the photo at the duplicate's uncertainty or below."""


def retry(fn, what, tries=6):
    """fn(), retried after 2, 4, 8, 16 and 32 s on 5xx, 429, network errors and NotStored; other errors raise at once.
    Only for calls that end in the same state when repeated."""
    for attempt in range(tries):
        try:
            return fn()
        except (ApiError, OSError, http.client.HTTPException, NotStored) as e:
            if attempt == tries - 1 or (isinstance(e, ApiError) and e.status < 500 and e.status != 429):
                raise
            print(f"    {what}: {e}; again in {2 << attempt} s", flush=True)
            time.sleep(2 << attempt)


def get_photo(pp, uid):
    """The photo's details; Gone if it was deleted (404) or archived (DeletedAt set). SystemExit if PhotoPrism leaves
    out the Details: a text PUT built from that would blank them."""
    try:
        p = retry(lambda: pp.photo(uid), "read " + uid)
    except ApiError as e:
        if e.status == 404:
            raise Gone(uid) from None
        raise
    if p.get("DeletedAt"):
        raise Gone(uid)
    if not (p.get("Details") or {}).get("PhotoID"):
        raise SystemExit(f"PhotoPrism answered {uid} without its Details: the client needs full access to photos")
    return p


def find_label(photo, name=None, label_id=None):
    """The photo's label with this LabelID, else the one whose slug or custom slug is name's slug, else the one whose
    name has that slug, else None."""
    labels = photo.get("Labels") or []
    for l in labels:
        if label_id and l.get("LabelID") == label_id:
            return l
    key = rules.slug(name)
    if not key:
        return None
    # slugs first: a second label PhotoPrism made under another spelling has a suffixed slug, not this one (D42)
    for l in labels:
        if key in ((l.get("Label") or {}).get("Slug"), (l.get("Label") or {}).get("CustomSlug")):
            return l
    return next((l for l in labels if key in rules.label_keys(l)), None)


class Spellings:
    """The names PhotoPrism already has for label slugs (D42). PhotoPrism finds a posted label by its name, so a name
    that differs from an existing label's in spaces or hyphens makes a second label beside it.
    source() returns PhotoPrism's labels (PhotoPrism.labels) and is read on the first lookup; without a source, or
    when PhotoPrism refuses it (403), every name is its own, after one printed warning."""

    def __init__(self, source=None):
        self.source, self.names, self.read = source, None, False

    def __call__(self, name):
        """The name PhotoPrism has for this name's slug, else name. Other errors of the source raise, and the next
        lookup reads it again."""
        self.listed()
        return self.names.get(rules.slug(name), name)

    def knows(self, name):
        """True if PhotoPrism's list has a label with this name's slug (one on a photo below uncertainty 100)."""
        return self.listed() and rules.slug(name) in self.names

    def listed(self):
        """True if PhotoPrism's label list was read (on this first call, if need be)."""
        if self.names is None:
            labels = []
            if self.source:
                try:
                    labels, self.read = retry(self.source, "label list"), True
                except ApiError as e:
                    if e.status != 403:
                        raise
                    print("    PhotoPrism refused the label list (the read client's scope needs labels: see README): "
                          "new labels go in under the vocabulary's spelling", flush=True)
            self.names = {}
            for key in ("Slug", "CustomSlug"):   # the slug a label was made under wins over one it was renamed to
                for lab in labels:
                    if lab.get(key) and lab.get("Name"):
                        self.names.setdefault(lab[key], lab["Name"])
        return self.read


def field_value(photo, field):
    """(value, source) of a text field as PhotoPrism has it now."""
    if field == "Caption":
        return photo.get("Caption") or "", photo.get("CaptionSrc") or ""
    d = photo.get("Details") or {}
    return d.get(field) or "", d.get(field + "Src") or ""


def text_body(photo, changes):
    """The PUT body for {field: (value, source)}. Details go whole, with PhotoID: PhotoPrism ignores a Details object
    without its PhotoID, and blanks every Details field a body leaves out."""
    changes, body = dict(changes), {}
    if "Caption" in changes:
        body["Caption"], body["CaptionSrc"] = changes.pop("Caption")
    if changes:
        d = photo.get("Details") or {}
        body["Details"] = {k: d.get(k) or "" for f in DETAILS for k in (f, f + "Src")}
        body["Details"]["PhotoID"] = d.get("PhotoID")
        for field, (value, src) in changes.items():
            body["Details"].update({field: value, field + "Src": src})
    return body


def stored(photo, field, value, src):
    """True if the photo holds the value as PhotoPrism stores it (Keywords as its word set)."""
    have, have_src = field_value(photo, field)
    if field == "Keywords":
        return have_src == src and set(rules.keyword_words(have)) == set(rules.keyword_words(value))
    return (have.strip(), have_src) == (value.strip(), src)


class Log:
    """The undo log for one photo in one run: a row per write, 'pending' before it is sent, then 'done' or 'failed'."""

    def __init__(self, db, run, uid, answer_id, version):
        self.db, self.base, self.labels = db, (run, uid, answer_id, version), []

    def __call__(self, op, field=None, label=None, label_id=None, old=None, new=None, status="pending"):
        """Inserts a row; returns its id."""
        if op in LABEL_OPS:
            self.labels.append((label, label_id, new))
        return self.db.execute(
            "INSERT INTO writes(run, uid, answer_id, rules, op, field, label, label_id, old, new, status, at) "
            "VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
            self.base + (op, field, label, label_id, json.dumps(old, ensure_ascii=False),
                         json.dumps(new, ensure_ascii=False), status, store.now())).lastrowid

    def update(self, wid, **cols):
        sets = ", ".join(f"{k} = ?" for k in cols)
        self.db.execute(f"UPDATE writes SET {sets} WHERE id = ?", tuple(cols.values()) + (wid,))

    def send(self, wids, what, fn):
        """retry(fn); the rows become 'done' with the call's duration, or 'failed' with the error, which is raised."""
        t = time.time()
        try:
            result = retry(fn, what)
        except Exception as e:
            for w in wids:
                self.update(w, status="failed", error=f"{type(e).__name__}: {e}")
            raise
        for w in wids:
            self.update(w, status="done", ms=round(1000 * (time.time() - t)))
        return result

    def settle(self, photo):
        """Marks label rows done whose write landed although its answer said otherwise (the photo shows its new state),
        so the label counts as ours."""
        for wid, (label, label_id, new) in zip(self.label_rows(), self.labels):
            if (find_label(photo, label, label_id) or {}).get("Uncertainty") == new["Uncertainty"]:
                self.db.execute("UPDATE writes SET status = 'done' WHERE id = ? AND status != 'done'", (wid,))

    def label_rows(self):
        return [r[0] for r in self.db.execute(
            f"SELECT id FROM writes WHERE run = ? AND uid = ? AND op IN ({', '.join('?' * len(LABEL_OPS))}) "
            "ORDER BY id", (self.base[0], self.base[1], *LABEL_OPS))]


def label_state(l):
    return l and {"Uncertainty": l.get("Uncertainty"), "LabelSrc": l.get("LabelSrc")}


def keywords_state(photo):
    return dict(zip(("Keywords", "KeywordsSrc"), field_value(photo, "Keywords")))


def labels_shown(photo):
    """{label name: uncertainty} of the labels the photo shows (below 100)."""
    return {rules.label_name(l): l.get("Uncertainty") for l in photo.get("Labels") or [] if (l.get("Uncertainty") or 0) < 100}


def write_photo(pp, log, uid, detail, acts, spell=None):
    """Executes a photo's add, confirm, retire, merge and set actions; returns the photo afterwards. Labels go in under
    the photo's own spelling, else spell(name) (a Spellings), else their own. If a write fails, the photo is read again
    so the log holds what PhotoPrism has, and the error is raised: the next apply redoes the photo. The first row (op
    'keywords') keeps the Keywords before and after, and the labels shown before, for undo. NotMerged, before any
    write, for a merge without a label list, or into a label neither on the photo nor in the list."""
    for a in acts:   # the merge's own label would otherwise go in under the duplicate's name, onto the duplicate
        if a["op"] != "merge_label":
            continue
        if not (spell and spell.listed()):
            raise NotMerged("merging a duplicate label needs PhotoPrism's label list (the read client's scope needs "
                            "labels)")
        if not (find_label(detail, a["into"]) or spell.knows(a["into"])):
            raise NotMerged(f"{a['name']}: PhotoPrism lists no label {a['into']} to merge it into")
    kw = log("keywords", old=keywords_state(detail) | {"Labels": labels_shown(detail)}, status="done")
    current = detail
    try:
        for a in acts:
            if a["op"] in ("add_label", "confirm_label"):
                current = add_label(pp, log, uid, current, a, spell)
            elif a["op"] in ("retire_label", "merge_label"):
                current = retire_label(pp, log, uid, current, a)
        sets = [a for a in acts if a["op"] == "set"]
        if sets:
            current = put_text(pp, log, uid, sets)
    except Exception:
        current = None
        raise
    finally:
        if current is None:
            try:
                current = get_photo(pp, uid)
                log.settle(current)
            except Exception:   # unknown: undo then leaves the keywords alone
                pass
        if current is not None:
            log.update(kw, new=json.dumps(keywords_state(current), ensure_ascii=False))
    return current


def add_label(pp, log, uid, photo, a, spell=None):
    """POSTs one add or confirm action, logged under the name sent: the photo's own label's, else spell(name), else
    the action's (D42). Returns the photo after; NotStored (retried) unless the label is there at or below the
    uncertainty asked for."""
    have = find_label(photo, name=a["name"])
    name = have and rules.label_name(have) or (spell(a["name"]) if spell else a["name"])
    wid = log(a["op"], label=name, label_id=have and have.get("LabelID"), old=label_state(have),
              new={"Uncertainty": a["uncertainty"], "LabelSrc": "manual"})
    before = {l.get("LabelID") for l in photo.get("Labels") or []}

    def post():
        p = pp.call("POST", f"/api/v1/photos/{uid}/label",
                    body={"Name": name, "Uncertainty": a["uncertainty"], "Priority": 0})[0]
        # or a duplicate PhotoPrism just made, as it does when no label list gave the existing spelling
        got = find_label(p, name, have and have.get("LabelID")) or next(
            (l for l in p.get("Labels") or [] if l.get("LabelID") not in before
             and rules.duplicate_of(l) == rules.slug(name)), None)
        if not got or got.get("Uncertainty", 100) > a["uncertainty"]:
            raise NotStored(f"label {name}")
        return p, got
    p, got = log.send([wid], f"label {name}", post)
    log.update(wid, label_id=got.get("LabelID"))
    return p


def retire_label(pp, log, uid, photo, a):
    """A retire or merge action, logged under its op; returns the photo after. A retire DELETEs a built-in label
    (PhotoPrism keeps it at uncertainty 100 as manual and drops the keywords its name contains) and PUTs uncertainty
    100 on one of ours (a DELETE would remove the row undo restores). A merge PUTs 100 on the duplicate, and only while
    the photo has the label it duplicates at or below its uncertainty, else NotMerged (D43). A 404 counts as done;
    NotStored (retried) if the label stays below 100."""
    if a["op"] == "merge_label":
        into = find_label(photo, a["into"])
        if not into or into.get("Uncertainty", 100) > a["uncertainty"]:
            raise NotMerged(f"{a['name']}: the photo hasn't {a['into']} at uncertainty {a['uncertainty']} or below")
    wid = log(a["op"], label=a["name"], label_id=a["id"], old={"Uncertainty": a["uncertainty"],
              "LabelSrc": a["src"]}, new={"Uncertainty": 100})
    path = f"/api/v1/photos/{uid}/label/{a['id']}"

    def call():
        try:
            if a["src"] == "manual" or a["op"] == "merge_label":   # a DELETE would also strip the photo's keywords
                p = pp.call("PUT", path, body={"Uncertainty": 100})[0]
            else:
                p = pp.call("DELETE", path)[0]
        except ApiError as e:
            if e.status != 404:
                raise
            return get_photo(pp, uid)
        l = find_label(p, label_id=a["id"])
        if l and l.get("Uncertainty", 100) < 100:
            raise NotStored(f"retiring {a['name']}")
        return p
    return log.send([wid], f"retire {a['name']}", call)


def log_links(log, before, after):
    """Logs the labels PhotoPrism linked, unlinked or changed on a save (from caption, Subject and Keywords words)."""
    old = {l.get("LabelID"): l for l in before.get("Labels") or []}
    new = {l.get("LabelID"): l for l in after.get("Labels") or []}
    for lid in set(old) | set(new):
        if label_state(old.get(lid)) != label_state(new.get(lid)):
            l = new.get(lid) or old[lid]
            log("linked_label", label=rules.label_name(l), label_id=lid, old=label_state(old.get(lid)),
                new=label_state(new.get(lid)), status="done")


def put_text(pp, log, uid, sets):
    """One PUT of the set actions on a fresh read (Keywords: the act's words merged into them), logged with the labels
    PhotoPrism links or unlinks on save; returns the photo. NotStored (retried) if a value didn't stick."""
    fresh = get_photo(pp, uid)
    changes, wids = {}, []
    for a in sets:
        value = a["value"]
        if a["field"] == "Keywords":
            have = [w.strip() for w in field_value(fresh, "Keywords")[0].split(",") if w.strip()]
            value = ", ".join(have + [w for w in a["words"] if w not in have])
        changes[a["field"]] = (value, a["src"])
        old = field_value(fresh, a["field"])
        wids.append(log("set", field=a["field"], old={"value": old[0], "src": old[1]}, new={"value": value, "src": a["src"]}))
    body = text_body(fresh, changes)

    def put():
        p = pp.call("PUT", f"/api/v1/photos/{uid}", body=body)[0]
        missing = [f for f, (v, s) in changes.items() if not stored(p, f, v, s)]
        if missing:
            raise NotStored(", ".join(missing))
        return p
    try:
        p = log.send(wids, "text", put)
    except Exception:
        try:   # the PUT may have landed: log its links from the photo as it is
            log_links(log, fresh, get_photo(pp, uid))
        except Exception:
            pass
        raise
    log_links(log, fresh, p)
    return p


def undo_text(photo, ws):
    """undo_step for set rows of one photo together: ([one PUT] or [], {row id: (note, reverted)}, check). One PUT for
    them all, so PhotoPrism links words of the old text only: a save never unlinks, and a PUT that still carried our
    caption or Subject would link a label a person removed since. Keywords rows wait for the run's keywords row."""
    changes, notes = {}, {}
    for w in ws:
        old, new = json.loads(w["old"] or "null"), json.loads(w["new"] or "null")
        if w["field"] == "Keywords":
            notes[w["id"]] = ("keywords come back with the run's keywords row", False)
        elif field_value(photo, w["field"]) != (new["value"], new["src"]):
            notes[w["id"]] = (f"{w['field']} changed since", False)
        else:
            changes[w["field"]] = (old["value"], old["src"])
            notes[w["id"]] = (f"{w['field']} back to [{old['src'] or 'auto'}] {old['value'][:60]!r}", True)
    if not changes:
        return [], notes, None
    return ([("PUT", f"/api/v1/photos/{ws[0]['uid']}", text_body(photo, changes))], notes,
            lambda p: all(stored(p, f, v, s) for f, (v, s) in changes.items()))


def undo_step(photo, w, keywords_ok):
    """([(method, path, body)…], note, check) reverting one logged write on the photo as it is now; check(photo) tells
    whether it took. ([], why not, None) when a value changed since: that is left alone. A label gets its old
    uncertainty back, but its source stays manual."""
    old, new, uid = json.loads(w["old"] or "null"), json.loads(w["new"] or "null"), w["uid"]
    put = lambda changes: ("PUT", f"/api/v1/photos/{uid}", text_body(photo, changes))
    if w["op"] == "keywords":
        if not keywords_ok:
            return [], "keywords changed since the run", None
        if field_value(photo, "Keywords") == (old["Keywords"], old["KeywordsSrc"]):   # a PUT would also re-title
            return [], "keywords unchanged", None
        return ([put({"Keywords": (old["Keywords"], old["KeywordsSrc"])})], "keywords as before",
                lambda p: stored(p, "Keywords", old["Keywords"], old["KeywordsSrc"]))
    if w["op"] == "set":
        calls, notes, check = undo_text(photo, [w])
        return calls, notes[w["id"]][0], check
    l = find_label(photo, w["label"], w["label_id"])
    if new is None:   # unlinked by PhotoPrism: put it back
        if l is not None:
            return [], f"label {w['label']} is back already, or was removed since", None
        return ([("POST", f"/api/v1/photos/{uid}/label", {"Name": w["label"], "Uncertainty": old["Uncertainty"],
                                                          "Priority": 0})],
                f"label {w['label']} back at uncertainty {old['Uncertainty']}",
                lambda p: (find_label(p, w["label"]) or {}).get("Uncertainty", 100) <= old["Uncertainty"])
    if l is None:
        return [], f"label {w['label']} is gone", None
    if l.get("Uncertainty") != new["Uncertainty"]:
        return [], f"label {w['label']} changed since (uncertainty {l.get('Uncertainty')})", None
    path = f"/api/v1/photos/{uid}/label/{l['LabelID']}"
    if old is None:   # added (manual: the row goes) or linked (kept at 100 as manual, ours to revive)
        return ([("DELETE", path, None)], f"remove label {w['label']}",
                lambda p: (find_label(p, label_id=l["LabelID"]) or {}).get("Uncertainty", 100) >= 100)
    return ([("PUT", path, {"Uncertainty": old["Uncertainty"]})],
            f"label {w['label']} back to uncertainty {old['Uncertainty']}",
            lambda p: (find_label(p, label_id=l["LabelID"]) or {}).get("Uncertainty") == old["Uncertainty"])
