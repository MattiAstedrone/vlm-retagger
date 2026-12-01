"""The write rules: plan(photo, answer) turns a photo as PhotoPrism returns it and the model's answer into a list of
intended writes, each with its reason. Pure: no I/O. The pipeline's apply stage executes the list; the dry run and the
gold set only show it. Rules D8, D18-D27: docs/spec.md.

Actions (op):
  add_label      POST a label the photo doesn't have (stored as manual)
  confirm_label  POST a label the photo has at a higher uncertainty (it becomes manual)
  retire_label   remove a label the final set doesn't contain: a built-in one (src image or onnx) or one of ours
  merge_label    set a duplicate of a label the model names to uncertainty 100, once that label holds it (D43)
  set            PUT a text field: Caption, Subject, Notes, Copyright or Keywords, with its source tag
  keep           a field or label left as it is, and why
  map_label      how a model label was renamed, or which parent it added
  drop_label     a model label left out, and why
  note           what PhotoPrism itself will do on save"""
import hashlib, os, re, unicodedata
from .ppapi import ROOT

# PhotoPrism's source priorities (internal/entity/src.go); "" is auto. A wrong value moves the overwrite guard.
PRIORITY = {"": 1, "auto": 1, "default": 1, "estimate": 2, "file": 2, "modified": 3, "name": 4, "yaml": 8, "oidc": 8,
            "ldap": 8, "location": 8, "marker": 8, "image": 8, "pigo": 8, "onnx": 12, "ollama": 16, "openai": 16,
            "title": 16, "caption": 16, "subject": 16, "keyword": 16, "meta": 16, "xmp": 32, "batch": 64,
            "vision": 64, "manual": 64, "admin": 128}
OURS = "vision"                # D25: a lower tag lets a rescan of the files put their text back over ours
GUARD = PRIORITY["meta"]       # sources below this are overwritten; raising it to 64 would overwrite file metadata
RETIRE = {"image", "onnx"}     # the built-in classifier's label sources: adding one retires labels people rely on
NEVER = {"portrait", "landscape"}   # D26: never written, so PhotoPrism's synonyms for them must not map to them
FILE_SOURCES = {"meta", "xmp"}      # the D18/D20/D24 exceptions apply only to these: anything else is a person's text
MAX_UNCERTAINTY = 10           # D23: a higher limit writes labels that were wrong one time in five
CONFIG = os.path.join(ROOT, "config")
PP_RULES = os.path.join(CONFIG, "photoprism-rules.yml")   # fetched at setup by classifier.fetch_rules (D38)
ADJECTIVES = set("""white black red blue green yellow gray grey brown pink orange purple golden silver dark pale bright
    small large big tiny huge little young old elderly adult wooden plastic metal metallic patterned striped floral fluffy
    bare weathered painted indoor outdoor colorful colourful empty modern vintage typical""".split())
NO_SINGULAR = {"glasses", "clothes", "jeans", "leggings", "trousers", "scissors", "stairs", "binoculars", "fireworks",
               "news", "series", "species", "christmas", "physics", "lens", "bus", "gas", "grass", "moss", "cactus"}
# plurals the -s rule gets wrong ("leaves" would become "Leave"); a plural of 5+ letters also ends a compound
# ("bookshelves"), a shorter one only stands alone (not "abdomen", "specimen")
IRREGULAR = {"leaves": "leaf", "shelves": "shelf", "knives": "knife", "wolves": "wolf", "halves": "half",
             "calves": "calf", "loaves": "loaf", "scarves": "scarf", "hooves": "hoof", "thieves": "thief",
             "wives": "wife", "women": "woman", "children": "child", "teeth": "tooth", "geese": "goose",
             "men": "man", "feet": "foot", "mice": "mouse"}
CONTROL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
COPYRIGHT = re.compile(r"^(\(c\)|©|copyright\b)[^\n]{0,80}$", re.I)   # one line only: a longer text is a real caption
WORD = re.compile(r"(?:[^\W_]|[-'])+")   # PhotoPrism's txt.Words: letters, digits, hyphens and apostrophes
DUPLICATE = re.compile(r"(.+)-[0-9a-f]{8}")   # uniqueLabelSlug: the taken slug, '-' and 8 hex digits of a SHA-256
DUPLICATE_PREFIX = 71   # txt.ClipSlug (80) less the suffix: a longer slug is clipped to this before it


def keyword_words(s):
    """The words PhotoPrism keeps in Keywords (txt.Words): lower case, '-' and "'" trimmed, without numbers and single
    Latin letters. 'Lakeside 2010' -> ['lakeside']."""
    out = []
    for w in WORD.findall((s or "").lower()):
        w = w.strip("-'")
        if not w or (w[0].isdigit() and w[-1].isdigit()) or (len(w) == 1 and "a" <= w <= "z"):
            continue
        out.append(w)
    return out


def slug(s):
    """PhotoPrism's label slug (txt.Slug): ASCII letters and digits, lower case, other runs as '-'. 'Fire_Truck' and
    'fire truck' -> 'fire-truck'."""
    s = unicodedata.normalize("NFKD", s or "").encode("ascii", "ignore").decode().lower()
    return re.sub(r"[^a-z0-9]+", "-", s).strip("-")


def label_name(l):
    return (l.get("Label") or {}).get("Name") or ""


def duplicate_of(l):
    """The slug of the label a photo label duplicates, else None. PhotoPrism makes a second label when a name differs
    from an existing label's only in spaces, hyphens or accents (Go-Kart beside Go Kart), under the slug they share plus
    '-' and 8 hex digits (D43). A label renamed since (its custom slug changed) isn't one."""
    lab = l.get("Label") or {}
    key, own = slug(lab.get("Name")), lab.get("Slug") or ""
    m = DUPLICATE.fullmatch(own)
    if not m or own == key or lab.get("CustomSlug") not in (None, "", own):
        return None
    return key if m.group(1) in (key, key[:DUPLICATE_PREFIX].rstrip("-")) else None


def label_keys(l):
    """The keys a photo label answers to: its name, its slug and its custom slug (kept when a person renames it). A
    duplicate answers only to its own slug, so that its name's slug finds the label it duplicates (D43)."""
    lab = l.get("Label") or {}
    name = None if duplicate_of(l) else slug(lab.get("Name"))
    return {k for k in (name, lab.get("Slug"), lab.get("CustomSlug")) if k}


def version():
    """A 10-character hash of this file and the three config files: it changes with any rule or vocabulary edit."""
    h = hashlib.sha256()
    for p in (__file__, os.path.join(CONFIG, "vocabulary.txt"), pp_rules(), os.path.join(CONFIG, "junk-captions.txt")):
        with open(p, "rb") as f:
            h.update(f.read())
    return h.hexdigest()[:10]


def pp_rules():
    """PP_RULES, or SystemExit naming the command that fetches it."""
    if not os.path.exists(PP_RULES):
        raise SystemExit(f"{PP_RULES} is missing: python -m classifier.fetch_rules fetches it")
    return PP_RULES


def load_junk(path=os.path.join(CONFIG, "junk-captions.txt")):
    """The junk captions, lower case."""
    with open(path, encoding="utf-8") as f:
        return {l.strip().lower() for l in f if l.strip() and not l.lstrip().startswith("#")}


def title(s):
    """Capitalises the first letter of each word, leaving the rest as it is."""
    return " ".join(w[:1].upper() + w[1:] for w in s.split(" "))


class Vocabulary:
    """Label names from config/vocabulary.txt, then PhotoPrism's names (PP_RULES, or SystemExit if it is missing) for
    terms ours doesn't know. normalize() gives a model label its canonical name; with_parents() the broad labels it
    implies."""

    def __init__(self, ours=os.path.join(CONFIG, "vocabulary.txt"), pp=None):
        self.names, self.parents, self.drop, self.pp = {}, {}, set(), {}
        with open(ours, encoding="utf-8") as f:
            for line in f:
                line = line.split("#", 1)[0].strip()
                if not line:
                    continue
                head, _, parents = line.partition(">")
                name, _, syns = head.partition("=")
                name = name.strip()
                syns = [s.strip().lower() for s in syns.split(",") if s.strip()]
                if name == "-":
                    self.drop.update(syns)
                    continue
                self.names.setdefault(name.lower(), name)
                for s in syns:
                    self.names.setdefault(s, name)
                self.parents[name] = [p.strip() for p in parents.split(",") if p.strip()]
                for p in self.parents[name]:
                    self.names.setdefault(p.lower(), p)
        self._load_photoprism(pp or pp_rules())

    def _load_photoprism(self, path):
        rules, key = {}, None
        with open(path, encoding="utf-8") as f:
            for line in f:
                s = line.rstrip("\n")
                if not s.strip() or s.lstrip().startswith(("#", "-")):
                    continue
                if not s.startswith(" ") and s.endswith(":"):
                    key = s[:-1].strip().strip("'\"").lower()
                    rules[key] = {}
                elif ":" in s and key:
                    k, v = s.strip().split(":", 1)
                    rules[key][k.strip()] = v.strip().strip("'\"").lower()

        def resolve(k, depth=0):
            r = rules.get(k, {})
            if "see" in r and depth < 10:
                return resolve(r["see"], depth + 1)
            return None if k == "ignore" or r.get("priority", "0").startswith("-") else r.get("label", k)
        for k in rules:
            name = resolve(k)
            if not name or name == "ignore" or name in self.drop or name in NEVER:
                continue   # the term passes through as its own label ("suit", not Portrait)
            self.pp[k] = self.names.get(name, title(name))   # our canonical name wins ("alligator" -> Crocodile)

    def lookup(self, s):
        return self.names.get(s) or self.pp.get(s)

    def normalize(self, raw):
        """(label name, how it was mapped) or (None, why it was dropped). Tries the name as given, without leading
        adjectives, then singular (IRREGULAR first); unknown nouns of up to 3 words pass through as new labels."""
        s = re.sub(r"\s+", " ", re.sub(r"[^\w\s'&-]|_", " ", str(raw or "").lower())).strip()
        if not s:
            return None, "empty"
        if s in self.drop:
            return None, "on the drop list"
        words = s.split(" ")
        while len(words) > 1 and words[0] in ADJECTIVES:
            words = words[1:]
        stripped = " ".join(words)
        candidates = [(s, "synonym"), (stripped, "adjective removed")]
        for c, how in list(candidates):
            *head, last = c.split(" ")
            if head and head[-1] == "of":   # the noun after "of" stays plural ("Chest Of Drawers", "Coat Of Arms")
                continue
            plural = next((p for p in IRREGULAR if last == p or (len(p) >= 5 and last.endswith(p))), None)
            if plural:
                candidates.append((c[:-len(plural)] + IRREGULAR[plural], how + ", singular"))
            elif last.endswith("s") and last not in NO_SINGULAR and not last.endswith(("ss", "us", "is")):
                stem = c[:-3] + "y" if last.endswith("ies") else c[:-2] if last.endswith(("ches", "shes", "xes")) else c[:-1]
                candidates.append((stem, how + ", singular"))
        for c, how in candidates:
            if c in self.drop:
                return None, "on the drop list"
            if name := self.lookup(c):
                return name, ("" if name.lower() == s else how)
        if re.search(r"\d", s):
            return None, "contains digits (text belongs in the caption)"
        best = candidates[-1][0] if len(candidates) > 2 else stripped
        if len(best.split(" ")) > 3:
            return None, "longer than 3 words (a description, not a label)"
        if not slug(best):   # PhotoPrism matches labels by slug: one without would fail every apply
            return None, "no letters PhotoPrism can make a slug of"
        return title(best), ("new label" + (", " + candidates[-1][1] if best != s else ""))

    def with_parents(self, name, seen=None):
        """The parents of a canonical name, transitively, nearest first."""
        seen = seen or []
        for p in self.parents.get(name, []):
            if p not in seen:
                seen.append(p)
                self.with_parents(p, seen)
        return seen


def uncertainty(confidence):
    """PhotoPrism's uncertainty (0-99) for a model confidence (0-1); 50 when the confidence isn't a number."""
    try:
        return max(0, min(99, round(100 - 100 * float(confidence))))   # NaN and inf raise here
    except (TypeError, ValueError, OverflowError):
        return 50


def text_action(field, old, old_src, new, junk):
    """A set or keep action for one text field. Overwrites only empty text, sources ranked below file metadata, our own
    earlier text, and the file values D18, D20 and D24 name."""
    old, new, src = (old or "").strip(), (new or "").strip(), old_src or ""
    keep = lambda why, shown_src=src: {"op": "keep", "field": field, "old": old, "old_src": shown_src, "why": why}
    s = lambda why, shown=old: {"op": "set", "field": field, "value": new, "src": OURS, "old": shown, "old_src": src,
                                "why": why}
    if not new:
        return keep("the model gave nothing")
    if not old and PRIORITY.get(src, 0) >= PRIORITY["manual"]:
        return keep("emptied by a person")
    if not old:
        return s("empty")
    if src in FILE_SOURCES:
        if COPYRIGHT.match(old):
            return s("a copyright line, moved to Copyright (D20)")
        if field == "Subject":
            return s("the file's Subject is a tag, moved to Keywords (D24)") | {"to_keywords": True}
        if field == "Caption" and old.lower() in junk:
            return s("camera junk (D18)")
        if CONTROL.search(old):
            return s("binary garbage from the file", CONTROL.sub("?", old))
    if field == "Caption" and src == "":
        return keep("people-name caption built from faces (D19)", "auto")
    if src == OURS:
        return keep("already written") if old == new else s("our own earlier text; a newer run replaces it")
    if src in PRIORITY and PRIORITY[src] < GUARD:
        return s(f"source {src or 'auto'} ranks below file metadata")
    return keep(f"source {src!r} is a file value, a person's edit or unknown")


def plan(photo, answer, junk, vocab, ours=None):
    """The intended writes for one photo. ours: {slug: uncertainty} of the labels this tool owns on the photo, as its
    last writes left them. Such a label is ours to retire or revive only while it still has that uncertainty; one that
    is gone or changed was handled by a person, and stays as they left it. A duplicate of a label the model names
    (duplicate_of) is merged into it, whoever wrote it: the label is written at the lower of the two uncertainties,
    then the duplicate goes to 100 (D43)."""
    acts, current, proposed, weak, ours, twins = [], {}, {}, set(), ours or {}, {}
    for l in photo.get("Labels") or []:
        for k in label_keys(l):
            current.setdefault(k, l)
        if (k := duplicate_of(l)) and l.get("Uncertainty", 100) < 100:
            twins.setdefault(k, []).append(l)
    for l in answer.get("labels") or []:
        name, how = vocab.normalize(l.get("name"))
        if name is None:
            acts.append({"op": "drop_label", "name": l.get("name"), "why": how})
            continue
        unc = uncertainty(l.get("confidence"))
        if unc > MAX_UNCERTAINTY:
            acts.append({"op": "drop_label", "name": l.get("name"), "why": f"uncertainty {unc} is above {MAX_UNCERTAINTY} (D23)"})
            weak.add(slug(name))
            continue
        if how:
            acts.append({"op": "map_label", "name": l.get("name"), "to": name, "why": how})
        for n in [name] + vocab.with_parents(name):
            key = slug(n)
            if key not in proposed:
                proposed[key] = (n, unc)
                if n != name:
                    acts.append({"op": "map_label", "name": name, "to": n, "why": "parent"})
            elif unc < proposed[key][1]:
                proposed[key] = (n, unc)
    mine = lambda key, l: l is not None and ours.get(key) == l.get("Uncertainty")
    for key, (name, unc) in proposed.items():
        have, twin = current.get(key), twins.get(key, [])
        unc = min([unc] + [l["Uncertainty"] for l in twin])   # the merge must not leave the label less sure
        if have is None and key in ours and not any(mine(key, l) for l in twin):
            acts.append({"op": "keep", "field": "label " + name, "why": "removed by a person after an earlier run"})
            twin = []   # merging them would remove the label the person left
        elif have is None:
            acts.append({"op": "add_label", "name": name, "uncertainty": unc})
        elif have.get("Uncertainty", 100) >= 100 and not mine(key, have):
            acts.append({"op": "keep", "field": "label " + name,
                         "why": "removed earlier (uncertainty 100), by a person or the classifier"})
            twin = []
        elif have.get("Uncertainty", 100) > unc:
            acts.append({"op": "confirm_label", "name": name, "uncertainty": unc,
                         "was": f"{have.get('LabelSrc') or 'auto'} {have.get('Uncertainty')}"})
        else:
            acts.append({"op": "keep", "field": "label " + name,
                         "why": f"already {have.get('LabelSrc')} at uncertainty {have.get('Uncertainty')}, "
                                f"the model is no surer ({unc})"})
        for l in twin:   # after the label's own write, so a failure between them leaves both
            acts.append({"op": "merge_label", "name": label_name(l), "id": l.get("LabelID"), "src": l.get("LabelSrc"),
                         "uncertainty": l.get("Uncertainty"), "into": name})
    retired = []   # built-in labels only: retiring one of ours keeps its row and its keywords
    for l in photo.get("Labels") or []:
        keys, name = label_keys(l) | {duplicate_of(l)} - {None}, label_name(l)   # a duplicate is its label's (D43)
        own = any(mine(k, l) for k in keys) and l.get("LabelSrc") == "manual"
        if keys & set(proposed) or l.get("Uncertainty", 100) >= 100 or not (l.get("LabelSrc") in RETIRE or own):
            continue
        if not proposed:   # nothing would replace it: an empty answer must not strip a photo
            acts.append({"op": "keep", "field": "label " + name, "why": "no new label to replace it"})
        elif keys & weak:
            acts.append({"op": "keep", "field": "label " + name,
                         "why": f"the model names it too, though above uncertainty {MAX_UNCERTAINTY}"})
        else:
            acts.append({"op": "retire_label", "name": name, "id": l.get("LabelID"), "src": l.get("LabelSrc"),
                         "uncertainty": l.get("Uncertainty")} | ({"why": "an earlier run's label"} if own else {}))
            if not own:
                retired.append(name)
    d = photo.get("Details") or {}
    texts = [("Caption", photo.get("Caption"), photo.get("CaptionSrc")), ("Subject", d.get("Subject"), d.get("SubjectSrc")),
             ("Notes", d.get("Notes"), d.get("NotesSrc"))]
    for field, old, src in texts:
        acts.append(text_action(field, old, src, answer.get(field.lower()), junk))
        if acts[-1].get("to_keywords"):
            have = [w.strip() for w in (d.get("Keywords") or "").split(",") if w.strip()]
            add = [w for w in dict.fromkeys(keyword_words(old)) if w not in have]
            if add:   # apply merges "words" into the keywords as they are after its label writes
                acts.append({"op": "set", "field": "Keywords", "value": ", ".join(have + add),
                             "words": list(dict.fromkeys(keyword_words(old))),
                             "src": d.get("KeywordsSrc") or "", "old": d.get("Keywords") or "",
                             "old_src": d.get("KeywordsSrc") or "",
                             "why": f"adds the file's Subject \"{old.strip()}\" as keywords (D24)"})
    line = next((o.strip() for _, o, src in texts if src in FILE_SOURCES and COPYRIGHT.match((o or "").strip())), None)
    if line and (d.get("Copyright") or "").strip():
        acts.append({"op": "keep", "field": "Copyright", "old": d["Copyright"], "old_src": d.get("CopyrightSrc") or "",
                     "why": "already set"})
    elif line:
        acts.append({"op": "set", "field": "Copyright", "value": line, "src": OURS, "old": "",
                     "old_src": d.get("CopyrightSrc") or "", "why": "the copyright line from the caption or notes (D20)"})
    if (photo.get("TitleSrc") or "") == "":
        acts.append({"op": "note", "text": f"auto title \"{photo.get('Title')}\" is regenerated from the new labels"})
    kw = [w.strip().lower() for w in (d.get("Keywords") or "").split(",") if w.strip()]
    gone = sorted({w for n in retired if n for w in kw if w in n.lower()})
    if gone:
        acts.append({"op": "note", "text": "retiring a label also removes the keywords its name contains: " + ", ".join(gone)})
    return acts
