"""The model request: one call per item returns labels, caption, subject and notes as JSON (SCHEMA). request() builds
the text and images, context_for() the line about when and where the photo was taken, tidy() reads confidences the
model wrote as strings, check() validates an answer. PROMPT_VERSION is stored with every answer: change it with any change to the text or the schema."""
import base64, math

MONTHS = "January February March April May June July August September October November December".split()

PROMPT_VERSION = "p3-2026-10-27"
RULES = (
    "Return JSON only: {\"labels\": [{\"name\": string, \"confidence\": number 0-1}], \"caption\": string, "
    "\"subject\": string, \"notes\": string}.\n"
    "- labels: 3-8, most important first. Each label is a short common noun of one or two words, singular, naming a "
    "thing, animal, kind of person, kind of place or activity (for example 'helicopter', 'gull', 'child', 'couch', "
    "'birthday party'). Use the most specific common name you are sure of ('fighter jet', not 'aircraft'). No colours, "
    "adjectives, brand names, numbers or quoted text in labels: put those details in the caption or notes.\n"
    "- caption: 1-3 plain sentences that name the main things visible and any clearly readable text, so the photo can "
    "be found by searching for them.\n"
    "- subject: a short phrase naming the main subject, at most 8 words.\n"
    "- notes: 2-4 sentences of further visible detail: objects, setting, season, activity.\n"
    "Only state what you can see. Do not guess names, places or species unless the image shows them clearly or "
    "they are written in it; if unsure, say what kind of thing it is instead. Only quote text you can read clearly.")
PHOTO = "Describe this photo for a family photo library. " + RULES
VIDEO = ("These are {n} frames, in order, from one video ({times}). Describe the video (what is shown and what happens) "
         "for a family photo library. ")   # RULES goes after format(): its JSON braces would break format()
SCHEMA = {"type": "object", "properties": {
    "labels": {"type": "array", "items": {"type": "object", "properties": {
        "name": {"type": "string"}, "confidence": {"type": "number"}}, "required": ["name", "confidence"]}},
    "caption": {"type": "string"}, "subject": {"type": "string"}, "notes": {"type": "string"}},
    "required": ["labels", "caption", "subject", "notes"]}


def check(answer):
    """'' if the answer has the schema's shape and types, else what is wrong. An answer that fails here is never stored
    as valid, so the rules never see one."""
    if not isinstance(answer, dict):
        return "not a JSON object"
    for k in ("caption", "subject", "notes"):
        if not isinstance(answer.get(k), str):
            return f"{k} is not a string"
    labels = answer.get("labels")
    if not isinstance(labels, list):
        return "labels is not a list"
    for l in labels:
        if not (isinstance(l, dict) and isinstance(l.get("name"), str) and isinstance(l.get("confidence"), (int, float))
                and not isinstance(l.get("confidence"), bool) and math.isfinite(l["confidence"])):
            return "a label without a string name and a finite confidence"
    return ""


def tidy(answer):
    """The answer with each label confidence written as a number in a string ("0.8") made that number, in place;
    anything else stays as it is for check(). Returns the answer."""
    labels = answer.get("labels") if isinstance(answer, dict) else None
    for l in labels if isinstance(labels, list) else []:
        if isinstance(l, dict) and isinstance(l.get("confidence"), str):
            try:
                l["confidence"] = float(l["confidence"])
            except ValueError:   # "high" stays a string, and check() rejects the answer
                pass
    return answer


def mmss(sec):
    return f"{int(sec) // 60}:{int(sec) % 60:02d}"


def context_for(rec):
    """The context line for a listing record (classifier/inventory.py), or '' without either part: the month taken,
    unless the date is only an estimate or before 1990 (scans), and the place from GPS, or the estimated city."""
    parts, t = [], rec.get("taken") or ""
    if rec.get("takenSrc") not in ("", "estimate") and t[:4].isdigit() and int(t[:4]) >= 1990:
        parts.append(f"taken {MONTHS[int(t[5:7]) - 1]} {t[:4]}")
    place = {"meta": rec.get("place"), "estimate": rec.get("city")}.get(rec.get("placeSrc"))
    if place:
        parts.append("in " + place)
    if not parts:
        return ""
    return (f"Context from the file's metadata: {' '.join(parts)}. Use it only to help identify what you see (species, "
            "landmarks, local objects, season); do not restate the date or place, and do not let it override what is "
            "visible.\n")


def request(jpegs, context="", frame_times=None):
    """(text, base64 images) for one item: one JPEG for a photo, several frames for a video."""
    if len(jpegs) > 1:
        times = ", ".join(f"frame {i + 1} at {mmss(t)}" for i, t in enumerate(frame_times))
        text = VIDEO.format(n=len(jpegs), times=times) + RULES
    else:
        text = PHOTO
    return context + text, [base64.b64encode(j).decode() for j in jpegs]
