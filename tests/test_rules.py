"""The write rules and the label vocabulary, with the decisions they encode."""
import contextlib, hashlib, io, os, shutil, unittest
from unittest import mock
from classifier import fetch_rules, rules
from tests.fakes import label, photo, tempdir

JUNK = rules.load_junk()
VOCAB = rules.Vocabulary()


def answer(*names_conf, **texts):
    return {"labels": [{"name": n, "confidence": c} for n, c in names_conf], "caption": texts.get("caption", ""),
            "subject": texts.get("subject", ""), "notes": texts.get("notes", "")}


def twin(name, key, src="manual", uncertainty=2, label_id=None):
    """A photo label with this slug and custom slug: a duplicate when the slug is another's plus a hash."""
    l = label(name, src, uncertainty, label_id)
    l["Label"].update(Slug=key, CustomSlug=key)
    return l


def ops(acts, op):
    return [a for a in acts if a["op"] == op]


def by_field(acts, field):
    return [a for a in acts if a.get("field") == field]


class VocabularyTest(unittest.TestCase):
    def small(self, text, pp=""):
        d = tempdir(self)
        for name, content in (("v.txt", text), ("pp.yml", pp)):
            with open(os.path.join(d, name), "w", encoding="utf-8") as f:
                f.write(content)
        return rules.Vocabulary(os.path.join(d, "v.txt"), os.path.join(d, "pp.yml"))

    def test_the_default_vocabulary_reads_pp_rules(self):
        self.assertEqual([VOCAB.normalize(t)[0] for t in ("tiger cat", "caiman", "lighthouse", "kimono", "snorkel")],
                         ["Cat", "Crocodile", "Lighthouse", "Kimono", "Snorkel"])   # see chains; ours names; skips

    def test_file_format(self):
        v = self.small("# comment\n- = thing, stuff, indoor\nJet = jet plane > Aircraft\nAircraft > Vehicle\n"
                       "People = portrait\nCrocodile = alligator\n",
                       "plane:\n  label: airplane\nkitten:\n  see: cat\ncat:\n  label: cat\nignored:\n  priority: -1\n"
                       "suit:\n  label: portrait\nfountain:\n  label: indoor\ngator:\n  label: alligator\n")
        self.assertEqual(v.normalize("jet plane"), ("Jet", "synonym"))
        self.assertEqual(v.with_parents("Jet"), ["Aircraft", "Vehicle"])
        self.assertEqual(v.normalize("stuff"), (None, "on the drop list"))
        self.assertEqual(v.normalize("plane")[0], "Airplane")      # PhotoPrism's names
        self.assertEqual(v.normalize("kitten")[0], "Cat")          # 'see:' is followed
        self.assertEqual(v.normalize("ignored"), ("Ignored", "new label"))   # negative priority: not a rule
        self.assertEqual(v.normalize("suit")[0], "Suit")           # D26: not Portrait, not People
        self.assertEqual(v.normalize("fountain")[0], "Fountain")   # not a dropped name
        self.assertEqual(v.normalize("gator")[0], "Crocodile")     # our canonical name wins

    def test_no_photoprism_term_leads_to_a_name_we_never_write(self):
        bad = {k: v for k, v in VOCAB.pp.items() if v.lower() in rules.NEVER | VOCAB.drop}
        self.assertEqual(bad, {})

    def test_clean_up(self):
        self.assertEqual(VOCAB.normalize("White Seagulls")[0], "Gull")    # adjective, plural, synonym
        self.assertEqual(VOCAB.normalize("puppies")[0], "Dog")
        self.assertEqual(VOCAB.normalize("glasses"), ("Glasses", "new label"))   # no false singular
        self.assertEqual(VOCAB.normalize("launch pad"), ("Launch Pad", "new label"))
        self.assertIsNone(VOCAB.normalize("registration AB-123")[0])
        self.assertIsNone(VOCAB.normalize("people smiling at the camera")[0])
        self.assertEqual(VOCAB.normalize("  "), (None, "empty"))
        self.assertIsNone(VOCAB.normalize(42)[0])   # a number in place of a name doesn't crash

    def test_irregular_plurals(self):
        self.assertEqual([VOCAB.normalize(t)[0] for t in ("leaves", "green leaves", "fallen leaves", "bookshelves",
                                                          "men", "women", "teeth")],
                         ["Leaf", "Leaf", "Fallen Leaf", "Bookshelf", "Man", "Woman", "Tooth"])
        self.assertEqual([VOCAB.normalize(t)[0] for t in ("abdomen", "specimen", "gloves", "waves", "chives")],
                         ["Abdomen", "Specimen", "Glove", "Wave", "Chive"])   # the -s rule is right for these
        self.assertEqual([VOCAB.normalize(t)[0] for t in ("chest of drawers", "group of children", "coat of arms")],
                         ["Chest Of Drawers", "Group Of Children", "Coat Of Arms"])   # the noun after "of" stays

    def test_photoprism_renames_only_where_always_true(self):   # D41
        v = self.small("Pot\nLaptop > Computer\n", "pot:\n  label: plant\nlaptop:\n  label: computer\n"
                                                    "kitten:\n  see: cat\ncat:\n  label: cat\n")
        self.assertEqual((v.normalize("pots")[0], v.with_parents("Pot")), ("Pot", []))   # a pot isn't always a plant
        self.assertEqual((v.normalize("laptop")[0], v.with_parents("Laptop")), ("Laptop", ["Computer"]))
        self.assertEqual(v.normalize("kitten")[0], "Cat")   # words this file doesn't name still follow PhotoPrism
        self.assertEqual([VOCAB.normalize(t)[0] for t in ("swing", "stove", "stone walls")], ["Swing", "Stove", "Stone Wall"])
        self.assertEqual(VOCAB.with_parents("Stone Wall"), ["Wall"])

    def test_one_name_for_a_sport(self):
        self.assertEqual({VOCAB.normalize(t)[0] for t in ("snowkiter", "snowkite", "snowkiting")}, {"Snowkiting"})
        self.assertEqual(VOCAB.with_parents("Snowkiting"), ["Kite"])   # a kite sport always has a kite

    def test_decisions(self):
        self.assertEqual(VOCAB.normalize("portrait")[0], "People")         # D26
        self.assertEqual(VOCAB.normalize("family portrait")[0], "Family")
        self.assertIsNone(VOCAB.normalize("landscape")[0])
        self.assertEqual(VOCAB.with_parents("Tree"), [])                   # a tree isn't a nature photo
        self.assertEqual(VOCAB.with_parents("Forest"), ["Nature"])
        self.assertEqual(VOCAB.with_parents("Wing"), [])                   # a gull has wings too
        self.assertEqual(VOCAB.with_parents("Airplane Wing"), ["Aircraft"])
        self.assertEqual(VOCAB.with_parents("Crocodile"), ["Reptile", "Animal"])

    def test_uncertainty(self):
        self.assertEqual([rules.uncertainty(c) for c in (1, 0.97, 0.9, 0, -1, "x", None, float("inf"), float("nan"))],
                         [0, 3, 10, 99, 99, 50, 50, 50, 50])

    def test_keyword_words_follow_photoprism(self):
        self.assertEqual(rules.keyword_words("Lakeside 2010"), ["lakeside"])   # numbers go
        self.assertEqual(rules.keyword_words("school_concert, Jean-Luc's, a, 3rd, -x-"),
                         ["school", "concert", "jean-luc's", "3rd"])   # a single letter goes too

    def test_version_changes_with_the_config(self):
        self.assertRegex(rules.version(), r"^[0-9a-f]{10}$")
        d = tempdir(self)
        for name in ("vocabulary.txt", "junk-captions.txt"):
            shutil.copy(os.path.join(rules.CONFIG, name), d)
        shutil.copy(rules.PP_RULES, os.path.join(d, "pp.yml"))
        with mock.patch.object(rules, "CONFIG", d), mock.patch.object(rules, "PP_RULES", os.path.join(d, "pp.yml")):
            seen = [rules.version()]
            for name in ("junk-captions.txt", "pp.yml"):
                with open(os.path.join(d, name), "a", encoding="utf-8") as f:
                    f.write("new junk\n")
                seen.append(rules.version())
        self.assertEqual(len(set(seen)), 3)

    def test_without_photoprism_rules_it_names_their_fetch(self):
        with mock.patch.object(rules, "PP_RULES", os.path.join(tempdir(self), "missing.yml")):
            for call in (rules.version, rules.Vocabulary):
                with self.assertRaisesRegex(SystemExit, "python -m classifier.fetch_rules"):
                    call()


class TextTest(unittest.TestCase):
    def act(self, field, old, src, new="New text."):
        return rules.text_action(field, old, src, new, JUNK)

    def test_writes_are_tagged_vision(self):
        a = self.act("Caption", "", "")
        self.assertEqual((a["op"], a["src"], a["why"]), ("set", "vision", "empty"))

    def test_file_values_named_by_the_decisions_are_replaced(self):
        self.assertIn("D18", self.act("Caption", "SDR", "meta")["why"])
        self.assertIn("D20", self.act("Notes", "(c) Example Owner", "meta")["why"])
        self.assertIn("D20", self.act("Caption", "© 2009 Someone", "xmp")["why"])
        a = self.act("Subject", "Lakeside 2010", "xmp")
        self.assertTrue(a.get("to_keywords") and "D24" in a["why"])
        a = self.act("Notes", "bin\x00ary", "meta")
        self.assertEqual((a["op"], a["old"]), ("set", "bin?ary"))

    def test_low_sources_and_our_own_text_are_replaced(self):
        self.assertIn("ranks below", self.act("Notes", "something", "estimate")["why"])
        self.assertIn("ranks below", self.act("Subject", "something", "")["why"])   # D19 is for captions only
        self.assertIn("newer run", self.act("Notes", "Our old text.", "vision")["why"])

    def test_kept(self):
        self.assertIn("D19", self.act("Caption", "Ann, Ben & Cid", "")["why"])
        self.assertEqual(self.act("Notes", "Typed by hand.", "manual")["op"], "keep")
        self.assertEqual(self.act("Caption", "(c) Typed by hand", "manual")["op"], "keep")   # exceptions: files only
        self.assertEqual(self.act("Caption", "sdr", "batch")["op"], "keep")
        self.assertEqual(self.act("Caption", "A real file caption.", "meta")["op"], "keep")
        self.assertEqual(self.act("Notes", "From some new source.", "newsource")["op"], "keep")   # unknown: kept
        self.assertEqual(self.act("Caption", "Same.", "vision", "Same.")["why"], "already written")
        self.assertEqual(self.act("Caption", "", "", "  ")["why"], "the model gave nothing")
        self.assertEqual(self.act("Notes", "", "manual")["why"], "emptied by a person")
        self.assertEqual(self.act("Caption", "(c) Example Owner\nA second line.", "meta")["op"], "keep")


class PlanTest(unittest.TestCase):
    def plan(self, p, a, **kw):
        return rules.plan(p, a, JUNK, VOCAB, **kw)

    def test_labels_are_mapped_and_parents_added_at_the_lowest_uncertainty(self):
        acts = self.plan(photo("u"), answer(("seagull", 0.97), ("bird", 0.92)))
        self.assertEqual([(a["name"], a["uncertainty"]) for a in ops(acts, "add_label")],
                         [("Gull", 3), ("Bird", 3), ("Animal", 3)])

    def test_uncertainty_10_is_written_and_11_is_not(self):   # D23
        acts = self.plan(photo("u"), answer(("dog", 0.9), ("cat", 0.89)))
        self.assertEqual([a["name"] for a in ops(acts, "add_label")], ["Dog", "Animal"])
        self.assertIn("above 10", ops(acts, "drop_label")[0]["why"])

    def test_a_weak_label_protects_a_matching_built_in_label(self):
        p = photo("u", labels=[label("Boat", "image", 30), label("Car", "image", 30)])
        acts = self.plan(p, answer(("boat", 0.6), ("dog", 0.95)))
        self.assertEqual([a["name"] for a in ops(acts, "retire_label")], ["Car"])
        self.assertTrue(any(a.get("field") == "label Boat" for a in ops(acts, "keep")))

    def test_confirm_and_keep_existing_labels(self):
        p = photo("u", labels=[label("Dog", "image", 40), label("Cat", "manual", 0)])
        acts = self.plan(p, answer(("dog", 0.95), ("cat", 0.95)))
        self.assertEqual([a["name"] for a in ops(acts, "confirm_label")], ["Dog"])
        self.assertTrue(any(a.get("field") == "label Cat" for a in ops(acts, "keep")))

    def test_a_removed_label_stays_removed_unless_we_removed_it(self):
        p = photo("u", labels=[label("Dog", "manual", 100)])
        dog = answer(("dog", 0.95))
        self.assertEqual(ops(self.plan(p, dog), "confirm_label"), [])
        self.assertEqual([a["name"] for a in ops(self.plan(p, dog, ours={"dog": 100}), "confirm_label")], ["Dog"])
        self.assertEqual(ops(self.plan(p, dog, ours={"dog": 5}), "confirm_label"), [])   # a person removed ours

    def test_a_label_of_ours_a_person_deleted_isnt_added_again(self):
        acts = self.plan(photo("u"), answer(("dog", 0.95)), ours={"dog": 5})
        self.assertNotIn("Dog", [a["name"] for a in ops(acts, "add_label")])
        self.assertIn("removed by a person", " ".join(a["why"] for a in ops(acts, "keep")))

    def test_labels_match_by_slug_so_a_renamed_label_is_the_same(self):
        renamed = label("Koira", "manual", 3)
        renamed["Label"].update(Slug="dog", CustomSlug="koira")
        acts = self.plan(photo("u", labels=[renamed]), answer(("dog", 0.95)))
        self.assertEqual(ops(acts, "add_label")[:1], [{"op": "add_label", "name": "Animal", "uncertainty": 5}])
        self.assertEqual(VOCAB.normalize("fire_truck")[0], "Fire Truck")

    def test_retire_only_built_in_labels_and_ours(self):
        p = photo("u", labels=[label("Portrait", "image", 10), label("Outdoor", "onnx", 20),
                               label("Beach", "location", 20), label("Mine", "manual", 5), label("Theirs", "manual", 5),
                               label("Old", "image", 100), label("Pier", "manual", 5)])
        acts = self.plan(p, answer(("dog", 0.95)), ours={"pier": 5, "mine": 5, "theirs": 0})
        retired = {a["name"]: a.get("why") for a in ops(acts, "retire_label")}
        self.assertEqual(retired, {"Portrait": None, "Outdoor": None, "Mine": "an earlier run's label",
                                   "Pier": "an earlier run's label"})   # Theirs changed since ours: a person's now

    def test_an_answer_without_usable_labels_retires_nothing(self):
        p = photo("u", labels=[label("Portrait", "image", 10)])
        for a in (answer(), answer(("boat", 0.5)), answer(("registration AB-123", 0.99))):
            self.assertEqual(ops(self.plan(p, a), "retire_label"), [])

    def test_file_subject_moves_to_keywords(self):   # D24
        p = photo("u", Subject="Lakeside 2010 trip", SubjectSrc="meta", Keywords="sea, trip")
        kw = by_field(self.plan(p, answer(subject="A beach")), "Keywords")[0]
        self.assertEqual((kw["value"], kw["words"], kw["src"]), ("sea, trip, lakeside", ["lakeside", "trip"], ""))

    def test_copyright_line_from_a_file_moves_to_copyright_unless_set(self):   # D20
        p = photo("u", caption="(c) Example Owner", caption_src="meta")
        a = answer(caption="A dog.")
        c = by_field(self.plan(p, a), "Copyright")[0]
        self.assertEqual((c["op"], c["value"], c["src"]), ("set", "(c) Example Owner", "vision"))
        p["Details"].update(Copyright="Someone", CopyrightSrc="meta")
        self.assertEqual(by_field(self.plan(p, a), "Copyright")[0]["op"], "keep")
        p = photo("u", caption="(c) Typed", caption_src="manual")
        self.assertEqual(by_field(self.plan(p, a), "Copyright"), [])

    def test_a_duplicate_is_known_by_its_suffixed_slug(self):   # D43
        self.assertEqual(rules.duplicate_of(twin("Go-Kart", "go-kart-15223d5b")), "go-kart")
        self.assertIsNone(rules.duplicate_of(twin("Go Kart", "go-kart")))
        self.assertIsNone(rules.duplicate_of(twin("Model 1a2b3c4d", "model-1a2b3c4d")))   # its own name's slug
        renamed = twin("Kart", "go-kart-15223d5b")
        renamed["Label"]["CustomSlug"] = "kart"
        self.assertIsNone(rules.duplicate_of(renamed))
        long = "Very " * 20 + "Long-Name"   # PhotoPrism clips the slug before the suffix
        key = rules.slug(long)
        self.assertEqual(rules.duplicate_of(twin(long, key[:71].rstrip("-") + "-0a1b2c3d")), key)

    def test_a_duplicate_is_merged_into_the_label_the_model_names(self):   # D43
        p = photo("u", labels=[twin("Go-Kart", "go-kart-15223d5b", label_id=2), label("Go Kart", "caption", 15)])
        acts = [a for a in self.plan(p, answer(("go-kart", 0.97))) if a["op"] in ("confirm_label", "merge_label")]
        self.assertEqual([(a["op"], a["name"], a["uncertainty"]) for a in acts],
                         [("confirm_label", "Go-kart", 2), ("merge_label", "Go-Kart", 2)])   # the lower uncertainty
        self.assertEqual((acts[1]["id"], acts[1]["into"]), (2, "Go-kart"))

    def test_a_duplicate_alone_is_merged_whoever_wrote_it(self):   # D43
        p = photo("u", labels=[twin("Go-Kart", "go-kart-15223d5b", uncertainty=5)])
        for ours in ({"go-kart": 5}, {}):
            acts = self.plan(p, answer(("go-kart", 0.97)), ours=ours)
            self.assertEqual([(a["op"], a["name"], a["uncertainty"]) for a in acts
                              if a["op"] in ("add_label", "merge_label") and "kart" in a["name"].lower()],
                             [("add_label", "Go-kart", 3), ("merge_label", "Go-Kart", 5)])

    def test_a_duplicate_the_model_doesnt_name_is_retired_only_if_ours(self):   # D43
        p = photo("u", labels=[twin("Go-Kart", "go-kart-15223d5b")])
        self.assertEqual([a["name"] for a in ops(self.plan(p, answer(("dog", 0.95)), ours={"go-kart": 2}),
                                                 "retire_label")], ["Go-Kart"])
        acts = self.plan(p, answer(("dog", 0.95)))
        self.assertEqual(ops(acts, "retire_label") + ops(acts, "merge_label"), [])

    def test_a_removed_label_keeps_its_duplicates(self):   # D43
        p = photo("u", labels=[twin("Go-Kart", "go-kart-15223d5b"), label("Go Kart", "manual", 100)])
        acts = self.plan(p, answer(("go-kart", 0.97)))
        self.assertEqual(ops(acts, "confirm_label") + ops(acts, "merge_label"), [])
        p = photo("u", labels=[twin("Go-Kart", "go-kart-15223d5b")])   # ours at 5 once: a person removed it
        acts = self.plan(p, answer(("go-kart", 0.97)), ours={"go-kart": 5})
        self.assertEqual([a["name"] for a in ops(acts, "add_label") + ops(acts, "merge_label")], ["Vehicle"])

    def test_notes_about_title_and_keywords(self):
        p = photo("u", labels=[label("Hummingbird", "image", 20)], Keywords="bird, hummingbird, sea")
        texts = [a["text"] for a in ops(self.plan(p, answer(("helicopter", 0.95))), "note")]
        self.assertTrue(any("auto title" in t for t in texts))
        self.assertIn("contains: bird, hummingbird", " ".join(texts))


if __name__ == "__main__":
    unittest.main()


class FetchRulesTest(unittest.TestCase):
    BODY = b"tabby:\n  label: cat\n"

    def fetch(self, body, path):
        with mock.patch.object(fetch_rules, "SHA256", hashlib.sha256(self.BODY).hexdigest()), \
             mock.patch.object(fetch_rules.urllib.request, "urlopen",
                               return_value=contextlib.nullcontext(io.BytesIO(body))) as get:
            return fetch_rules.fetch(path), get.call_count

    def test_only_the_pinned_file_is_written(self):
        path = os.path.join(tempdir(self), "pp.yml")
        with self.assertRaisesRegex(SystemExit, "SHA-256"):
            self.fetch(b"something else", path)
        self.assertEqual(os.listdir(os.path.dirname(path)), [])   # nothing written, not even the .part
        self.assertEqual(self.fetch(self.BODY, path), ("fetched", 1))
        self.assertEqual(self.fetch(self.BODY, path), ("already there", 0))
        with open(path, "rb") as f:
            self.assertEqual(f.read(), self.BODY)

    def test_a_different_file_there_is_left_alone(self):
        path = os.path.join(tempdir(self), "pp.yml")
        with open(path, "wb") as f:
            f.write(b"edited")
        with self.assertRaisesRegex(SystemExit, "move it away"):
            self.fetch(self.BODY, path)
        with open(path, "rb") as f:
            self.assertEqual(f.read(), b"edited")
