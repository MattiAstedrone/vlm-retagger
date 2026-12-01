"""Label ownership and undo across several runs, person edits and failures (review round 3's scenarios)."""
import unittest
from classifier import pipeline, rules, writes
from classifier.ppapi import ApiError
from tests.fakes import label, photo, row
from tests.test_pipeline import ANSWER, PipelineCase, gull_photo

PIER_ONLY = dict(ANSWER, labels=[{"name": "pier", "confidence": 0.95}])


def shown(pp, uid="g1"):
    """The labels the photo shows (below 100), with source and uncertainty."""
    return {l["Label"]["Name"]: (l["LabelSrc"], l["Uncertainty"]) for l in pp.photos[uid]["Labels"]
            if l["Uncertainty"] < 100}


class Base(PipelineCase):
    def setup_photo(self, p=None, answer=ANSWER):
        self.listed(row("g1"), photos=[p or gull_photo()])
        self.answered("g1", answer)

    def owned(self):
        from classifier import store
        import contextlib
        with contextlib.closing(store.connect(self.db_path)) as db:
            return pipeline.owned(db, "g1")


class UndoThenReapply(Base):
    """owned(): undos are replayed after ALL writes, so an undo that ran before a later write wipes that write's ownership."""

    def test_a_person_deleted_label_is_re_added(self):
        self.setup_photo()
        self.cli("apply")                               # run 2: adds Gull 3
        self.cli("undo", "--uid", "g1", "--write")                 # run 3: Gull deleted
        self.cli("apply", "--reapply", "--uid", "g1")   # run 4: Gull added again (ours)
        self.assertEqual(shown(self.pp)["Gull"], ("manual", 3))
        p = self.pp.photos["g1"]
        p["Labels"] = [l for l in p["Labels"] if l["Label"]["Name"] != "Gull"]   # a person deletes Gull
        self.pp.calls.clear()
        self.cli("apply", "--reapply", "--uid", "g1")   # run 5
        self.assertNotIn("Gull", shown(self.pp), "the label a person deleted was re-added")

    def test_a_reconfirmed_builtin_label_can_never_be_retired(self):
        self.setup_photo()
        self.cli("apply")                               # Bird image 30 -> manual 3
        self.cli("undo", "--uid", "g1", "--write")                 # Bird manual 30 (ours: D8)
        self.cli("apply", "--reapply", "--uid", "g1")   # Bird manual 3 again
        self.answered("g1", PIER_ONLY)
        self.cli("apply", "--uid", "g1")
        self.assertNotIn("Bird", shown(self.pp), "D8: Bird can still be retired")


class ConfirmedPersonLabel(Base):
    """owned(): 'key in ours' is always true for the undone confirm itself (step 1 replayed it)."""

    def test_a_persons_label_becomes_ours_after_undo_and_is_retired(self):
        p = gull_photo()
        p["Labels"].append(label("Gull", "manual", 40))            # a person's label, not ours
        self.setup_photo(p)
        self.cli("apply")                               # confirm Gull 40 -> 3
        self.cli("undo", "--uid", "g1", "--write")                 # Gull manual 40 again
        self.answered("g1", PIER_ONLY)
        self.cli("apply", "--reapply", "--uid", "g1")
        self.assertEqual(shown(self.pp)["Gull"], ("manual", 40), "a person's label was retired")


class LeftAloneUndo(Base):
    """owned(): a step undo LEFT ALONE (label gone) is replayed as if it had reverted the write."""

    def test_a_label_deleted_before_the_undo_is_re_added(self):
        self.setup_photo()
        self.cli("apply")
        p = self.pp.photos["g1"]
        p["Labels"] = [l for l in p["Labels"] if l["Label"]["Name"] != "Gull"]   # a person deletes Gull
        out = self.cli("undo", "--uid", "g1", "--write")
        self.assertIn("label Gull is gone", out)
        self.cli("apply", "--reapply", "--uid", "g1")
        # PhotoPrism itself links it again from our caption's words; we must not add it as ours
        self.assertNotEqual(shown(self.pp).get("Gull"), ("manual", 3), "we re-added the label a person deleted")


class FailedButLanded(Base):
    """A write that landed but ended 'failed' is never ours: D8 can't retire the built-in label it confirmed."""

    def test_builtin_confirmed_by_a_failed_write_is_never_retired(self):
        self.setup_photo(answer=dict(ANSWER, labels=[{"name": "bird", "confidence": 0.97}]))
        self.pp.fail("POST", "/api/v1/photos/g1/label", ApiError(500, "POST", "/x"), times=6, after=True)
        self.cli("apply")                               # the confirm landed, answers 500
        self.assertEqual(shown(self.pp)["Bird"], ("manual", 3))
        self.cli("apply")                               # redone: Bird kept "already manual at 3"
        self.answered("g1", PIER_ONLY)
        self.cli("apply")
        self.assertNotIn("Bird", shown(self.pp), "D8: Bird can still be retired")


class RepostFailure(Base):
    """cmd_undo: the re-POST of vanished labels is outside the try, and its keywords row is already undone."""

    def test_a_failed_repost_is_tried_again_by_the_next_undo(self):
        self.pp.unlink_on_save = True   # the run's save unlinks Lakeside, as a rescan does
        self.pp.label_ids["lakeside"] = 990
        p = gull_photo()
        p["Labels"].append(label("Lakeside", "subject", 20, 990))
        self.setup_photo(p)
        self.cli("apply")
        self.pp.fail("POST", "/api/v1/photos/g1/label", ApiError(503, "POST", "/x"), times=6)
        self.assertIn("FAILED", self.cli("undo", "--uid", "g1", "--write"))
        self.cli("undo", "--uid", "g1", "--write")
        self.assertIn("Lakeside", {n for n, (s, u) in shown(self.pp).items() if u < 100},
                      "Lakeside, shown before the run, is lost")


class PartialUndoStripsKeywords(Base):
    """cmd_undo: when the run's keywords row is already undone (earlier partial undo), kw_ok = all([]) = True, so a
    label DELETE strips keywords and nothing puts them back."""

    def test_rerun_of_a_failed_delete_loses_a_keyword(self):
        p = gull_photo()
        p["Details"]["Keywords"] = "bird, pier, portrait, sea"
        self.setup_photo(p)
        self.cli("apply")
        pier = self.pp.label_ids["pier"]
        self.pp.fail("DELETE", f"/api/v1/photos/g1/label/{pier}", ApiError(503, "DELETE", "/x"), times=6)
        out = self.cli("undo", "--uid", "g1", "--write")
        self.assertIn("FAILED", out)
        self.cli("undo", "--uid", "g1", "--write")
        self.assertIn("pier", self.pp.photos["g1"]["Details"]["Keywords"], "the file's keyword 'pier' is lost")


class TwoStepRemoval(Base):
    """undo_step: PUT 0 landed, DELETE failed -> next undo sees 'changed since' and leaves a manual-0 label."""

    def test_linked_label_left_as_manual_0(self):
        self.pp.label_ids.setdefault("wood", 999)
        self.setup_photo(answer=dict(ANSWER, caption="A gull on wood."))
        self.cli("apply")
        self.assertEqual(shown(self.pp)["Wood"], ("caption", 15))
        self.pp.fail("DELETE", "/api/v1/photos/g1/label/999", ApiError(503, "DELETE", "/x"), times=6)
        self.cli("undo", "--uid", "g1", "--write")
        out = self.cli("undo", "--uid", "g1", "--write")
        self.assertNotIn("Wood", shown(self.pp), "Wood stays as a person-confirmed (manual 0) label")


class RepostAcrossRuns(Base):
    """cmd_undo: the vanished-label re-POST compares the OLDEST run's labels with those shown at the start of the
    whole undo, so a label a person deleted between two runs comes back."""

    def test_person_deleted_label_between_runs_comes_back(self):
        p = gull_photo()
        p["Labels"].append(label("Dog", "manual", 0))
        self.setup_photo(p, answer=dict(ANSWER, labels=[{"name": "pier", "confidence": 0.95}]))
        self.cli("apply")                                 # run A: Dog untouched (a person's label)
        q = self.pp.photos["g1"]
        q["Labels"] = [l for l in q["Labels"] if l["Label"]["Name"] != "Dog"]   # a person deletes Dog
        self.answered("g1", dict(ANSWER, labels=[{"name": "pier", "confidence": 0.95},
                                                 {"name": "dog", "confidence": 0.95}]))
        self.cli("apply")                                 # run B: model re-adds Dog (not ours: add)
        self.cli("undo", "--uid", "g1", "--write")                   # undo both runs
        self.assertNotIn("Dog", shown(self.pp), "the Dog label the person deleted is back")


class EmptySlug(Base):
    """rules.slug('') for non-Latin or punctuation-only names: add_label can never find the label it posted."""

    def test_apply_fails_every_run(self):
        self.setup_photo(answer=dict(ANSWER, labels=[{"name": "\u5bff\u53f8", "confidence": 0.97}] + ANSWER["labels"]))
        for _ in range(2):
            self.cli("apply")
        self.assertIsNone(self.photo_row("g1")["apply_error"], "the photo fails every run")


if __name__ == "__main__":
    unittest.main()
