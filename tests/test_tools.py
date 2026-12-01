"""Helpers of the evaluation tools (dry run, gold set) that the reports and the review page rely on."""
import os, unittest
from types import SimpleNamespace
from unittest import mock
from classifier import dryrun, gold, rules
from tests.fakes import tempdir


class GoldTest(unittest.TestCase):
    def test_model_labels_marks_the_models_own_and_parents(self):
        answer = {"labels": [{"name": "seagull", "confidence": 0.97}], "caption": "", "subject": "", "notes": ""}
        acts = rules.plan({"Labels": []}, answer, rules.load_junk(), rules.Vocabulary())
        self.assertEqual(gold.model_labels(acts, answer, rules.Vocabulary()),
                         [{"name": "Gull", "own": True}, {"name": "Bird", "own": False},
                          {"name": "Animal", "own": False}])

    def test_review_page_serves_only_jpegs_under_media(self):
        d = tempdir(self)
        media = os.path.join(d, "media")
        os.makedirs(media)
        for name in ("a.jpg", "a.txt"):
            open(os.path.join(media, name), "wb").close()
        open(os.path.join(d, "secret.jpg"), "wb").close()
        with mock.patch.object(gold, "OUT", d), mock.patch.object(gold, "MEDIA", media):
            self.assertEqual(gold.media_file("/media/a.jpg"), os.path.join(media, "a.jpg"))
            for bad in ("/media/a.txt", "/media/../secret.jpg", "/secret.jpg", "/media/missing.jpg",
                        "/media/..%2fsecret.jpg"):
                self.assertIsNone(gold.media_file(bad), bad)


    def test_review_server_refuses_other_hosts_and_origins(self):
        ok = f"127.0.0.1:{gold.PORT}"
        for headers, allowed in (({"Host": ok}, True), ({"Host": f"localhost:{gold.PORT}", "Origin": f"http://{ok}"}, True),
                                 ({"Host": "evil.example"}, False), ({"Host": ok, "Origin": "https://evil.example"}, False)):
            self.assertEqual(gold.Review.allowed(SimpleNamespace(headers=headers)), allowed, headers)

    def test_saves_must_have_the_review_shape(self):
        good = {"uid": "u", "labels": {"gull": "ok", "boat": "vague"}, "better": "1280", "missing": "pier",
                "comment": "", "reviewed": True,   # as the page builds it
                "text": {"720": {"caption": "wrong", "invented": True}, "1280": {}}}
        self.assertTrue(gold.valid_review(good))
        for bad in (good | {"better": "<script>"}, good | {"labels": {"x": "<b>"}}, good | {"reviewed": "yes"},
                    good | {"labels": []}, good | {"comment": "x" * 6000}, [], good | {"text": {"720": {"caption": 1}}},
                    good | {"text": {"x": {}}}, good | {"text": {"720": {"invented": "yes"}}}):
            self.assertFalse(gold.valid_review(bad), bad)


class DryRunTest(unittest.TestCase):
    def test_short_context(self):
        line = ("Context from the file's metadata: taken July 2022 in Millbrook. Use it only to help identify what "
                "you see")
        self.assertEqual(dryrun.short_context(line), "taken July 2022 in Millbrook")
        self.assertEqual(dryrun.short_context(None), "")

    def test_report_escapes_values_from_photoprism(self):
        a = {"op": "set", "field": "Keywords", "src": "<img src=x>", "value": "v", "old": "", "why": "w"}
        self.assertNotIn("<img", dryrun.act_html(a))


if __name__ == "__main__":
    unittest.main()
