"""Edge cases from review round 3: write checks, undo of links and keywords, ownership, stages, rules, transport,
frames helpers and the review page. Each test kills a code mutation the rest of the suite let through."""
import copy, http.server, io, json, os, re, threading, unittest
from unittest import mock
from classifier import frames, gold, pipeline, ppapi, rules
from classifier.ppapi import ApiError
from tests import test_pipeline as tp
from tests.fakes import FakePhotoPrism, label, photo, row, tempdir, video_file

JUNK, VOCAB = rules.load_junk(), rules.Vocabulary()


def answer(*names_conf, caption="", subject="", notes=""):
    return {"labels": [{"name": n, "confidence": c} for n, c in names_conf], "caption": caption, "subject": subject,
            "notes": notes}


class Fake261007(FakePhotoPrism):
    """FakePhotoPrism plus what classifier/AGENTS.md states and fakes.py leaves out: PUT label {"Uncertainty": 0} makes
    the label manual. drop_if(pred) answers 200 without storing for the next call pred(method, path, body) picks."""

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.drops = []

    def drop_if(self, pred, times=1):
        self.drops.append([pred, times])

    def call(self, method, path, params=None, body=None, raw=False, limit=None):
        for d in self.drops:
            if d[1] > 0 and d[0](method, path, body):
                d[1] -= 1
                self.calls.append((method, path, copy.deepcopy(body)))
                return copy.deepcopy(self.photos[path.split("/")[4]]), {}
        r = super().call(method, path, params, body, raw, limit)
        m = re.fullmatch(r"/api/v1/photos/(\w+)/label/(\d+)", path)
        if method == "PUT" and m and body.get("Uncertainty") == 0:
            for l in self.photos[m.group(1)]["Labels"]:
                if l["LabelID"] == int(m.group(2)):
                    l["LabelSrc"] = "manual"
            return copy.deepcopy(self.photos[m.group(1)]), {}
        return r


class Case(tp.PipelineCase):
    fake = FakePhotoPrism

    def setUp(self):
        super().setUp()
        self.pp = self.fake()

    def gull(self, p=None, ans=tp.ANSWER):
        self.listed(row("g1"), photos=[p or tp.gull_photo()])
        self.answered("g1", ans)

    def undo(self):
        return self.cli("undo", "--uid", "g1", "--write")

    def kw(self):
        return self.pp.photos["g1"]["Details"]["Keywords"]


# ---- writes.py: the write path -----------------------------------------------------------------------------------

class WritePathTest(Case):
    def test_details_the_run_doesnt_write_keep_their_values(self):   # W01
        p = tp.gull_photo()
        p["Details"].update(License="CC BY 4.0", LicenseSrc="meta")
        self.gull(p)
        self.cli("apply")
        d = self.pp.photos["g1"]["Details"]
        self.assertEqual((d["License"], d["LicenseSrc"]), ("CC BY 4.0", "meta"))

    def test_details_without_their_photo_id_stop_the_run(self):   # W02
        self.gull()
        del self.pp.photos["g1"]["Details"]["PhotoID"]
        with self.assertRaises(SystemExit):
            self.cli("apply")
        self.assertEqual(self.writes(), [])

    def test_a_failed_reread_doesnt_hide_the_write_error(self):   # W10
        self.gull()
        self.pp.fail("PUT", "/api/v1/photos/g1", ApiError(500, "PUT", "/api/v1/photos/g1"), times=6)
        real = self.pp.photo

        def photo_after_the_puts(uid):   # PhotoPrism stops answering reads once the PUTs have failed
            if sum(c[:2] == ("PUT", f"/api/v1/photos/{uid}") for c in self.pp.calls) >= 6:
                raise ApiError(403, "GET", f"/api/v1/photos/{uid}")
            return real(uid)
        self.pp.photo = photo_after_the_puts
        self.cli("apply")
        self.assertIn("HTTP 500", self.photo_row("g1")["apply_error"])


# ---- undo: keywords --------------------------------------------------------------------------------------------------

class UndoKeywordsTest(Case):
    fake = Fake261007

    def test_keywords_come_back_after_a_put_that_landed_without_an_answer(self):   # W08 W09
        self.gull()
        self.pp.fail("PUT", "/api/v1/photos/g1", ApiError(502, "PUT", "/x"), times=6, after=True)
        self.cli("apply")
        self.assertEqual(self.kw(), "bird, lakeside, sea")
        self.undo()
        self.assertEqual(self.kw(), "bird, portrait, sea")

    def test_an_unstored_keywords_undo_is_retried(self):   # W18
        self.gull()
        self.cli("apply")
        self.pp.drop_if(lambda m, path, body: m == "PUT" and (body or {}).get("Details", {}).get("Keywords") ==
                        "bird, portrait, sea")
        self.undo()
        self.assertEqual(self.kw(), "bird, portrait, sea")

    def test_unstored_kept_keywords_are_retried(self):   # P24
        self.gull()
        self.cli("apply")
        self.pp.photos["g1"]["Details"]["Keywords"] = "bird, gull, lakeside, sea"   # a person's keyword
        gull, deleted = self.pp.label_ids["gull"], []

        def protect_put(m, path, body):   # the PUT right after the Gull DELETE stripped "gull"
            if m == "DELETE" and path.endswith(f"/label/{gull}"):
                deleted.append(path)
            return bool(deleted) and m == "PUT" and path == "/api/v1/photos/g1"
        self.pp.drop_if(protect_put)
        self.undo()
        self.assertIn("gull", self.kw())


# ---- undo: labels ----------------------------------------------------------------------------------------------------

class UndoLabelTest(Case):
    fake = Fake261007

    def harbour(self):
        """A caption link the run's caption unlinks (on a server that unlinks on save, as a rescan does)."""
        self.pp.unlink_on_save = True
        p = photo("g1", labels=[label("Bird", "image", 30), label("Harbour", "caption", 15, self.pp._label_id("Harbour"))],
                  caption="Harbour at dusk", caption_src="estimate")
        self.gull(p)
        self.cli("apply")
        self.assertNotIn("Harbour", self.labels())

    def lakeside(self):
        """The file's Subject link, which the run's D24 keyword turns into a keyword link (as in SubjectLinkTest) on a
        server that unlinks on save, as a rescan does."""
        self.pp.unlink_on_save = True
        self.pp.label_ids["lakeside"] = 990
        p = tp.gull_photo()
        p["Labels"].append(label("Lakeside", "subject", 20, 990))
        self.gull(p)

    def wood(self):
        """A caption link the run's caption makes."""
        self.pp.label_ids.setdefault("wood", 999)
        self.gull(ans=dict(tp.ANSWER, caption="A gull on wood."))
        self.cli("apply")
        self.assertEqual(self.labels()["Wood"], ("caption", 15))

    def test_an_unlinked_label_comes_back_when_its_text_stays_changed(self):   # W12 W22 W23
        self.harbour()
        self.pp.photos["g1"].update(Caption="Typed by hand", CaptionSrc="manual")
        self.pp.drop("POST", "/api/v1/photos/g1/label")   # the first answer stores nothing
        self.undo()
        self.assertEqual(self.labels().get("Harbour"), ("manual", 15))

    def test_a_changed_link_goes_back_when_the_keywords_stay(self):   # W13 W16
        self.lakeside()
        self.cli("apply")
        self.assertEqual(self.labels()["Lakeside"], ("keyword", 25))
        self.pp.photos["g1"]["Details"]["Keywords"] = "bird, grandma, lakeside, sea"
        self.undo()
        self.assertEqual(self.labels()["Lakeside"][1], 20)

    def test_a_changed_link_from_a_put_without_an_answer_goes_back(self):   # W15
        self.lakeside()
        self.pp.fail("PUT", "/api/v1/photos/g1", ApiError(502, "PUT", "/x"), times=6, after=True)
        self.cli("apply")
        self.assertEqual(self.labels()["Lakeside"], ("keyword", 25))
        self.pp.photos["g1"]["Details"]["Keywords"] = "bird, grandma, lakeside, sea"
        self.undo()
        self.assertEqual(self.labels()["Lakeside"][1], 20)

    def test_a_caption_link_is_removed_entirely(self):   # W24 W27
        self.wood()
        out = self.undo()
        self.assertNotIn("FAILED", out)
        self.assertEqual(self.labels()["Wood"], ("manual", 100))   # removed, and ours to bring back

    def test_an_unstored_link_removal_is_retried(self):   # W25
        self.wood()
        self.pp.drop("DELETE", "/api/v1/photos/g1/label/999")
        self.undo()
        self.assertEqual(self.labels()["Wood"], ("manual", 100))

    def test_an_unstored_label_uncertainty_is_retried(self):   # W26
        self.gull()
        self.cli("apply")
        self.pp.drop("PUT", f"/api/v1/photos/g1/label/{self.pp.label_ids['bird']}")
        self.undo()
        self.assertEqual(self.labels()["Bird"], ("manual", 30))

    def test_a_source_change_alone_counts_as_a_change(self):   # W19
        self.gull()
        self.cli("apply")
        self.pp.photos["g1"]["CaptionSrc"] = "manual"   # a person saved our caption as theirs
        self.undo()
        self.assertEqual((self.pp.photos["g1"]["Caption"], self.pp.photos["g1"]["CaptionSrc"]),
                         ("A gull on a pier.", "manual"))

    def test_a_label_a_person_removed_before_the_undo_stays_removed(self):   # P28
        self.gull()
        self.cli("apply")
        boat = next(l for l in self.pp.photos["g1"]["Labels"] if l["Label"]["Name"] == "Boat")
        boat.update(Uncertainty=100, LabelSrc="manual")
        self.undo()
        self.assertEqual(self.labels()["Boat"], ("manual", 100))

    def test_a_404_on_a_photo_write_fails_the_step(self):   # P31
        self.gull()
        self.cli("apply")
        self.pp.fail("PUT", "/api/v1/photos/g1", ApiError(404, "PUT", "/api/v1/photos/g1"))
        self.assertIn("FAILED ApiError", self.undo())

    def test_a_step_that_never_stores_fails_and_the_rest_of_the_photo_waits(self):   # P26
        self.gull()
        self.cli("apply")
        applied = self.labels()
        self.pp.drop("PUT", "/api/v1/photos/g1", times=6)
        out = self.undo()
        self.assertIn("FAILED NotStored", out)
        self.assertIn("the rest of g1 waits for the next undo", out)
        self.assertEqual(self.labels(), applied)   # its label steps' DELETEs, then a PUT with our caption, would link
        self.undo()
        self.assertEqual(self.labels()["Bird"], ("manual", 30))

    def test_status_counts_undone_photos(self):   # P33
        self.gull()
        self.cli("apply")
        self.undo()
        self.assertIn("failed), 1 undone", self.cli("status"))


# ---- pipeline.owned --------------------------------------------------------------------------------------------------

class OwnedTest(Case):
    def test_a_failed_add_isnt_ours(self):   # P11
        self.gull()
        self.pp.fail("POST", "/api/v1/photos/g1/label", ApiError(403, "POST", "/api/v1/photos/g1/label"))
        self.cli("apply")
        self.assertNotIn("Gull", self.labels())
        self.cli("apply")
        self.assertEqual(self.labels()["Gull"], ("manual", 3))

    def test_a_label_of_ours_retired_earlier_is_revived(self):   # P12
        self.gull()
        self.cli("apply")
        self.answered("g1", dict(tp.ANSWER, labels=tp.ANSWER["labels"][:1]))
        self.cli("apply")
        self.assertEqual(self.labels()["Pier"], ("manual", 100))
        self.answered("g1")
        self.cli("apply")
        self.assertEqual(self.labels()["Pier"], ("manual", 5))

    def test_undoing_two_runs_together_leaves_a_built_in_label_ours(self):   # P13
        self.gull()
        self.cli("apply")
        self.answered("g1", dict(tp.ANSWER, labels=[{"name": "pier", "confidence": 0.95}]))
        self.cli("apply")   # Bird: confirmed by the first run, retired by the second
        self.cli("undo", "--uid", "g1", "--write")
        self.assertEqual(self.labels()["Bird"], ("manual", 30))
        self.answered("g1", dict(tp.ANSWER, labels=[{"name": "dog", "confidence": 0.95}]))
        self.cli("apply", "--reapply", "--uid", "g1")
        self.assertEqual(self.labels()["Bird"], ("manual", 100))

    def test_an_undone_confirm_of_our_label_leaves_it_ours(self):   # P14
        self.gull()
        self.cli("apply")
        self.answered("g1", dict(tp.ANSWER, labels=tp.ANSWER["labels"][:1] + [{"name": "pier", "confidence": 0.99}]))
        self.cli("apply")
        self.assertEqual(self.labels()["Pier"], ("manual", 1))
        last = max(r["id"] for r in self.q("SELECT id FROM runs WHERE cmd = 'apply'"))
        self.cli("undo", "--run", str(last), "--write")
        self.assertEqual(self.labels()["Pier"], ("manual", 5))
        self.answered("g1", dict(tp.ANSWER, labels=tp.ANSWER["labels"][:1]))
        self.cli("apply", "--reapply", "--uid", "g1")
        self.assertEqual(self.labels()["Pier"], ("manual", 100))

    def test_an_undone_add_is_added_again_on_request(self):   # P16
        self.gull()
        self.cli("apply")
        self.undo()
        self.assertNotIn("Gull", self.labels())
        self.cli("apply", "--reapply", "--uid", "g1")
        self.assertEqual(self.labels()["Gull"], ("manual", 3))


# ---- list, frames, infer, apply bookkeeping --------------------------------------------------------------------------

class StagesTest(Case):
    def setUp(self):
        super().setUp()
        self.asked = []
        for name, value in (("up", mock.Mock(return_value=True)), ("ready", mock.Mock(return_value=True)),
                            ("ask", mock.Mock(side_effect=lambda t, i: self.asked.append(t) or
                                              (tp.ANSWER, json.dumps(tp.ANSWER), 1.0)))):
            p = mock.patch.object(pipeline.model, name, value)
            p.start()
            self.addCleanup(p.stop)

    def test_a_photo_without_a_hash_is_listed(self):   # P03
        r = row("p1")
        r["Hash"] = None
        self.listed(r, row("p2"))
        self.assertEqual([x["uid"] for x in self.q("SELECT uid FROM photos ORDER BY uid")], ["p1", "p2"])

    def test_a_long_videos_picker_is_stopped_in_time(self):   # P05
        timeouts = []
        self.listed(row("v1", type="video", files=[video_file("v1", 3600)]), photos=[photo("v1")])
        with mock.patch.object(frames, "pick", side_effect=lambda m, v, u, n=8, timeout=600: timeouts.append(timeout) or "x"):
            self.cli("frames")
        self.assertEqual(timeouts, [pipeline.MAX_PICK])

    def test_broken_frame_metadata_sends_the_video_back_to_frames(self):   # P06
        self.listed(*(row(u, type="video", files=[video_file(u)]) for u in ("v1", "v2")), photos=[photo("v1"), photo("v2")])
        for uid, meta in (("v1", '{"frames": [{"t": 1e999}]}'), ("v2", "{}")):
            fdir = os.path.join(self.frames, f"{uid}-frames")
            os.makedirs(fdir)
            with open(os.path.join(fdir, "frames.json"), "w") as f:
                f.write(meta)
            open(os.path.join(fdir, "f0.jpg"), "wb").close()
            self.sql("UPDATE photos SET frames_dir = ? WHERE uid = ?", f"{uid}-frames", uid)
        self.cli("infer")
        self.assertEqual([(r["frames_dir"], r["infer_tries"]) for r in self.q("SELECT * FROM photos ORDER BY uid")],
                         [(None, 0), (None, 0)])

    def test_deleted_photos_dont_count_as_failures(self):   # P09
        uids = [f"p{i}" for i in range(6)]
        self.listed(*(row(u) for u in uids), photos=[photo(u) for u in uids])
        for u in uids:
            del self.pp.photos[u]
        out = self.cli("infer")
        self.assertNotIn("stopped", out)
        self.assertEqual(self.q("SELECT COUNT(*) FROM photos WHERE gone = 1")[0][0], 6)

    def test_a_replaced_file_clears_its_frames_error(self):   # P18
        self.gull()
        self.pp.photos["g1"]["Files"][0]["Hash"] = "replaced"
        self.sql("UPDATE photos SET frames_error = 'old picker error' WHERE uid = 'g1'")
        self.cli("apply")
        self.assertIsNone(self.photo_row("g1")["frames_error"])


# ---- rules.py --------------------------------------------------------------------------------------------------------

class RulesTest(unittest.TestCase):
    def plan(self, p, a, **kw):
        return rules.plan(p, a, JUNK, VOCAB, **kw)

    def ops(self, acts, op):
        return [a for a in acts if a["op"] == op]

    def test_slug_folds_accents_and_trims(self):   # R01 R02
        self.assertEqual(rules.slug("  Café Ölberg! "), "cafe-olberg")

    def test_a_label_answers_to_its_custom_slug(self):   # R03
        renamed = label("Smørrebrød", "manual", 3)
        renamed["Label"].update(Slug="sandwich", CustomSlug="smorrebrod")   # renamed from Sandwich
        acts = self.plan(photo("u", labels=[renamed]), answer(("smorrebrod", 0.95)))
        self.assertEqual(self.ops(acts, "add_label"), [])

    def test_text_emptied_by_a_batch_edit_or_an_admin_stays_empty(self):   # R06
        for src in ("batch", "admin"):
            self.assertEqual(rules.text_action("Notes", "", src, "New.", JUNK)["why"], "emptied by a person", src)

    def test_multi_word_labels_match_by_slug(self):   # R08 R13
        p = photo("u", labels=[label("Fire Truck", "image", 30)])
        weak = self.plan(p, answer(("fire truck", 0.6), ("dog", 0.95)))
        self.assertEqual(self.ops(weak, "retire_label"), [])
        sure = self.plan(p, answer(("fire truck", 0.95), ("dog", 0.95)))
        self.assertEqual([a["name"] for a in self.ops(sure, "confirm_label")], ["Fire Truck"])
        self.assertEqual(self.ops(sure, "retire_label"), [])


# ---- ppapi.py --------------------------------------------------------------------------------------------------------

class TokenTest(unittest.TestCase):
    def test_the_token_doesnt_go_to_a_host_that_extends_photoprisms_name(self):   # A02
        pp = ppapi.PhotoPrism("read", env={"PHOTOPRISM_URL": "https://pp.example", "PHOTOPRISM_READ_CLIENT_ID": "i",
                                           "PHOTOPRISM_READ_CLIENT_SECRET": "s"})
        pp.token = lambda renew=False: "SECRET"
        sent, resp = [], mock.MagicMock()
        resp.__enter__.return_value = mock.Mock(read=lambda n=None: b"x", headers={})
        with mock.patch.object(ppapi.OPENER, "open", side_effect=lambda req, timeout: sent.append(req) or resp):
            pp.fetch("https://pp.example.evil/api/v1/t/h/preview/fit_1280")
            pp.fetch("/api/v1/t/h/preview/fit_720")
        self.assertEqual([r.get_header("Authorization") for r in sent], [None, "Bearer SECRET"])


class DownloadTest(unittest.TestCase):
    def setUp(self):
        self.seen = []
        case = self

        class Handler(http.server.BaseHTTPRequestHandler):
            def do_GET(self):
                case.seen.append(self.path)
                if self.path == "/moved":
                    self.send_response(302)
                    self.send_header("Location", f"http://127.0.0.1:{self.server.server_address[1]}/stolen")
                    self.end_headers()
                    return
                self.send_response(200)
                self.end_headers()
                self.wfile.write(b"video")

            def log_message(self, *a):
                pass
        server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True).start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        self.pp = ppapi.PhotoPrism("read", env={"PHOTOPRISM_URL": f"http://127.0.0.1:{server.server_address[1]}",
                                                "PHOTOPRISM_READ_CLIENT_ID": "i", "PHOTOPRISM_READ_CLIENT_SECRET": "s"})
        self.pp.token = lambda renew=False: "SECRET"

    def test_downloads_refuse_redirects(self):   # A03
        dest = os.path.join(tempdir(self), "v.mp4")
        with self.assertRaises(ApiError) as e:
            self.pp.download_to("/moved", dest)
        self.assertEqual((e.exception.status, self.seen, os.path.exists(dest)), (302, ["/moved"], False))


# ---- frames.py -------------------------------------------------------------------------------------------------------

class FramesHelpersTest(unittest.TestCase):
    def frames_dir(self, meta):
        d = tempdir(self)
        with open(os.path.join(d, "frames.json"), "w") as f:
            json.dump({"frames": meta}, f)
        return d

    def test_read_takes_only_plain_files(self):   # F01
        d = self.frames_dir([{"t": 1}, {"t": 2}])
        open(os.path.join(d, "f0.jpg"), "wb").close()
        os.mkdir(os.path.join(d, "f1.jpg"))
        paths, times = frames.read(d)
        self.assertEqual(([os.path.basename(p) for p in paths], times), (["f0.jpg"], [1.0]))

    def test_read_gives_times_as_numbers(self):   # F02
        d = self.frames_dir([{"t": "1.5"}])
        open(os.path.join(d, "f0.jpg"), "wb").close()
        self.assertEqual(frames.read(d)[1], [1.5])

    def test_pick_refuses_unsafe_video_names(self):   # F03
        d = tempdir(self)
        with mock.patch.object(frames.subprocess, "run") as run:
            for video in ("../v1.mp4", "v1.mp4/../x", "v1"):
                with self.assertRaises(ValueError, msg=video):
                    frames.pick(d, video, "v1")
        run.assert_not_called()

    def test_pick_limits_the_container(self):   # F04
        d = tempdir(self)
        open(os.path.join(d, "v1.mp4"), "wb").close()
        with mock.patch.object(frames.subprocess, "run", return_value=mock.Mock(returncode=0)) as run:
            frames.pick(d, "v1.mp4", "v1")
        cmd = run.call_args.args[0]
        for flag, value in (("--cpus", "4"), ("--memory", "4g"), ("--pids-limit", "256")):
            self.assertEqual(cmd[cmd.index(flag) + 1], value)


# ---- gold.py ---------------------------------------------------------------------------------------------------------

class ReviewTest(unittest.TestCase):
    def test_text_verdicts_are_checked_field_by_field(self):   # G01 G02 G03
        good = {"uid": "u", "labels": {}, "text": {"720": {"caption": "ok", "invented": False}}}
        self.assertTrue(gold.valid_review(good))
        for text in ({"720": {"caption": "<b>x</b>"}}, {"720": {"title": "ok"}}, {"720": "ok"}, {"1280": None}):
            self.assertFalse(gold.valid_review(good | {"text": text}), text)

    def test_review_pages_cant_be_framed(self):   # G04
        h = gold.Review.__new__(gold.Review)
        h.send_response, h.send_header, h.end_headers, h.wfile = mock.Mock(), mock.Mock(), mock.Mock(), io.BytesIO()
        h.send(200, b"<html>", "text/html")
        headers = dict(c.args for c in h.send_header.call_args_list)
        self.assertEqual((headers.get("X-Frame-Options"), headers.get("Content-Security-Policy")),
                         ("DENY", "frame-ancestors 'none'"))


class ContractTest(Case):
    def test_a_persons_label_confirmed_then_undone_isnt_retired_later(self):
        p = photo("g1", labels=[label("Dog", "manual", 40), label("Cat", "image", 30)])
        self.gull(p, answer(("dog", 0.95)))
        self.cli("apply")
        self.undo()
        self.assertEqual(self.labels()["Dog"], ("manual", 40))
        self.answered("g1", answer(("boat", 0.95)))
        self.cli("apply", "--reapply", "--uid", "g1")
        self.assertEqual(self.labels()["Dog"], ("manual", 40)) 

    def test_undo_leaves_keywords_the_run_didnt_change(self):
        self.gull(photo("g1", Keywords="sea"), answer(("dog", 0.95), caption="A dog."))
        self.cli("apply")
        self.assertIn("keywords unchanged", self.undo()) 

    def test_undo_leaves_alone_an_unlinked_label_a_person_removed_since(self):
        p = photo("g1", labels=[label("Bird", "image", 30), label("Harbour", "caption", 15, self.pp._label_id("Harbour"))],
                  caption="Harbour at dusk", caption_src="estimate")
        self.gull(p)
        self.cli("apply")
        self.pp.photos["g1"]["Labels"].append(label("Harbour", "manual", 100, self.pp.label_ids["harbour"]))
        self.undo()
        self.assertEqual(self.labels()["Harbour"], ("manual", 100)) 


if __name__ == "__main__":
    unittest.main()
