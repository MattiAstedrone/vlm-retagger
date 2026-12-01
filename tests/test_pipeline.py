"""The pipeline's stages end to end, through its command line, against FakePhotoPrism and a stand-in model."""
import argparse, base64, contextlib, datetime, io, json, os, signal, sqlite3, sys, threading, unittest
from unittest import mock
from classifier import frames, pipeline, store, writes
from classifier.ppapi import ApiError, NoThumbnail
from tests.fakes import FakePhotoPrism, label, photo, row, tempdir, video_file

ANSWER = {"labels": [{"name": "seagull", "confidence": 0.97}, {"name": "pier", "confidence": 0.95},
                     {"name": "boat", "confidence": 0.6}],
          "caption": "A gull on a pier.", "subject": "Gull on a pier", "notes": "A gull stands on a wooden pier."}


def ns(**kw):
    d = dict(retry=False, reapply=False, uid=None, folder=None, type=None, added=None, taken=None, limit=None,
             until=None, db=None)
    d.update(kw)
    return argparse.Namespace(**d)


class PipelineCase(unittest.TestCase):
    def setUp(self):
        self.dir = tempdir(self)
        self.db_path = os.path.join(self.dir, "pipeline.db")
        self.frames = os.path.join(self.dir, "frames")
        self.pp, self.access, self.sleeps = FakePhotoPrism(), [], []
        for target, name, value in ((pipeline, "FRAMES_DIR", self.frames),
                                    (pipeline, "PhotoPrism", lambda access="read": self.client(access)),
                                    (writes.time, "sleep", self.sleeps.append)):
            p = mock.patch.object(target, name, value)
            p.start()
            self.addCleanup(p.stop)
        self.addCleanup(signal.signal, signal.SIGINT, signal.getsignal(signal.SIGINT))

    def client(self, access):
        self.access.append(access)
        return self.pp

    def cli(self, *argv):
        out = io.StringIO()
        with mock.patch.object(sys, "argv", ["pipeline", argv[0], "--db", self.db_path, *argv[1:]]), \
                contextlib.redirect_stdout(out):
            pipeline.main()
        return out.getvalue()

    def q(self, sql, *params):
        with contextlib.closing(sqlite3.connect(self.db_path)) as db:
            db.row_factory = sqlite3.Row
            return db.execute(sql, params).fetchall()

    def sql(self, sql, *params):
        with contextlib.closing(sqlite3.connect(self.db_path)) as db:
            db.execute(sql, params)
            db.commit()

    def photo_row(self, uid):
        return self.q("SELECT * FROM photos WHERE uid = ?", uid)[0]

    def listed(self, *rows, photos=()):
        self.pp.rows = list(rows)
        self.pp.add(*photos)
        with mock.patch("classifier.inventory.time.sleep"):
            return self.cli("list")

    def answered(self, uid, answer=ANSWER, file_hash=None):
        with contextlib.closing(store.connect(self.db_path)) as db:
            aid = db.execute("INSERT INTO answers(uid, hash, answer, valid) VALUES (?, ?, ?, 1)",
                             (uid, file_hash or uid + "-hash", json.dumps(answer))).lastrowid
            db.execute("UPDATE photos SET answer_id = ? WHERE uid = ?", (aid, uid))

    def writes(self):
        return [c for c in self.pp.calls if c[0] in ("POST", "PUT", "DELETE")]

    def labels(self, uid="g1"):
        return {l["Label"]["Name"]: (l["LabelSrc"], l["Uncertainty"]) for l in self.pp.photos[uid]["Labels"]}


class ListTest(PipelineCase):
    def test_stores_every_item_with_its_record(self):
        self.listed(row("a1"), row("v1", type="video", files=[video_file("v1")]), row("h1", hidden=True))
        rows = {r["uid"]: r for r in self.q("SELECT * FROM photos")}
        self.assertEqual(set(rows), {"a1", "v1", "h1"})
        self.assertEqual(json.loads(rows["v1"]["rec"])["files"][0]["media"], "video")
        self.assertTrue(json.loads(rows["h1"]["rec"])["hidden"])

    def test_items_just_added_are_listed_too(self):
        now = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        self.listed(row("old"), row("young", added=now))
        self.assertEqual({r["uid"] for r in self.q("SELECT uid FROM photos")}, {"old", "young"})

    def test_a_replaced_file_is_answered_and_framed_again(self):
        self.listed(row("a1", hash="h-old"))
        self.answered("a1")
        self.sql("UPDATE photos SET infer_tries = 3, frames_error = 'x', frames_dir = 'a1-frames' WHERE uid = 'a1'")
        os.makedirs(os.path.join(self.frames, "a1-frames"))
        open(os.path.join(self.frames, "a1.mp4"), "w").close()
        self.listed(row("a1", hash="h-new"))
        r = self.photo_row("a1")
        self.assertEqual((r["answer_id"], r["infer_tries"], r["frames_error"], r["frames_dir"], r["hash"]),
                         (None, 0, None, None, "h-new"))
        self.assertEqual(os.listdir(self.frames), [])

    def test_items_missing_from_a_full_listing_are_gone_until_they_return(self):
        self.listed(*(row(f"p{i}") for i in range(10)))
        self.listed(*(row(f"p{i}") for i in range(1, 10)))
        self.assertEqual(self.photo_row("p0")["gone"], 1)
        self.listed(*(row(f"p{i}") for i in range(10)))
        self.assertEqual(self.photo_row("p0")["gone"], 0)

    def test_a_listing_more_than_10_percent_shorter_changes_nothing(self):
        self.listed(*(row(f"p{i}") for i in range(10)))
        with self.assertRaises(SystemExit):
            self.listed(*(row(f"p{i}") for i in range(8)))
        self.assertEqual(self.q("SELECT COUNT(*) FROM photos WHERE gone = 0")[0][0], 10)
        self.listed(*(row(f"p{i}") for i in range(9)))
        self.assertEqual(self.q("SELECT COUNT(*) FROM photos WHERE gone = 0")[0][0], 9)

    def test_a_failing_listing_changes_nothing(self):
        self.listed(row("p0"))
        rows = [row("p0", hash="new"), row("p1")]
        real = pipeline.record
        with mock.patch.object(pipeline, "record", side_effect=[real(rows[0], False), RuntimeError("boom")]):
            with self.assertRaises(RuntimeError):
                self.listed(*rows)
        self.assertEqual([(r["uid"], r["hash"]) for r in self.q("SELECT uid, hash FROM photos")], [("p0", "p0-hash")])

    def test_new_pages_until_a_page_is_all_known_and_marks_nothing_gone(self):
        old = [row(f"o{i}", added=f"2025-01-{i + 1:02d}T00:00:00Z") for i in range(6)]
        self.listed(*old)
        self.pp.searches.clear()
        self.pp.rows = old[2:] + [row("n1", added="2026-02-01T00:00:00Z")]
        with mock.patch("classifier.inventory.PAGE", 2), mock.patch("classifier.inventory.time.sleep"):
            out = self.cli("list", "--new")
        self.assertIn("'new': 1", out)
        default = [s for s in self.pp.searches if s["hidden"] is None]
        self.assertEqual([(s["offset"], s["order"]) for s in default], [(0, "added"), (2, "added")])
        self.assertEqual(self.q("SELECT COUNT(*) FROM photos WHERE gone = 1")[0][0], 0)


class SelectTest(PipelineCase):
    def setUp(self):
        super().setUp()
        self.listed(row("sep", added="2026-09-15T10:00:00Z", taken="2026-09-14T10:00:00Z", path="trip/day1"),
                    row("oct", added="2026-10-02T10:00:00Z", taken="2005-06-01T10:00:00Z", path="trip"),
                    row("vid", type="video", added="2026-01-01T00:00:00Z", files=[video_file("vid")], path="2008_x"),
                    row("aug", added="2026-08-31T23:59:59Z", path="tripping"),
                    row("liv", type="live", added="2026-08-01T00:00:00Z", path="2008-x/y"))

    def uids(self, stage="all", **kw):
        with contextlib.closing(store.connect(self.db_path)) as db:
            return [r["uid"] for r in pipeline.select(db, stage, ns(**kw))]

    def test_photos_go_before_videos_oldest_added_first(self):
        self.assertEqual(self.uids(), ["liv", "aug", "sep", "oct", "vid"])

    def test_date_filters(self):
        self.assertEqual(self.uids(added="2026-10"), ["oct"])
        self.assertEqual(self.uids(added="2026-09..2026-10"), ["sep", "oct"])
        self.assertEqual(self.uids(added="2026-09.."), ["sep", "oct"])
        self.assertEqual(self.uids(added="..2026-08"), ["liv", "aug", "vid"])
        self.assertEqual(self.uids(taken="..2009"), ["oct"])
        self.assertEqual(self.uids(taken="2026-09-14"), ["sep"])

    def test_folder_type_and_uid(self):
        self.assertEqual(self.uids(folder="trip"), ["sep", "oct"])
        self.assertEqual(self.uids(folder="2008_x"), ["vid"])   # '_' isn't a wildcard: 2008-x/y stays out
        self.assertEqual(self.uids(type="video"), ["vid"])
        self.assertEqual(self.uids(type="photo"), ["liv", "aug", "sep", "oct"])
        self.assertEqual(self.uids(uid=["oct", "vid"]), ["oct", "vid"])

    def test_a_uid_typed_as_photoprism_shows_it(self):
        self.answered("oct")
        self.assertIn("plan: 1 photos", self.cli("plan", "--uid", "OCT"))   # shown in capitals, stored lower-case

    def test_stage_conditions(self):
        self.assertEqual(self.uids("frames"), ["vid"])
        self.assertEqual(self.uids("infer"), ["liv", "aug", "sep", "oct"])   # the video waits for its frames
        self.assertEqual(self.uids("apply"), [])
        self.answered("sep")
        self.assertEqual(self.uids("apply"), ["sep"])
        self.sql("UPDATE photos SET applied_answer = answer_id WHERE uid = 'sep'")
        self.assertEqual(self.uids("apply"), [])
        self.assertEqual(self.uids("apply", reapply=True), ["sep"])


class StopTest(PipelineCase):
    def stop(self, **kw):
        return pipeline.Stop(ns(db=self.db_path, **kw))

    def test_limit(self):
        stop = self.stop(limit=2)
        self.assertFalse(stop(1))
        self.assertTrue(stop(2))

    def test_until(self):
        fixed = datetime.datetime(2026, 10, 28, 5, 0)
        clock = mock.Mock(timedelta=datetime.timedelta, datetime=mock.Mock(now=lambda: fixed))
        with mock.patch.object(pipeline, "datetime", clock):
            self.assertEqual(self.stop(until="06:30").until, datetime.datetime(2026, 10, 28, 6, 30))
            self.assertEqual(self.stop(until="04:00").until, datetime.datetime(2026, 10, 29, 4, 0))

    def test_stop_file_next_to_the_store_is_consumed(self):
        path = os.path.join(self.dir, "STOP")
        open(path, "w").close()
        self.assertTrue(self.stop()())
        self.assertFalse(os.path.exists(path))

    def test_first_ctrl_c_stops_gently_and_a_second_aborts(self):
        stop = self.stop()
        with contextlib.redirect_stdout(io.StringIO()):
            stop._sigint()
        self.assertTrue(stop())
        with self.assertRaises(KeyboardInterrupt):
            stop._sigint()

    def test_one_command_per_store(self):
        with store.lock(self.db_path), self.assertRaises(SystemExit):
            with store.lock(self.db_path):
                pass


class RetryTest(PipelineCase):
    def run_retry(self, *outcomes):
        outcomes, calls = list(outcomes), []

        def fn():
            calls.append(1)
            o = outcomes.pop(0)
            if isinstance(o, Exception):
                raise o
            return o
        with contextlib.redirect_stdout(io.StringIO()):
            return writes.retry(fn, "test"), len(calls)

    def test_busy_server_network_errors_and_unstored_values_are_retried(self):
        self.assertEqual(self.run_retry(ApiError(500, "PUT", "/x", b"database is locked"), ConnectionResetError(),
                                        ApiError(429, "PUT", "/x"), writes.NotStored("x"), "ok"), ("ok", 5))
        self.assertEqual(self.sleeps, [2, 4, 8, 16])

    def test_client_errors_are_not_retried(self):
        with self.assertRaises(ApiError):
            self.run_retry(ApiError(403, "PUT", "/x"))
        self.assertEqual(self.sleeps, [])

    def test_gives_up_after_six_tries(self):
        for exc in (ApiError(503, "PUT", "/x"), ConnectionResetError()):
            self.sleeps.clear()
            with self.assertRaises(type(exc)):
                self.run_retry(*[exc] * 6)
            self.assertEqual(self.sleeps, [2, 4, 8, 16, 32])


class FramesCase(PipelineCase):
    def setUp(self):
        super().setUp()
        self.picked, self.pick_result = [], ""
        p = mock.patch.object(frames, "pick", side_effect=self.fake_pick)
        p.start()
        self.addCleanup(p.stop)

    def fake_pick(self, media, video, uid, n=8, timeout=600):
        self.picked.append((uid, n, timeout))
        if isinstance(self.pick_result, Exception):
            raise self.pick_result
        if self.pick_result:
            return self.pick_result
        os.makedirs(os.path.join(media, f"{uid}-frames"))
        with open(os.path.join(media, f"{uid}-frames", "frames.json"), "w") as f:
            json.dump({"frames": [{"file": "f0.jpg", "t": 1.5}]}, f)
        open(os.path.join(media, f"{uid}-frames", "f0.jpg"), "wb").close()
        os.remove(os.path.join(media, video))
        return ""

    def videos(self, *specs):
        self.listed(*(row(uid, type="video", files=[video_file(uid, seconds)]) for uid, seconds in specs),
                    photos=[photo(uid) for uid, _ in specs])


class FramesTest(FramesCase):
    def test_frames_are_picked_and_the_video_deleted(self):
        self.videos(("v1", 20), ("v2", 400))
        self.cli("frames")
        self.assertEqual(self.picked, [("v1", pipeline.FRAMES_N, 320), ("v2", pipeline.LONG_FRAMES, 700)])
        self.assertEqual(self.photo_row("v1")["frames_dir"], "v1-frames")
        self.assertEqual(sorted(os.listdir(self.frames)), ["v1-frames", "v2-frames"])
        self.assertIn(("DOWNLOAD", "/api/v1/dl/v1-vhash?t=download-token", None), self.pp.calls)

    def test_a_picker_failure_marks_the_video_until_retry(self):
        self.videos(("v1", 20))
        self.pick_result = "ffmpeg: invalid data"
        self.cli("frames")
        self.assertEqual(self.photo_row("v1")["frames_error"], "ffmpeg: invalid data")
        self.assertEqual(os.listdir(self.frames), [])
        self.pick_result = ""
        self.cli("frames")
        self.assertIsNone(self.photo_row("v1")["frames_dir"])
        self.cli("frames", "--retry")
        self.assertEqual(self.photo_row("v1")["frames_dir"], "v1-frames")

    def test_docker_and_download_failures_dont_mark_the_video_and_stop_the_run(self):
        self.videos(*((f"v{i}", 20) for i in range(7)))
        self.pick_result = frames.DockerError("Cannot connect to the Docker daemon")
        out = self.cli("frames")
        self.assertIn("5 videos failed in a row (last: docker unavailable)", out)
        self.pick_result = ""
        self.pp.fail("GET", "/api/v1/dl/v0-vhash", ConnectionResetError(), times=6)
        self.cli("frames", "--limit", "1")
        self.assertEqual(self.q("SELECT COUNT(*) FROM photos WHERE frames_error IS NOT NULL")[0][0], 0)

    def test_failures_that_alternate_dont_stop_the_run(self):
        self.videos(*((f"v{i}", 20) for i in range(8)))
        results = iter(["bad", ""] * 4)

        def alternate(media, video, uid, n=8, timeout=600):
            self.pick_result = next(results)
            return self.fake_pick(media, video, uid, n, timeout)
        frames.pick.side_effect = alternate
        out = self.cli("frames")
        self.assertNotIn("stopped", out)
        self.assertEqual(len(self.picked), 8)

    def test_an_unsafe_name_from_photoprism_is_refused(self):
        self.videos(("v1", 20))
        rec = json.loads(self.photo_row("v1")["rec"])
        rec["files"][0]["type"] = "mp4/../../evil"
        self.sql("UPDATE photos SET rec = ? WHERE uid = 'v1'", json.dumps(rec))
        self.cli("frames")
        self.assertIn("unsafe name", self.photo_row("v1")["frames_error"])
        self.assertEqual(self.picked, [])

    def test_a_deleted_video_is_marked_gone(self):
        self.videos(("v1", 20))
        del self.pp.photos["v1"]
        self.cli("frames")
        self.assertEqual(self.photo_row("v1")["gone"], 1)


class InferTest(PipelineCase):
    def setUp(self):
        super().setUp()
        self.asked, self.replies, self.server_up, self.server_ready = [], [], True, True
        for name, value in (("up", mock.Mock(side_effect=lambda: self.server_up)),
                            ("ready", mock.Mock(side_effect=lambda n: self.server_ready)),
                            ("ask", mock.Mock(side_effect=self.fake_ask))):
            p = mock.patch.object(pipeline.model, name, value)
            p.start()
            self.addCleanup(p.stop)

    def fake_ask(self, text, images):
        self.asked.append((text, images))
        reply = self.replies.pop(0) if self.replies else (ANSWER, json.dumps(ANSWER), 3.2)
        if isinstance(reply, Exception):
            raise reply
        return reply

    def photos(self, *uids):
        self.listed(*(row(u) for u in uids), photos=[photo(u) for u in uids])

    def test_photos_go_as_1280_px_thumbnails_and_answers_are_stored(self):
        self.photos("p1", "p2")
        self.cli("infer", "--parallel", "2")
        self.assertEqual(len(self.asked), 2)
        fetched = [c[1] for c in self.pp.calls if c[0] == "FETCH"]
        self.assertTrue(len(fetched) == 2 and all("fit_1280" in f for f in fetched))
        a = self.q("SELECT * FROM answers")
        self.assertEqual([(r["size"], r["frames"], r["valid"]) for r in a], [(1280, 1, 1)] * 2)
        self.assertEqual(json.loads(a[0]["answer"]), ANSWER)
        self.assertIn("taken July 2025 in Millbrook, Northland", a[0]["context"])
        self.assertEqual(self.access, ["read", "read"])

    def test_videos_go_as_their_frames_or_as_a_still_when_frames_failed(self):
        self.listed(row("v1", type="video", files=[video_file("v1")]), row("v2", type="video", files=[video_file("v2")]),
                    photos=[photo("v1"), photo("v2")])
        fdir = os.path.join(self.frames, "v1-frames")
        os.makedirs(fdir)
        with open(os.path.join(fdir, "frames.json"), "w") as f:
            json.dump({"frames": [{"t": 0.5}, {"t": 4.0}]}, f)
        for i in range(2):
            with open(os.path.join(fdir, f"f{i}.jpg"), "wb") as f:
                f.write(b"frame")
        self.sql("UPDATE photos SET frames_dir = 'v1-frames' WHERE uid = 'v1'")
        self.sql("UPDATE photos SET frames_error = 'broken' WHERE uid = 'v2'")
        self.cli("infer")
        sizes = {r["uid"]: (r["size"], r["frames"]) for r in self.q("SELECT * FROM answers")}
        self.assertEqual(sizes, {"v1": (720, 2), "v2": (1280, 1)})
        self.assertIn("frame 2 at 0:04", self.asked[0][0])

    def test_a_bad_answer_counts_as_a_try_up_to_three(self):
        self.photos("p1")
        self.replies += [(None, "{broken", 1.0), ({"labels": "dog", "caption": 1}, "{}", 1.0), RuntimeError("HTTP 400")]
        self.assertIn("'asked again': 2", self.cli("infer"))
        r = self.photo_row("p1")
        self.assertEqual((r["infer_tries"], r["answer_id"]), (3, None))
        self.cli("infer")
        self.assertEqual(len(self.asked), 3)   # failed three times: left alone
        self.cli("infer", "--retry")
        self.assertIsNotNone(self.photo_row("p1")["answer_id"])
        self.assertEqual([r["error"][:7] for r in self.q("SELECT error FROM answers WHERE valid = 0 ORDER BY id")],
                         ["no vali", "answer:", "model: "])

    def test_items_photoprism_has_no_thumbnail_of_wait_for_it_without_stopping_the_run(self):
        self.photos(*(f"p{i}" for i in range(1, 8)))
        self.pp.no_thumbs = {f"p{i}" for i in range(1, 7)}   # more than FAILS_IN_A_ROW, ahead of p7
        self.sql("UPDATE photos SET infer_tries = 1 WHERE uid = 'p1'")
        out = self.cli("infer")
        self.assertIn("'no thumbnail': 6", out)
        self.assertNotIn("stopped", out)
        self.assertEqual((len(self.asked), self.q("SELECT uid FROM answers")[0]["uid"]), (1, "p7"))
        left = self.q("SELECT uid, infer_tries, infer_error FROM photos WHERE uid != 'p7'")
        self.assertEqual({tuple(r)[1:] for r in left if r["uid"] != "p1"}, {(0, pipeline.NO_THUMBNAIL)})   # no try
        self.assertEqual(self.photo_row("p1")["infer_tries"], 1)
        self.assertIn("'no thumbnail': 6", self.cli("infer"))   # checked again, still not sent to the model
        self.assertEqual(len(self.asked), 1)
        self.assertIn("answered, 0 failed 3 times, 6 waiting for a thumbnail in PhotoPrism, 0 to do", self.cli("status"))
        self.pp.no_thumbs.discard("p1")   # PhotoPrism has rendered it since
        self.cli("infer")
        self.assertIsNotNone(self.photo_row("p1")["answer_id"])

    def raw(self, uid):
        raw_file = {"UID": uid + "-f", "Hash": uid + "-raw", "FileType": "raw", "MediaType": "raw", "Primary": False}
        self.listed(row(uid, type="raw", files=[raw_file]), photos=[photo(uid)])
        self.pp.no_thumbs = {uid}

    def test_a_raw_without_a_thumbnail_is_shown_as_its_own_preview(self):
        self.raw("r1")
        with mock.patch.object(pipeline.preview, "still", return_value=b"\xff\xd8 preview") as still:
            self.cli("infer")
        self.assertEqual(still.call_args.args[1:4], ("r1", "r1-raw", pipeline.RAW_DIR))
        self.assertEqual([base64.b64decode(i) for i in self.asked[0][1]], [b"\xff\xd8 preview"])
        self.assertEqual([(r["size"], r["frames"], r["valid"]) for r in self.q("SELECT * FROM answers")], [(1280, 1, 1)])

    def test_a_raw_without_a_preview_is_left_alone_and_docker_failing_costs_no_try(self):
        self.raw("r1")
        with mock.patch.object(pipeline.preview, "still", side_effect=frames.DockerError("daemon down")):
            self.cli("infer")
        self.assertEqual(tuple(self.photo_row("r1")[k] for k in ("infer_tries", "infer_error")),
                         (0, "images: daemon down"))
        with mock.patch.object(pipeline.preview, "still", side_effect=NoThumbnail("r1")):
            self.cli("infer")
        self.assertEqual(tuple(self.photo_row("r1")[k] for k in ("infer_tries", "infer_error")),
                         (0, pipeline.NO_THUMBNAIL))
        self.assertEqual(self.asked, [])

    def test_a_dead_model_server_stops_the_run_without_counting_tries(self):
        self.photos(*(f"p{i}" for i in range(6)))
        self.replies += [ConnectionRefusedError()] * 6
        with mock.patch.object(pipeline.model, "up", side_effect=[True] + [False] * 10):
            out = self.cli("infer")
        self.assertIn("the model server stopped answering", out)
        self.assertEqual(len(self.asked), 3)
        self.assertEqual(self.q("SELECT MAX(infer_tries) FROM photos")[0][0], 0)

    def test_photoprism_down_stops_the_run_without_counting_tries(self):
        self.photos(*(f"p{i}" for i in range(6)))
        self.pp.fail("GET", "/api/v1/photos/view", ConnectionResetError(), times=100)
        out = self.cli("infer")
        self.assertIn("PhotoPrism stopped answering", out)
        self.assertEqual((len(self.asked), self.q("SELECT MAX(infer_tries) FROM photos")[0][0]), (0, 0))

    def test_no_model_server_changes_nothing(self):
        self.photos("p1")
        self.server_up = False
        with self.assertRaises(SystemExit):
            self.cli("infer")
        self.assertEqual(self.q("SELECT COUNT(*) FROM answers")[0][0], 0)

    def test_a_server_that_answers_its_pings_wrong_changes_nothing(self):
        self.photos("p1")
        self.server_ready = False
        with self.assertRaises(SystemExit) as e:
            self.cli("infer", "--parallel", "3")
        self.assertIn("pings", str(e.exception))
        self.assertEqual((len(self.asked), self.q("SELECT COUNT(*) FROM answers")[0][0]), (0, 0))
        pipeline.model.ready.assert_called_with(3)

    def test_a_deleted_photo_is_marked_gone(self):
        self.photos("p1")
        del self.pp.photos["p1"]
        self.cli("infer")
        self.assertEqual(self.photo_row("p1")["gone"], 1)

    def test_an_answer_for_a_replaced_file_is_kept_but_not_attached(self):
        self.photos("p1")

        def replaced_meanwhile(text, images):
            self.sql("UPDATE photos SET hash = 'new' WHERE uid = 'p1'")
            return ANSWER, "{}", 1.0
        pipeline.model.ask.side_effect = replaced_meanwhile
        self.cli("infer")
        self.assertIsNone(self.photo_row("p1")["answer_id"])
        self.assertEqual(self.q("SELECT COUNT(*) FROM answers WHERE valid = 1")[0][0], 1)

    def test_limit_counts_items_in_flight(self):
        self.photos(*(f"p{i}" for i in range(5)))
        self.cli("infer", "--parallel", "3", "--limit", "2")
        self.assertEqual(len(self.asked), 2)


def gull_photo(uid="g1"):
    """Camera junk caption (D18), a file Subject (D24), a copyright line in Notes (D20), and built-in labels."""
    return photo(uid, labels=[label("Portrait", "image", 10), label("Bird", "image", 30), label("Boat", "image", 25),
                              label("Beach", "location", 20)],
                 caption="sdr", caption_src="meta", Subject="Lakeside 2010", SubjectSrc="meta",
                 Notes="(c) Example Owner", NotesSrc="meta", Keywords="bird, portrait, sea", Artist="A. Owner",
                 ArtistSrc="meta")


class ApplyTest(PipelineCase):
    def setUp(self):
        super().setUp()
        self.listed(row("g1"), photos=[gull_photo()])
        self.answered("g1")

    def test_plan_writes_nothing(self):
        out = self.cli("plan")
        self.assertEqual((self.writes(), self.access[-1]), ([], "read"))
        with open(os.path.join(self.dir, "plans-2.jsonl"), encoding="utf-8") as f:
            plan = json.loads(f.readline())
        self.assertFalse(plan["write"])
        self.assertIn("retire_label", {a["op"] for a in plan["acts"]})
        self.assertIsNone(self.photo_row("g1")["applied_answer"])
        self.assertIn("retired: Portrait 1", out)

    def test_a_plans_file_is_written_as_planned(self):
        self.cli("plan")
        out = self.cli("apply", os.path.join(self.dir, "plans-2.jsonl"))
        self.assertIn("apply: 1 photos of the 1 in", out)
        self.assertEqual(self.access[-1], "write")
        self.assertEqual(self.labels()["Gull"], ("manual", 3))
        r = self.photo_row("g1")
        self.assertEqual(r["applied_answer"], r["answer_id"])

    def test_a_photo_changed_since_its_plan_is_left_alone(self):
        self.listed(row("g1"), row("g2"), photos=[gull_photo(), gull_photo("g2")])
        self.answered("g2")
        self.cli("plan")
        self.pp.photos["g1"].update(Caption="A person's own caption", CaptionSrc="manual")
        self.pp.calls.clear()
        out = self.cli("apply", os.path.join(self.dir, "plans-3.jsonl"))
        self.assertIn("g1 changed since the plan: left alone", out)
        self.assertIn("'changed since the plan': 1", out)
        self.assertEqual({c[1].split("/")[4] for c in self.writes()}, {"g2"})
        self.assertIsNone(self.photo_row("g1")["applied_answer"])
        self.assertEqual(self.pp.photos["g1"]["Caption"], "A person's own caption")

    def test_a_plan_applied_twice_writes_once(self):
        self.cli("plan")
        plans = os.path.join(self.dir, "plans-2.jsonl")
        self.cli("apply", plans)
        self.pp.calls.clear()
        out = self.cli("apply", plans)   # replanned, the photo has nothing left to write
        self.assertIn("g1 already written", out)
        self.assertIn("'already written': 1", out)
        self.assertNotIn("changed since the plan", out)
        self.assertEqual(self.writes(), [])

    def test_a_photo_written_under_other_rules_is_changed_since_the_plan(self):
        self.cli("plan")
        plans = os.path.join(self.dir, "plans-2.jsonl")
        self.cli("apply", plans)
        self.sql("UPDATE photos SET applied_rules = 'older' WHERE uid = 'g1'")
        self.pp.calls.clear()
        self.assertIn("g1 changed since the plan: left alone", self.cli("apply", plans))
        self.assertEqual(self.writes(), [])

    def test_a_file_that_isnt_a_plan_is_refused(self):
        bad = os.path.join(self.dir, "answers.jsonl")
        with open(bad, "w", encoding="utf-8") as f:
            f.write('{"uid": "g1", "valid": 1}\n')
        with self.assertRaisesRegex(SystemExit, "answers.jsonl:1 is not a plan"):
            self.cli("apply", bad)
        self.assertEqual(self.writes(), [])

    def test_write_follows_the_rules_in_order(self):
        self.cli("apply")
        self.assertEqual(self.access[-1], "write")
        p = self.pp.photos["g1"]
        self.assertEqual(self.labels(), {"Portrait": ("manual", 100), "Bird": ("manual", 3), "Boat": ("image", 25),
                                         "Beach": ("location", 20), "Gull": ("manual", 3), "Animal": ("manual", 3),
                                         "Pier": ("manual", 5)})
        d = p["Details"]
        self.assertEqual((p["Caption"], p["CaptionSrc"]), ("A gull on a pier.", "vision"))
        self.assertEqual((d["Subject"], d["SubjectSrc"], d["Notes"]), ("Gull on a pier", "vision", ANSWER["notes"]))
        self.assertEqual((d["Copyright"], d["CopyrightSrc"]), ("(c) Example Owner", "vision"))
        self.assertEqual((d["Artist"], d["ArtistSrc"]), ("A. Owner", "meta"))   # Details go whole: nothing blanked
        self.assertEqual(d["Keywords"], "bird, lakeside, sea")   # portrait went with its label and isn't sent back
        ops = [c[0] for c in self.writes()]
        self.assertEqual(ops[-1], "PUT")
        self.assertLess(max(i for i, o in enumerate(ops) if o == "POST"), ops.index("DELETE"))
        r = self.photo_row("g1")
        self.assertEqual((r["applied_answer"], r["apply_error"]), (r["answer_id"], None))
        log = self.q("SELECT status, label_id FROM writes WHERE op = 'add_label' AND label = 'Gull'")[0]
        self.assertEqual(tuple(log), ("done", self.pp.label_ids["gull"]))

    def test_applying_again_writes_nothing(self):
        self.cli("apply")
        self.pp.calls.clear()
        self.cli("apply", "--reapply")
        self.assertEqual(self.writes(), [])

    def test_a_label_no_longer_given_is_retired_and_keeps_its_row(self):
        self.cli("apply")
        self.answered("g1", dict(ANSWER, labels=[{"name": "seagull", "confidence": 0.97}]))
        self.cli("apply")
        self.assertEqual(self.labels()["Pier"], ("manual", 100))
        self.assertEqual(self.labels()["Gull"], ("manual", 3))
        self.assertEqual(self.labels()["Beach"], ("location", 20))

    def test_unstored_and_busy_writes_are_retried(self):
        self.pp.fail("PUT", "/api/v1/photos/g1", ApiError(500, "PUT", "/api/v1/photos/g1", b"database is locked"))
        self.pp.drop("POST", "/api/v1/photos/g1/label")
        self.cli("apply")
        self.assertEqual(self.pp.photos["g1"]["CaptionSrc"], "vision")
        self.assertIn("Gull", self.labels())
        self.assertEqual(self.sleeps, [2, 2])

    def test_a_failed_photo_is_redone_by_the_next_run(self):
        self.pp.fail("PUT", "/api/v1/photos/g1", ApiError(500, "PUT", "/api/v1/photos/g1"), times=6)
        out = self.cli("apply")
        self.assertIn("FAILED", out)
        r = self.photo_row("g1")
        self.assertIsNone(r["applied_answer"])
        self.assertIn("HTTP 500", r["apply_error"])
        self.assertEqual({s["status"] for s in self.q("SELECT status FROM writes WHERE op = 'set'")}, {"failed"})
        self.cli("apply")
        self.assertEqual(self.photo_row("g1")["applied_answer"], r["answer_id"])
        self.assertEqual(self.pp.photos["g1"]["CaptionSrc"], "vision")

    def test_review_photos_are_written(self):   # D28
        self.pp.photos["g1"]["Quality"] = 1
        self.cli("apply")
        self.assertEqual(self.pp.photos["g1"]["CaptionSrc"], "vision")

    def test_a_persons_label_changes_survive_a_reapply(self):
        self.cli("apply")
        p = self.pp.photos["g1"]
        next(l for l in p["Labels"] if l["Label"]["Name"] == "Portrait")["Uncertainty"] = 0   # activated again
        p["Labels"] = [l for l in p["Labels"] if l["Label"]["Name"] != "Gull"]               # our label deleted
        self.pp.calls.clear()
        self.cli("apply", "--reapply")
        self.assertEqual(self.writes(), [])
        self.assertEqual((self.labels()["Portrait"], "Gull" in self.labels()), (("manual", 0), False))

    def test_a_replaced_file_goes_back_to_frames_and_infer(self):
        self.pp.photos["g1"]["Files"][0]["Hash"] = "replaced"
        self.sql("UPDATE photos SET frames_dir = 'g1-frames' WHERE uid = 'g1'")
        self.cli("apply")
        r = self.photo_row("g1")
        self.assertEqual((r["answer_id"], r["hash"], r["frames_dir"]), (None, "replaced", None))

    def test_a_reduced_photo_answer_stops_the_run(self):
        self.pp.photos["g1"]["Details"] = None
        with self.assertRaises(SystemExit):
            self.cli("apply")
        self.assertEqual(self.writes(), [])

    def test_a_label_matched_by_slug_is_found_after_its_post(self):
        self.pp.photos["g1"]["Labels"].append(label("Gull", "image", 40, self.pp._label_id("Gull")))
        self.pp.photos["g1"]["Labels"][-1]["Label"]["Name"] = "Seagull Renamed"
        self.pp.photos["g1"]["Labels"][-1]["Label"]["Slug"] = "gull"
        self.cli("apply")
        self.assertIsNone(self.photo_row("g1")["apply_error"])

    def test_an_answer_for_an_older_file_is_dropped(self):
        self.pp.photos["g1"]["Files"][0]["Hash"] = "replaced"
        self.cli("apply")
        self.assertEqual(self.writes(), [])
        self.assertIsNone(self.photo_row("g1")["answer_id"])

    def test_no_usable_labels_retires_nothing(self):
        self.answered("g1", dict(ANSWER, labels=[{"name": "boat", "confidence": 0.5}]))
        self.cli("apply")
        self.assertEqual(self.labels()["Portrait"], ("image", 10))

    def test_a_label_a_person_removed_stays_removed(self):
        self.pp.photos["g1"]["Labels"].append(label("Gull", "manual", 100, self.pp._label_id("Gull")))
        self.cli("apply")
        self.assertEqual(self.labels()["Gull"], ("manual", 100))

    def test_five_failed_photos_in_a_row_stop_the_run(self):
        uids = [f"x{i}" for i in range(6)]
        self.listed(row("g1"), *(row(u) for u in uids), photos=[photo(u) for u in uids])
        for u in uids:
            self.answered(u)
            self.pp.fail("GET", f"/api/v1/photos/{u}", ApiError(403, "GET", f"/api/v1/photos/{u}"))
        self.sql("UPDATE photos SET added = '2000-01-01' WHERE uid = 'g1'")
        out = self.cli("apply")
        self.assertIn("5 photos failed in a row", out)
        self.assertEqual(self.q("SELECT COUNT(*) FROM photos WHERE apply_error IS NOT NULL")[0][0], 5)

    def test_deleted_and_archived_photos_are_marked_gone(self):
        self.listed(row("g1"), row("a1"), photos=[photo("a1", DeletedAt="2026-10-01T00:00:00Z")])
        self.pp.photos["a1"]["DeletedAt"] = "2026-10-01T00:00:00Z"
        self.answered("a1")
        del self.pp.photos["g1"]
        self.cli("apply")
        self.assertEqual([r["gone"] for r in self.q("SELECT gone FROM photos ORDER BY uid")], [1, 1])


KART = {"labels": [{"name": "go-kart", "confidence": 0.97}], "caption": "A kart on a track.", "subject": "Kart",
        "notes": "A kart on a track."}


class SpellingTest(PipelineCase):
    """D42: labels go in under the spelling PhotoPrism has for their slug ("Go Kart" for the vocabulary's "Go-kart")."""

    def kart(self, *others):
        self.listed(row("g1"), *(row(p["UID"]) for p in others), photos=[photo("g1"), *others])
        self.answered("g1", KART)

    def posted(self):
        return [c[2]["Name"] for c in self.writes() if c[0] == "POST"]

    def test_a_confirm_goes_in_under_the_photos_spelling(self):
        self.listed(row("g1"), photos=[photo("g1", labels=[label("Go Kart", "image", 40)])])
        self.answered("g1", KART)
        self.cli("apply")
        self.assertIn("Go Kart", self.posted())
        self.assertNotIn("Go-Kart", self.labels())   # PhotoPrism would have made a second label of "Go-kart"
        self.assertEqual(self.labels()["Go Kart"][0], "manual")
        self.assertLess(self.labels()["Go Kart"][1], 40)
        self.assertIsNone(self.photo_row("g1")["apply_error"])

    def test_an_add_goes_in_under_the_librarys_spelling_from_one_list(self):
        self.kart(photo("g2", labels=[label("Go Kart", "manual", 5)]), photo("g3"))
        self.answered("g3", KART)
        with mock.patch.object(self.pp, "labels", wraps=self.pp.labels) as listed:
            self.cli("plan")
            self.assertEqual(listed.call_count, 0)   # plan sends nothing, so it needs no list
            self.cli("apply")
        self.assertEqual(listed.call_count, 1)
        self.assertEqual(self.posted().count("Go Kart"), 2)
        kart = self.pp.photos["g2"]["Labels"][0]["LabelID"]
        for uid in ("g1", "g3"):
            self.assertIn(kart, [l["LabelID"] for l in self.pp.photos[uid]["Labels"]], uid)
        self.assertEqual([l["Name"] for l in self.pp.labels() if l["Slug"].startswith("go-kart")], ["Go Kart"])
        self.assertEqual(self.q("SELECT label FROM writes WHERE op = 'add_label' AND uid = 'g1'")[0][0], "Go Kart")

    def test_a_refused_label_list_leaves_the_vocabularys_spelling(self):
        self.kart(photo("g2", labels=[label("Go Kart", "manual", 5)]))
        self.pp.fail("GET", "/api/v1/labels", ApiError(403, "GET", "/api/v1/labels"))
        out = self.cli("apply")
        self.assertIn("PhotoPrism refused the label list", out)
        self.assertIn("Go-kart", self.posted())
        self.assertIn("Go-Kart", self.labels())   # the second label PhotoPrism makes; the photo still counts as applied
        self.assertIsNone(self.photo_row("g1")["apply_error"])

    def test_a_failed_label_list_fails_the_photo_and_is_read_again(self):
        self.kart(photo("g2", labels=[label("Go Kart", "manual", 5)]))
        self.pp.fail("GET", "/api/v1/labels", ApiError(500, "GET", "/api/v1/labels"), times=6)
        self.cli("apply")
        self.assertIn("HTTP 500", self.photo_row("g1")["apply_error"])
        self.cli("apply")
        self.assertIn("Go Kart", self.posted())
        self.assertIsNone(self.photo_row("g1")["apply_error"])

    def test_a_label_is_found_by_its_slug_before_a_second_label_with_its_name(self):
        dup = label("Go-Kart", "manual", 5, 2)
        dup["Label"].update(Slug="go-kart-15223d5b", CustomSlug="go-kart-15223d5b")
        kart = label("Go Kart", "image", 40, 1)
        kart["Label"].update(Slug="go-kart", CustomSlug="go-kart")
        self.assertEqual(writes.find_label(photo("g1", labels=[dup, kart]), "Go-kart")["LabelID"], 1)
        self.assertIsNone(writes.find_label(photo("g1", labels=[dup]), "Go-kart"))   # nor by its name alone (D43)
        self.assertEqual(writes.find_label(photo("g1", labels=[dup]), label_id=2)["LabelID"], 2)


def twin(name, key, src="manual", uncertainty=2, label_id=None):
    """A label PhotoPrism made beside an existing one under another spelling: its slug is the other's plus a hash."""
    l = label(name, src, uncertainty, label_id)
    l["Label"].update(Slug=key, CustomSlug=key)
    return l


class MergeTest(PipelineCase):
    """D43: a duplicate of a label the model names is merged into it, and the merge undone."""

    def karts(self):
        """The photo's go-kart labels; the answer's parent, Vehicle, is left out."""
        return {k: v for k, v in self.labels().items() if "Kart" in k}

    def owned(self, uid="g1"):
        with contextlib.closing(store.connect(self.db_path)) as db:
            return pipeline.owned(db, uid)

    def test_a_failed_confirms_duplicate_is_merged_and_undone(self):
        self.listed(row("g1"), photos=[photo("g1", labels=[label("Go Kart", "caption", 15, 1),
                                                           twin("Go-Kart", "go-kart-15223d5b", label_id=2)])])
        self.answered("g1", KART)   # go-kart at uncertainty 3; the duplicate holds 2
        out = self.cli("apply")
        self.assertIn("merged: Go-Kart > Go-kart 1", out)
        self.assertEqual(self.karts(), {"Go Kart": ("manual", 2), "Go-Kart": ("manual", 100)})
        self.assertEqual([c[:2] for c in self.writes()][:2], [("POST", "/api/v1/photos/g1/label"),
                                                              ("PUT", "/api/v1/photos/g1/label/2")])
        self.assertEqual(self.writes()[0][2]["Name"], "Go Kart")
        self.assertNotIn("Go-Kart", [l["Name"] for l in self.pp.labels()])   # no photo shows it, so it isn't listed
        self.assertEqual(self.owned(), {"go-kart": 2, "vehicle": 3})
        self.cli("undo", "--uid", "g1", "--write")
        self.assertEqual(self.karts(), {"Go Kart": ("manual", 15), "Go-Kart": ("manual", 2)})
        self.assertEqual(self.owned(), {})

    def test_a_duplicate_made_without_the_list_is_merged_once_it_is_read(self):
        self.listed(row("g1"), row("g2"), photos=[photo("g1"), photo("g2", labels=[label("Go Kart", "manual", 5)])])
        self.answered("g1", KART)
        self.pp.fail("GET", "/api/v1/labels", ApiError(403, "GET", "/api/v1/labels"))
        self.cli("apply")
        self.assertEqual(self.karts(), {"Go-Kart": ("manual", 3)})   # the second label, counted as written (D42)
        self.assertEqual(self.owned(), {"go-kart": 3, "vehicle": 3})
        self.cli("apply", "--reapply")
        kart = self.pp.photos["g2"]["Labels"][0]["LabelID"]
        self.assertEqual({l["LabelID"]: l["Uncertainty"] for l in self.pp.photos["g1"]["Labels"]}[kart], 3)
        self.assertEqual(self.karts()["Go-Kart"], ("manual", 100))
        self.assertEqual(self.owned(), {"go-kart": 3, "vehicle": 3})
        merge_run = self.q("SELECT MAX(run) FROM writes WHERE op = 'merge_label'")[0][0]
        self.cli("undo", "--run", str(merge_run), "--write")
        self.assertEqual(self.karts(), {"Go-Kart": ("manual", 3)})
        self.assertEqual(self.owned(), {"go-kart": 3, "vehicle": 3})   # the duplicate is ours again, as before

    def test_a_merge_without_the_label_list_writes_nothing(self):
        self.listed(row("g1"), photos=[photo("g1", labels=[label("Go Kart", "caption", 15, 1),
                                                           twin("Go-Kart", "go-kart-15223d5b", label_id=2)])])
        self.answered("g1", KART)
        self.pp.fail("GET", "/api/v1/labels", ApiError(403, "GET", "/api/v1/labels"))
        self.cli("apply")
        self.assertIn("NotMerged", self.photo_row("g1")["apply_error"])
        self.assertEqual(self.writes(), [])
        self.assertEqual(self.karts(), {"Go Kart": ("caption", 15), "Go-Kart": ("manual", 2)})

    def test_a_duplicate_stays_until_its_label_holds_it(self):
        self.listed(row("g1"), photos=[photo("g1", labels=[label("Go Kart", "caption", 15, 1),
                                                           twin("Go-Kart", "go-kart-15223d5b", label_id=2)])])
        self.answered("g1", KART)
        self.pp.drop("POST", "/api/v1/photos/g1/label", times=6)
        self.cli("apply")
        self.assertIn("NotStored", self.photo_row("g1")["apply_error"])
        self.assertEqual(self.karts(), {"Go Kart": ("caption", 15), "Go-Kart": ("manual", 2)})
        self.cli("apply")
        self.assertEqual(self.karts(), {"Go Kart": ("manual", 2), "Go-Kart": ("manual", 100)})


    def test_a_merge_keeps_the_photos_keywords(self):   # a DELETE would strip those its name contains
        self.listed(row("g1"), row("g2"), photos=[
            photo("g1", labels=[twin("Go-Kart", "go-kart-15223d5b", "caption", 15, 2)], Keywords="kart, track",
                  KeywordsSrc="manual"),
            photo("g2", labels=[label("Go Kart", "manual", 5, 1)])])
        self.answered("g1", KART)
        self.cli("apply")
        self.assertEqual(self.karts(), {"Go Kart": ("manual", 3), "Go-Kart": ("caption", 100)})
        self.assertEqual(self.pp.photos["g1"]["Details"]["Keywords"], "kart, track")

    def test_a_duplicate_with_no_label_to_merge_into_stays(self):
        self.listed(row("g1"), photos=[photo("g1", labels=[twin("Go-Kart", "go-kart-15223d5b", label_id=2)])])
        self.answered("g1", KART)   # no photo shows Go Kart: PhotoPrism doesn't list it, so its spelling is unknown
        self.cli("apply")
        self.assertIn("lists no label Go-kart", self.photo_row("g1")["apply_error"])
        self.assertEqual(self.writes(), [])

    def test_a_merge_never_hides_the_last_copy_of_a_label(self):
        p = photo("g1", labels=[label("Go Kart", "caption", 15, 1), twin("Go-Kart", "go-kart-15223d5b", label_id=2)])
        self.pp.add(p)
        with contextlib.closing(store.connect(self.db_path)) as db:
            log = writes.Log(db, 1, "g1", None, "rules")
            merge = {"op": "merge_label", "name": "Go-Kart", "id": 2, "src": "manual", "uncertainty": 2,
                     "into": "Go-kart"}
            with self.assertRaises(writes.NotMerged):   # Go Kart is at 15, so the photo would lose a label at 2
                writes.retire_label(self.pp, log, "g1", p, merge)
            self.assertEqual(db.execute("SELECT COUNT(*) FROM writes").fetchone()[0], 0)
        self.assertEqual(self.writes(), [])


class UndoTest(PipelineCase):
    def setUp(self):
        super().setUp()
        self.listed(row("g1"), photos=[gull_photo()])
        self.answered("g1")
        self.cli("apply")
        self.pp.calls.clear()

    def restored(self):
        b, p = gull_photo(), self.pp.photos["g1"]
        self.assertEqual({l["Label"]["Name"]: l["Uncertainty"] for l in p["Labels"] if l["Uncertainty"] < 100},
                         {l["Label"]["Name"]: l["Uncertainty"] for l in b["Labels"]})
        self.assertEqual((p["Caption"], p["CaptionSrc"]), ("sdr", "meta"))
        self.assertEqual({k: v for k, v in p["Details"].items() if k != "PhotoID"},
                         {k: v for k, v in b["Details"].items() if k != "PhotoID"})

    def test_undo_restores_the_photo(self):
        self.cli("undo", "--uid", "g1", "--write")
        self.restored()
        self.assertEqual(self.labels()["Portrait"], ("manual", 10))   # the API can't give back the source
        self.assertEqual(self.q("SELECT COUNT(*) FROM writes WHERE undone_at IS NULL")[0][0], 0)
        self.assertIn("undone", self.photo_row("g1")["apply_error"])

    def test_undo_takes_the_uid_as_photoprism_shows_it(self):
        self.cli("undo", "--uid", "G1", "--write")
        self.restored()

    def test_undo_after_two_runs_restores_the_photo(self):
        self.answered("g1", dict(ANSWER, labels=[{"name": "pier", "confidence": 0.95}]))
        self.cli("apply")
        self.assertEqual(self.labels()["Bird"], ("manual", 100))   # confirmed by run 2, retired by run 3
        out = self.cli("undo", "--run", "2", "--write")
        self.assertIn("rewritten by run 3", out)
        self.cli("undo", "--uid", "g1", "--write")
        self.restored()

    def test_undo_takes_writes_that_landed_without_an_answer(self):
        self.answered("g1", dict(ANSWER, notes="Other notes."))
        self.pp.fail("PUT", "/api/v1/photos/g1", ApiError(502, "PUT", "/x"), times=6, after=True)
        self.cli("apply")
        self.assertEqual(self.pp.photos["g1"]["Details"]["Notes"], "Other notes.")
        self.cli("undo", "--uid", "g1", "--write")
        self.restored()

    def test_undo_removes_labels_linked_from_the_caption(self):
        self.pp.label_ids.setdefault("wood", 999)
        self.answered("g1", dict(ANSWER, caption="A gull on wood."))
        self.cli("apply")
        self.assertEqual(self.labels()["Wood"], ("caption", 15))
        self.cli("undo", "--uid", "g1", "--write")
        self.restored()

    def test_an_undone_photo_is_redone_only_on_request(self):
        self.cli("undo", "--uid", "g1", "--write")
        self.pp.calls.clear()
        self.cli("apply")
        self.assertEqual(self.writes(), [])
        self.cli("apply", "--reapply", "--uid", "g1")
        self.assertEqual(self.pp.photos["g1"]["CaptionSrc"], "vision")
        self.assertEqual(self.labels()["Portrait"], ("manual", 100))   # still ours to retire

    def test_later_edits_are_left_alone(self):
        p = self.pp.photos["g1"]
        p.update(Caption="Typed by hand", CaptionSrc="manual")
        p["Details"]["Keywords"] = "grandma"
        next(l for l in p["Labels"] if l["Label"]["Name"] == "Gull")["Uncertainty"] = 0
        out = self.cli("undo", "--run", "2", "--write")
        for note in ("Caption changed since", "keywords changed since the run", "label Gull changed since"):
            self.assertIn(note, out)
        self.assertEqual((p["Caption"], p["Details"]["Keywords"], p["Details"]["Subject"]),
                         ("Typed by hand", "grandma", "Lakeside 2010"))
        self.assertIn("Gull", self.labels())

    def test_a_failed_undo_step_stays_to_do(self):
        self.pp.fail("PUT", "/api/v1/photos/g1", ApiError(403, "PUT", "/x"))
        out = self.cli("undo", "--uid", "g1", "--write")
        self.assertIn("FAILED", out)
        self.assertEqual(self.q("SELECT COUNT(*) FROM writes WHERE undone_at IS NOT NULL")[0][0], 0)   # the text
        self.cli("undo", "--uid", "g1", "--write")   # step was first, and the photo's later steps waited for it
        self.restored()

    def test_without_write_nothing_changes(self):
        out = self.cli("undo", "--uid", "g1")
        self.assertIn("dry run", out)
        self.assertEqual((self.writes(), self.access[-1]), ([], "read"))
        self.assertEqual(self.q("SELECT COUNT(*) FROM writes WHERE undone_at IS NOT NULL")[0][0], 0)

    def test_needs_a_selection(self):
        with self.assertRaises(SystemExit):
            self.cli("undo", "--write")


class UndoSafetyTest(PipelineCase):
    def setUp(self):
        super().setUp()
        self.listed(row("g1"), photos=[gull_photo()])
        self.answered("g1")
        self.cli("apply")

    def run_id(self, cmd="apply", nth=-1):
        return [r["id"] for r in self.q("SELECT id FROM runs WHERE cmd = ? ORDER BY id", cmd)][nth]

    def test_an_undo_write_that_didnt_store_is_retried(self):
        self.pp.drop("PUT", "/api/v1/photos/g1")
        self.cli("undo", "--uid", "g1", "--write")
        self.assertEqual((self.pp.photos["g1"]["Caption"], self.sleeps), ("sdr", [2]))

    def test_a_photo_waits_whole_for_a_later_run(self):
        first = self.run_id()
        self.answered("g1", dict(ANSWER, labels=[{"name": "pier", "confidence": 0.95}]))
        self.cli("apply")
        self.pp.calls.clear()
        out = self.cli("undo", "--run", str(first), "--write")
        self.assertIn(f"rewritten by run {self.run_id()}", out)
        self.assertEqual(self.writes(), [])

    def test_keywords_a_person_added_survive_an_undo(self):
        self.pp.photos["g1"]["Details"]["Keywords"] = "bird, gull, lakeside, sea"
        self.cli("undo", "--uid", "g1", "--write")
        self.assertIn("gull", self.pp.photos["g1"]["Details"]["Keywords"])

    def test_keywords_are_left_alone_when_a_killed_run_left_them_unknown(self):
        self.sql("UPDATE writes SET new = 'null' WHERE op = 'keywords'")
        out = self.cli("undo", "--uid", "g1", "--write")
        self.assertIn("keywords changed since the run", out)
        self.assertIn("lakeside", self.pp.photos["g1"]["Details"]["Keywords"])

    def test_keywords_a_failed_undo_stripped_come_back_with_the_next(self):
        self.answered("g1", dict(ANSWER, labels=ANSWER["labels"] + [{"name": "sea", "confidence": 0.95}]))
        self.cli("apply")   # Sea added; undoing it strips "sea" from Keywords
        original, call, fails = self.pp.photos["g1"]["Details"]["Keywords"], self.pp.call, [6]

        def put_fails(method, path, params=None, body=None, **kw):   # the keywords' own PUT, all its tries
            if method == "PUT" and ((body or {}).get("Details") or {}).get("Keywords") == original and fails[0]:
                fails[0] -= 1
                raise ApiError(500, method, path)
            return call(method, path, params=params, body=body, **kw)
        with mock.patch.object(self.pp, "call", put_fails):
            self.assertIn("FAILED", self.cli("undo", "--run", str(self.run_id()), "--write"))
        self.cli("undo", "--run", str(self.run_id()), "--write")
        self.assertEqual(self.pp.photos["g1"]["Details"]["Keywords"], "bird, lakeside, sea")

    def test_a_library_wide_reapply_leaves_undone_photos_alone(self):
        self.cli("undo", "--uid", "g1", "--write")
        self.pp.calls.clear()
        self.cli("apply", "--reapply")
        self.assertEqual(self.writes(), [])
        self.cli("apply", "--reapply", "--uid", "g1")
        self.assertEqual(self.pp.photos["g1"]["CaptionSrc"], "vision")
        self.assertIsNone(self.photo_row("g1")["undone_run"])


class SubjectLinkTest(PipelineCase):
    def lakeside(self):
        self.pp.label_ids["lakeside"] = 990
        p = gull_photo()
        p["Labels"].append(label("Lakeside", "subject", 20, 990))
        self.listed(row("g1"), photos=[p])
        self.answered("g1")

    def test_the_files_subject_link_stays_through_apply_and_undo(self):
        self.lakeside()
        self.cli("apply")
        self.assertEqual(self.labels()["Lakeside"], ("subject", 20))   # our D24 keyword finds it on the photo
        self.cli("undo", "--uid", "g1", "--write")
        self.assertEqual(self.labels()["Lakeside"], ("subject", 20))

    def test_a_label_the_files_subject_linked_comes_back_with_undo(self):
        self.pp.unlink_on_save = True   # as a rescan does
        self.pp.label_ids["lakeside"] = 990
        p = gull_photo()
        p["Labels"].append(label("Lakeside", "subject", 20, 990))
        self.listed(row("g1"), photos=[p])
        self.answered("g1")
        self.cli("apply")
        self.assertEqual(self.labels()["Lakeside"], ("keyword", 25))   # the D24 keyword linked it again
        self.cli("undo", "--uid", "g1", "--write")
        shown = {l["Label"]["Name"]: l["Uncertainty"] for l in self.pp.photos["g1"]["Labels"] if l["Uncertainty"] < 100}
        self.assertEqual(shown, {"Portrait": 10, "Bird": 30, "Boat": 25, "Beach": 20, "Lakeside": 20})


class InferSafetyTest(InferTest):
    def test_items_failing_while_the_server_answers_stop_the_run(self):
        self.photos(*(f"p{i}" for i in range(8)))
        self.replies += [RuntimeError("HTTP 400: image not supported")] * 8
        out = self.cli("infer")
        self.assertIn("5 items failed in a row", out)
        self.assertEqual(len(self.asked), 5)

    def test_items_that_failed_before_failing_again_dont_stop_the_run(self):
        self.photos(*(f"p{i}" for i in range(8)))
        self.sql("UPDATE photos SET infer_tries = 1 WHERE uid != 'p7'")
        self.replies += [RuntimeError("HTTP 400: image not supported")] * 20
        out = self.cli("infer")
        self.assertNotIn("in a row", out)
        self.assertEqual(len(self.asked), 7 * 2 + 3)   # each asked again until it has failed three times
        self.assertEqual(self.photo_row("p0")["infer_tries"], 3)

    def test_a_bad_answer_is_asked_again_once_the_list_is_done(self):
        self.photos("p1", "p2")
        self.replies.append((None, "{broken", 1.0))
        out = self.cli("infer")
        self.assertIn("'asked again': 1", out)
        self.assertEqual([r["uid"] for r in self.q("SELECT uid FROM answers ORDER BY id")], ["p1", "p2", "p1"])
        self.assertEqual((self.photo_row("p1")["infer_tries"], self.photo_row("p1")["answer_id"] is None), (0, False))

    def test_a_bad_answer_is_asked_again_before_the_rest_once_it_is_due(self):
        self.photos("p1", "p2", "p3")
        self.replies += [(None, "{broken", 1.0)]
        with mock.patch.object(pipeline, "RETRY_AFTER", 0):
            self.cli("infer")
        self.assertEqual([r["uid"] for r in self.q("SELECT uid FROM answers ORDER BY id")], ["p1", "p1", "p2", "p3"])

    def test_a_bad_answer_waits_while_there_is_other_work(self):
        self.photos("p1", "p2", "p3")
        self.replies += [(None, "{broken", 1.0)]
        self.cli("infer")
        self.assertEqual([r["uid"] for r in self.q("SELECT uid FROM answers ORDER BY id")], ["p1", "p2", "p3", "p1"])

    def test_an_item_a_down_server_failed_is_not_asked_again(self):
        self.photos("p1", "p2")
        self.replies.append(ConnectionRefusedError())
        with mock.patch.object(pipeline.model, "up", side_effect=[True, False] + [True] * 10):
            self.cli("infer")
        self.assertEqual([r["uid"] for r in self.q("SELECT uid FROM answers ORDER BY id")], ["p1", "p2"])
        self.assertEqual((self.photo_row("p1")["infer_tries"], self.photo_row("p1")["answer_id"]), (0, None))

    def test_a_confidence_written_as_a_string_is_stored_as_a_number(self):
        self.photos("p1")
        written = ANSWER | {"labels": [{"name": "seagull", "confidence": "0.97"}]}
        self.replies.append((written, json.dumps(written), 3.0))
        self.cli("infer")
        a = self.q("SELECT * FROM answers")[0]
        self.assertEqual((a["valid"], json.loads(a["answer"])["labels"]), (1, [{"name": "seagull", "confidence": 0.97}]))

    def test_a_missing_frames_folder_sends_the_video_back_to_frames(self):
        self.listed(row("v1", type="video", files=[video_file("v1")]), photos=[photo("v1")])
        self.sql("UPDATE photos SET frames_dir = 'v1-frames' WHERE uid = 'v1'")
        self.cli("infer")
        r = self.photo_row("v1")
        self.assertEqual((r["frames_dir"], r["infer_tries"], len(self.asked)), (None, 0, 0))

    def test_a_hidden_photo_is_fetched_as_hidden(self):
        self.listed(row("h1", hidden=True), photos=[photo("h1", quality=-1)])
        self.cli("infer")
        self.assertIsNotNone(self.photo_row("h1")["answer_id"])


class ListSafetyTest(PipelineCase):
    def test_unsafe_names_from_photoprism_never_reach_the_store(self):
        out = self.listed(row("ok1"), row("../../evil"), row("ok2", hash="a/b"))
        self.assertIn("'unsafe name, skipped': 2", out)
        self.assertEqual([r["uid"] for r in self.q("SELECT uid FROM photos")], ["ok1"])


class RollTest(PipelineCase):
    def setUp(self):
        super().setUp()
        self.asked = []
        for name, value in (("up", mock.Mock(return_value=True)), ("ready", mock.Mock(return_value=True)),
                            ("ask", mock.Mock(side_effect=lambda t, i: self.asked.append(t) or (ANSWER, "{}", 1.0)))):
            p = mock.patch.object(pipeline.model, name, value)
            p.start()
            self.addCleanup(p.stop)
        self.listed(row("sep", taken="2026-09-10T10:00:00Z"), row("aug", taken="2026-08-10T10:00:00Z"),
                    row("jul", taken="2026-07-10T10:00:00Z"), photos=[photo("sep"), photo("aug"), photo("jul")])

    def test_months_go_newest_first_each_applied_before_the_next(self):
        self.cli("roll", "--write", "--from", "2026-08")
        self.assertEqual(len(self.asked), 2)
        runs = [(r["id"], r["cmd"], json.loads(r["args"]).get("taken")) for r in self.q("SELECT * FROM runs WHERE cmd != 'list'")]
        applied = [(i, m) for i, c, m in runs if c == "apply"]
        self.assertEqual([m for _, m in applied], ["2026-08", "2026-07"])
        for i, m in applied:   # a month is written only after its infer
            self.assertLess(next(j for j, c, mm in runs if c == "infer" and mm == m), i)
        self.assertEqual([self.pp.photos[u]["CaptionSrc"] for u in ("sep", "aug", "jul")], ["", "vision", "vision"])

    def test_a_model_server_that_comes_back_is_waited_for(self):
        pipeline.model.up.side_effect = [False] + [True] * 20
        with mock.patch("time.sleep") as sleep:
            out = self.cli("roll", "--write", "--from", "2026-09")
        self.assertNotIn("roll: stopped", out)
        self.assertEqual(sleep.call_count, pipeline.MODEL_WAIT // 5)
        self.assertEqual(self.pp.photos["sep"]["CaptionSrc"], "vision")

    def test_a_model_server_that_answers_its_pings_wrong_is_waited_for(self):
        pipeline.model.ready.side_effect = [False] + [True] * 20
        with mock.patch("time.sleep") as sleep:
            out = self.cli("roll", "--write", "--from", "2026-09")
        self.assertNotIn("roll: stopped", out)
        self.assertEqual(sleep.call_count, pipeline.MODEL_WAIT // 5)
        self.assertEqual(self.pp.photos["sep"]["CaptionSrc"], "vision")

    def test_a_stop_ends_the_roll_after_the_current_stage(self):
        open(os.path.join(self.dir, "STOP"), "w").close()
        out = self.cli("roll", "--write")
        self.assertIn("months written: none; stopped (STOP file)", out)
        self.assertEqual(self.writes(), [])

    def test_refused_writes_rest_and_the_month_is_tried_again_while_infer_goes_on(self):
        rested = threading.Event()

        def sleep(secs):   # PhotoPrism takes writes again during the rest
            if secs == 5:
                self.pp.failures.clear()
                rested.set()

        def ask(text, images):
            self.asked.append(text)
            if len(self.asked) == 2:   # infer is still on July when August's writes are refused
                rested.wait(5)
            return ANSWER, "{}", 1.0

        pipeline.model.ask.side_effect = ask
        self.pp.fail("PUT", "/api/v1/photos/aug", ApiError(500, "PUT", "/x"), times=1000)
        with mock.patch.object(pipeline, "FAILS_IN_A_ROW", 1), mock.patch("time.sleep", side_effect=sleep):
            out = self.cli("roll", "--write", "--from", "2026-08")
        self.assertIn("months written: 2026-08, 2026-07\n", out)
        self.assertEqual([self.pp.photos[u]["CaptionSrc"] for u in ("aug", "jul")], ["vision", "vision"])
        applies = [json.loads(r["args"])["taken"] for r in self.q("SELECT * FROM runs WHERE cmd = 'apply'")]
        self.assertEqual(applies, ["2026-08", "2026-08", "2026-07"])

    def test_once_infer_is_done_writes_photoprism_keeps_refusing_are_left(self):
        self.pp.fail("PUT", "/api/v1/photos/aug", ApiError(500, "PUT", "/x"), times=10000)
        with mock.patch.object(pipeline, "FAILS_IN_A_ROW", 1):
            out = self.cli("roll", "--write", "--from", "2026-08")
        self.assertEqual(len(self.asked), 2)
        self.assertIn("months written: none; refused by PhotoPrism, left to a later apply: 2026-08, 2026-07\n", out)
        self.assertEqual([self.pp.photos[u]["CaptionSrc"] for u in ("aug", "jul")], ["", ""])
        self.assertGreaterEqual(self.sleeps.count(5), pipeline.REFUSED_TRIES * pipeline.REFUSED_WAIT // 5)


class RollFramesTest(FramesCase):
    def setUp(self):
        super().setUp()
        self.video_picked, self.waited, self.stop_at, self.pick_secs = threading.Event(), [], None, 0
        for name, value in (("up", mock.Mock(return_value=True)), ("ready", mock.Mock(return_value=True)),
                            ("ask", mock.Mock(side_effect=self.ask))):
            p = mock.patch.object(pipeline.model, name, value)
            p.start()
            self.addCleanup(p.stop)

    def fake_pick(self, *a, **kw):
        self.video_picked.set()
        threading.Event().wait(self.pick_secs)
        return super().fake_pick(*a, **kw)

    def ask(self, text, images):
        self.waited.append(self.video_picked.wait(5))   # frames picked in infer's own thread come only after this
        if len(self.waited) == self.stop_at:
            open(os.path.join(self.dir, "STOP"), "w").close()
        return ANSWER, "{}", 1.0

    def months(self, *specs):
        self.listed(*(row(uid, taken=f"{m}-10T10:00:00Z", **({"type": "video", "files": [video_file(uid)]} if v else {}))
                      for uid, m, v in specs), photos=[photo(uid) for uid, _, _ in specs])

    def test_the_next_months_frames_are_picked_while_this_month_is_inferred(self):
        self.months(("aug", "2026-08", False), ("jul", "2026-07", True))
        self.cli("roll", "--write")
        self.assertEqual(self.waited, [True, True])
        self.assertEqual([self.pp.photos[u]["CaptionSrc"] for u in ("aug", "jul")], ["vision", "vision"])

    def test_after_infer_until_frames_and_writes_go_on(self):
        self.months(("aug", "2026-08", False), ("jul", "2026-07", True), ("jun", "2026-06", True),
                    ("may", "2026-05", True))
        now = [datetime.datetime(2026, 10, 30, 9, 0)]
        clock = mock.Mock(timedelta=datetime.timedelta, datetime=mock.Mock(now=lambda: now[0]))

        def ask(text, images):   # 09:20 passes while August is answered
            now[0] = datetime.datetime(2026, 10, 30, 9, 30)
            return ANSWER, "{}", 1.0

        pipeline.model.ask.side_effect = ask
        with mock.patch.object(pipeline, "datetime", clock):
            out = self.cli("roll", "--write", "--infer-until", "09:20")
        self.assertEqual(pipeline.model.ask.call_count, 1)
        self.assertEqual(sorted(uid for uid, _, _ in self.picked), ["jul", "jun", "may"])
        self.assertEqual(self.pp.photos["aug"]["CaptionSrc"], "vision")
        self.assertIn("infer: {'ok': 1}; stopped: its own stop at 09:20", out)
        self.assertIn("roll: months written: 2026-08\n", out)

    def test_a_stop_in_infer_ends_the_frames_ahead_of_it_too(self):
        self.months(("aug", "2026-08", False), ("jul", "2026-07", True), ("jun", "2026-06", True),
                    ("may", "2026-05", True))
        self.stop_at, self.pick_secs = 1, 0.5   # infer stops while the next month's video is being picked
        out = self.cli("roll", "--write")
        self.assertIn("months written: none; stopped (STOP file)", out)
        self.assertEqual([r["cmd"] for r in self.q("SELECT * FROM runs WHERE cmd != 'list' AND ended IS NULL")], [])
        self.assertEqual(self.picked[0][0], "jul")
        self.assertEqual(len(self.picked), 1)


class ImportStatusTest(PipelineCase):
    def test_import_skips_what_it_cannot_or_should_not_store(self):
        self.listed(row("p1"), row("p2"), row("v1", type="video", files=[video_file("v1")]))
        self.answered("p2")
        path = os.path.join(self.dir, "gold.jsonl")
        with open(path, "w", encoding="utf-8") as f:
            for r in ({"uid": "p1", "valid": True, "answer": ANSWER, "size": 1280, "prompt": "p3"},
                      {"uid": "p2", "valid": True, "answer": ANSWER}, {"uid": "zz", "valid": True, "answer": ANSWER},
                      {"uid": "v1", "valid": False}, {"uid": "p1", "valid": True, "answer": {"labels": "x"}},
                      {"uid": "v1", "valid": True, "answer": ANSWER}):
                f.write(json.dumps(r) + "\n")
        out = self.cli("import", path)
        for part in ("'imported': 2", "'already answered': 1", "'not listed': 1", "'no valid answer': 2"):
            self.assertIn(part, out)
        a = self.q("SELECT a.size, a.prompt, a.hash FROM answers a JOIN photos p ON p.answer_id = a.id WHERE p.uid='p1'")
        self.assertEqual(tuple(a[0]), (1280, "p3", "p1-hash"))

    def test_status_reports_every_stage(self):
        self.listed(row("p1"), row("v1", type="video", files=[video_file("v1")]), photos=[photo("p1")])
        self.answered("p1")
        self.cli("apply")
        with mock.patch.object(pipeline.rules, "version", return_value="changed"):
            out = self.cli("status")
        for part in ("listed: 2", "frames: 0 done", "infer: 1 answered", "apply: 1 applied (1 under older rules)",
                     "writes: done"):
            self.assertIn(part, out)

    def test_status_pace_is_the_time_between_answers_within_a_run(self):
        self.listed(row("p1"), row("p2"), photos=[photo("p1"), photo("p2")])
        for run, times in ((100, ("10:00:00", "10:00:02", "10:00:04")), (101, ("12:00:00", "12:00:02"))):
            self.sql("INSERT INTO runs(id, cmd) VALUES (?, 'infer')", run)
            for t in times:   # two calls at a time: 4 s each, an answer every 2 s
                self.sql("INSERT INTO answers(uid, run, at, secs, valid) VALUES ('x', ?, ?, 4, 1)", run, f"2026-10-30T{t}")
        self.assertIn("2.00 s per item lately", self.cli("status"))


if __name__ == "__main__":
    unittest.main()
