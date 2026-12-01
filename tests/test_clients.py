"""The PhotoPrism and model clients, the store, the frames helpers, the request and the listing."""
import contextlib, http.server, io, json, os, sqlite3, subprocess, threading, time, unittest
from unittest import mock
import truststore
from classifier import frames, inventory, model, ppapi, prompt, store
from tests.fakes import FakePhotoPrism, photo, row, tempdir, video_file


class PhotoPrismClientTest(unittest.TestCase):
    def setUp(self):
        self.dir = tempdir(self)
        p = mock.patch.object(ppapi, "LOCAL", self.dir)
        p.start()
        self.addCleanup(p.stop)
        self.env = {"PHOTOPRISM_URL": "https://pp.example/", "PHOTOPRISM_READ_CLIENT_ID": "id",
                    "PHOTOPRISM_READ_CLIENT_SECRET": "secret"}
        self.sent = []

    def client(self, responses):
        pp = ppapi.PhotoPrism("read", env=self.env)

        def send(method, path, data=None, headers=None, raw=False, limit=None, timeout=120):
            self.sent.append((method, path, data, headers))
            r = responses.pop(0)
            if isinstance(r, Exception):
                raise r
            return r, {}
        pp._send = send
        return pp

    def cache(self, **kw):
        os.makedirs(os.path.join(self.dir, "state"), exist_ok=True)
        with open(os.path.join(self.dir, "state", "token-read.json"), "w") as f:
            json.dump({"client_id": "id", "access_token": "cached", "expires": time.time() + 86400} | kw, f)

    def test_load_env(self):
        path = os.path.join(self.dir, "pp.env")
        with open(path, "w", encoding="utf-8") as f:
            f.write("# comment\nPHOTOPRISM_URL = https://x\n\nKEY=a=b\n")
        self.assertEqual(ppapi.load_env(path), {"PHOTOPRISM_URL": "https://x", "KEY": "a=b"})

    def test_missing_client_is_refused(self):
        with self.assertRaises(SystemExit):
            ppapi.PhotoPrism("write", env=self.env)

    def test_token_is_fetched_once_and_cached_on_disk(self):
        pp = self.client([{"access_token": "t1", "expires_in": 86400, "scope": "photos read"}, {"ok": 1}, {"ok": 2}])
        pp.get("/api/v1/photos", count=1)
        pp.get("/api/v1/photos", count=2)
        self.assertEqual([s[1] for s in self.sent], ["/api/v1/oauth/token", "/api/v1/photos?count=1",
                                                     "/api/v1/photos?count=2"])
        self.assertEqual(self.sent[1][3]["Authorization"], "Bearer t1")
        self.assertIn(b"client_secret=secret", self.sent[0][2])
        self.client([{"ok": 3}]).get("/api/v1/photos")
        self.assertEqual(self.sent[-1][3]["Authorization"], "Bearer t1")   # from the cache file

    def test_a_cached_token_is_renewed_an_hour_early_and_only_for_its_client(self):
        for cached in ({"expires": time.time() + 1800}, {"client_id": "another"}):
            self.cache(**cached)
            self.client([{"access_token": "new", "expires_in": 86400}, {"ok": 1}]).get("/x")
            self.assertEqual(self.sent[-1][3]["Authorization"], "Bearer new")

    def test_401_renews_the_token_once_and_a_second_raises(self):
        pp = self.client([{"access_token": "t1", "expires_in": 86400}, ppapi.ApiError(401, "GET", "/x"),
                          {"access_token": "t2", "expires_in": 86400}, {"ok": 1}])
        self.assertEqual(pp.get("/x"), {"ok": 1})
        self.assertEqual(self.sent[-1][3]["Authorization"], "Bearer t2")
        pp = self.client([ppapi.ApiError(401, "PUT", "/x"), {"access_token": "t3", "expires_in": 86400},
                          ppapi.ApiError(401, "PUT", "/x")])
        with self.assertRaises(ppapi.ApiError):
            pp.call("PUT", "/x", body={})

    def test_other_errors_are_raised(self):
        pp = self.client([{"access_token": "t1", "expires_in": 86400}, ppapi.ApiError(403, "PUT", "/x", b"denied")])
        with self.assertRaises(ppapi.ApiError) as e:
            pp.call("PUT", "/x", body={"a": 1})
        self.assertEqual(e.exception.status, 403)
        self.assertEqual((self.sent[-1][2], self.sent[-1][3]["Content-Type"]), (b'{"a": 1}', "application/json"))

    def test_tokens_are_redacted_from_errors(self):
        e = str(ppapi.ApiError(500, "GET", "/api/v1/t/abc123/s3cret/fit_1280?x=1",
                               b"see /api/v1/dl/abc?t=s3cret and /api/v1/t/h/s3cret/fit_720"))
        self.assertNotIn("s3cret", e)
        self.assertIn("/api/v1/t/abc123/<token>/fit_1280", e)

    def test_view_and_thumb(self):
        pp = self.client([{"access_token": "t", "expires_in": 86400}, [], [{"Thumbs": {"fit_1280": {"src": "/t/x"}}}],
                          b"\xff\xd8 jpeg"])
        self.assertIsNone(pp.view("u1"))
        self.assertEqual(pp.thumb("u2", hidden=True), b"\xff\xd8 jpeg")
        self.assertIn("hidden=true", self.sent[2][1])
        pp = self.client([[]])
        with self.assertRaises(LookupError):
            pp.thumb("gone")

    def test_a_placeholder_icon_is_no_thumbnail(self):
        pp = self.client([{"access_token": "t", "expires_in": 86400}, [{"Thumbs": {"fit_1280": {"src": "/t/x"}}}],
                          b'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24"></svg>'])
        with self.assertRaises(ppapi.NoThumbnail):
            pp.thumb("u3")

    def test_tls_is_checked_by_the_operating_system(self):
        self.assertIsInstance(ppapi.TLS, truststore.SSLContext)


class PhotoPrismTransportTest(unittest.TestCase):
    """The real _send against a local server: the token goes only to PHOTOPRISM_URL, and redirects are refused."""

    def setUp(self):
        self.seen = []
        case = self

        class Handler(http.server.BaseHTTPRequestHandler):
            def do_GET(self):
                case.seen.append((self.path, self.headers.get("Authorization")))
                if self.path == "/moved":
                    self.send_response(302)
                    self.send_header("Location", "http://127.0.0.2:9/stolen")
                    self.end_headers()
                    return
                self.send_response(200)
                self.end_headers()
                self.wfile.write(b"{}")

            def log_message(self, *a):
                pass
        self.server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.addCleanup(self.server.server_close)
        self.addCleanup(self.server.shutdown)
        port = self.server.server_address[1]
        self.pp = ppapi.PhotoPrism("read", env={"PHOTOPRISM_URL": f"http://127.0.0.1:{port}",
                                                "PHOTOPRISM_READ_CLIENT_ID": "i", "PHOTOPRISM_READ_CLIENT_SECRET": "s"})
        self.pp.token = lambda renew=False: "SECRET"
        self.other = f"http://localhost:{port}"

    def test_the_token_goes_only_to_photoprism(self):
        self.pp.get("/api/v1/photos")
        self.pp.fetch(self.other + "/api/v1/t/h/preview/fit_1280")
        self.assertEqual(self.seen, [("/api/v1/photos", "Bearer SECRET"), ("/api/v1/t/h/preview/fit_1280", None)])

    def test_redirects_are_refused(self):
        with self.assertRaises(ppapi.ApiError) as e:
            self.pp.get("/moved")
        self.assertEqual((e.exception.status, len(self.seen)), (302, 1))


class ModelTest(unittest.TestCase):
    def reply(self, content):
        body = json.dumps({"choices": [{"message": {"content": content}}]}).encode()
        r = mock.MagicMock()
        r.__enter__.return_value = io.BytesIO(body)
        return r

    def test_answer_is_parsed_from_the_reply(self):
        with mock.patch.object(model.urllib.request, "urlopen", return_value=self.reply('x {"caption": "A dog."} y')) as u:
            answer, raw, secs = model.ask("text", ["b64"])
        self.assertEqual(answer, {"caption": "A dog."})
        body = json.loads(u.call_args.args[0].data)
        self.assertEqual((body["temperature"], body["response_format"]["type"]), (0, "json_schema"))
        self.assertEqual(body["messages"][0]["content"][1]["image_url"]["url"], "data:image/jpeg;base64,b64")
        self.assertEqual(u.call_args.kwargs["timeout"], 600)

    def test_extra_fields_go_along_but_never_replace_the_request_s_own(self):
        extra = {"reasoning_effort": "none", "temperature": 1, "model": "other"}
        with mock.patch.object(model, "EXTRA", extra), \
                mock.patch.object(model.urllib.request, "urlopen", return_value=self.reply("{}")) as u:
            model.ask("text", [])
        body = json.loads(u.call_args.args[0].data)
        self.assertEqual((body["reasoning_effort"], body["temperature"], body["model"]), ("none", 0, model.NAME))

    def test_a_reply_the_server_cut_off_says_so_in_the_raw_reply(self):
        body = {"choices": [{"message": {"content": '{"caption": '}, "finish_reason": "length"}],
                "usage": {"completion_tokens": 3000}}
        r = mock.MagicMock()
        r.__enter__.return_value = io.BytesIO(json.dumps(body).encode())
        with mock.patch.object(model.urllib.request, "urlopen", return_value=r):
            answer, raw, _ = model.ask("text", [])
        self.assertEqual((answer, raw), (None, '[finish_reason: length, 3000 tokens] {"caption": '))

    def test_broken_json_gives_none(self):
        with mock.patch.object(model.urllib.request, "urlopen", return_value=self.reply('{"caption": ')):
            self.assertIsNone(model.ask("text", [])[0])

    def test_up(self):
        with mock.patch.object(model.urllib.request, "urlopen", side_effect=OSError("refused")):
            self.assertFalse(model.up())

    def test_a_ping_wants_red_and_five(self):
        for content, ok in (('{"colour": "Red", "sum": 5}', True), ('{"colour": "blue", "sum": 5}', False),
                            ('{"colour": "red", "sum": 6}', False), ('{"colour": "red", ', False), ("", False)):
            with mock.patch.object(model.urllib.request, "urlopen", return_value=self.reply(content)) as u:
                self.assertEqual(model.ping(), ok, content)
        url = json.loads(u.call_args.args[0].data)["messages"][0]["content"][1]["image_url"]["url"]
        self.assertTrue(url.startswith("data:image/png;base64,iVBORw0KGgo"))
        with mock.patch.object(model.urllib.request, "urlopen", side_effect=OSError("refused")):
            self.assertFalse(model.ping())

    def test_ready_after_two_right_rounds_in_a_row(self):
        pings = iter([True, False, True, True, True, True])   # rounds of two: wrong, right, right
        with mock.patch.object(model, "ping", side_effect=lambda: next(pings)),                 mock.patch.object(model.time, "sleep") as sleep:
            self.assertTrue(model.ready(2))
        self.assertEqual((sleep.call_count, next(pings, None)), (1, None))

    def test_not_ready_while_every_round_is_wrong(self):
        with mock.patch.object(model, "ping", return_value=False), mock.patch.object(model.time, "sleep") as sleep:
            self.assertFalse(model.ready(3))
        self.assertEqual(sleep.call_count, model.READY_ROUNDS)


class PromptTest(unittest.TestCase):
    def test_context(self):
        self.assertEqual(prompt.context_for({}), "")
        line = prompt.context_for({"taken": "2024-07-03T10:00:00Z", "takenSrc": "meta", "placeSrc": "meta",
                                   "place": "Millbrook, Northland"})
        self.assertIn("taken July 2024 in Millbrook, Northland.", line)
        self.assertEqual(prompt.context_for({"taken": "2024-07-03", "takenSrc": "estimate"}), "")
        self.assertEqual(prompt.context_for({"taken": "1975-01-01", "takenSrc": "meta"}), "")   # scans
        self.assertIn("in Riverton", prompt.context_for({"placeSrc": "estimate", "city": "Riverton"}))

    def test_request(self):
        text, b64 = prompt.request([b"jpeg"], "Context.\n")
        self.assertTrue(text.startswith("Context.\nDescribe this photo"))
        self.assertEqual(b64, ["anBlZw=="])
        text, b64 = prompt.request([b"a", b"b"], "", [0, 75.5])
        self.assertIn("2 frames, in order, from one video (frame 1 at 0:00, frame 2 at 1:15)", text)
        self.assertIn('{"labels"', text)

    def test_check(self):
        good = {"labels": [{"name": "dog", "confidence": 0.9}], "caption": "", "subject": "", "notes": ""}
        self.assertEqual(prompt.check(good), "")
        for bad in (None, [], good | {"labels": "dog"}, good | {"caption": 1}, good | {"notes": None},
                    good | {"labels": ["dog"]}, good | {"labels": [{"name": 3, "confidence": 1}]},
                    good | {"labels": [{"name": "dog", "confidence": "high"}]},
                    good | {"labels": [{"name": "dog", "confidence": True}]},
                    good | {"labels": [{"name": "dog", "confidence": float("inf")}]}):
            self.assertTrue(prompt.check(bad), bad)

    def test_tidy_reads_confidences_written_as_strings(self):
        good = {"labels": [{"name": "dog", "confidence": 0.9}], "caption": "", "subject": "", "notes": ""}
        written = good | {"labels": [{"name": "dog", "confidence": "0.9"}, {"name": "cat", "confidence": " 1 "}]}
        self.assertEqual(prompt.tidy(written)["labels"], [{"name": "dog", "confidence": 0.9},
                                                          {"name": "cat", "confidence": 1.0}])
        for bad in ("high", "nan", "80%"):
            self.assertTrue(prompt.check(prompt.tidy(good | {"labels": [{"name": "dog", "confidence": bad}]})), bad)
        for other in (None, [], good | {"labels": "dog"}, good | {"labels": ["dog"]}):
            self.assertEqual(prompt.tidy(other), other)


class StoreTest(unittest.TestCase):
    def test_connect_creates_the_schema_once(self):
        path = os.path.join(tempdir(self), "s.db")
        for _ in range(2):
            with contextlib.closing(store.connect(path)) as db:
                store.end_run(db, store.start_run(db, "list", {"x": 1}), {"new": 2})
        with contextlib.closing(sqlite3.connect(path)) as db:
            self.assertEqual(db.execute("PRAGMA journal_mode").fetchone()[0], "wal")
            self.assertEqual(db.execute("SELECT COUNT(*), MAX(summary) FROM runs").fetchone(), (2, '{"new": 2}'))

    def test_connect_adds_missing_columns(self):
        path = os.path.join(tempdir(self), "old.db")
        with contextlib.closing(sqlite3.connect(path)) as db:
            db.execute("CREATE TABLE photos (uid TEXT PRIMARY KEY, type TEXT)")
            db.execute("INSERT INTO photos VALUES ('p1', 'image')")
            db.commit()
        with contextlib.closing(store.connect(path)) as db:
            r = db.execute("SELECT uid, gone, infer_tries, apply_error FROM photos").fetchone()
        self.assertEqual(tuple(r), ("p1", 0, 0, None))


class FramesTest(unittest.TestCase):
    def video(self):
        d = tempdir(self)
        open(os.path.join(d, "v1.mp4"), "wb").close()
        return d

    def test_read_refuses_times_that_arent_numbers(self):
        d = tempdir(self)
        with open(os.path.join(d, "frames.json"), "w") as f:
            f.write('{"frames": [{"t": 1e999}]}')
        open(os.path.join(d, "f0.jpg"), "wb").close()
        with self.assertRaises(ValueError):
            frames.read(d)

    def test_read_keeps_frames_and_times_together(self):
        d = tempdir(self)
        with open(os.path.join(d, "frames.json"), "w") as f:
            json.dump({"frames": [{"t": 1.25}, {"t": 3}, {"t": 5}]}, f)
        for i in (0, 2):
            open(os.path.join(d, f"f{i}.jpg"), "wb").close()
        paths, times = frames.read(d)
        self.assertEqual(([os.path.basename(p) for p in paths], times), (["f0.jpg", "f2.jpg"], [1.25, 5.0]))

    def test_pick_runs_locked_down_on_its_own_video(self):
        d = self.video()
        ok = subprocess.CompletedProcess([], 0, "", "")
        with mock.patch.object(frames.subprocess, "run", return_value=ok) as run:
            self.assertEqual(frames.pick(d, "v1.mp4", "v1", 16, timeout=99), "")
        cmd = run.call_args.args[0]
        for flag, value in (("--network", "none"), ("--pull", "never"), ("--cap-drop", "ALL"), ("--user", "65534:65534")):
            self.assertEqual(cmd[cmd.index(flag) + 1], value)
        self.assertIn("--read-only", cmd)
        mounts = [cmd[i + 1] for i, c in enumerate(cmd) if c == "-v"]
        self.assertEqual(mounts, [f"{os.path.join(d, 'v1.mp4')}:/in/v1.mp4:ro", f"{os.path.join(d, 'v1-frames')}:/out",
                                  f"{frames.PICKER}:/p:ro"])
        self.assertEqual(cmd[-3:], ["/in/v1.mp4", "/out", "16"])
        self.assertEqual(run.call_args.kwargs["timeout"], 99)
        self.assertFalse(os.path.exists(os.path.join(d, "v1.mp4")))

    def test_pick_failures(self):
        d = self.video()
        cases = ((subprocess.CompletedProcess([], 1, "", "ValueError: bad video\n"), "ValueError: bad video"),
                 (subprocess.TimeoutExpired("docker", 5), "timed out after 600 s"))
        for result, expected in cases:
            with mock.patch.object(frames.subprocess, "run", side_effect=[result, None]) as run:
                self.assertEqual(frames.pick(d, "v1.mp4", "v1"), expected)
            self.assertTrue(os.path.exists(os.path.join(d, "v1.mp4")))
        self.assertEqual(run.call_args.args[0][:2], ["docker", "kill"])
        for result in (subprocess.CompletedProcess([], 125, "", "Unable to find image"), FileNotFoundError()):
            with mock.patch.object(frames.subprocess, "run", side_effect=[result]), self.assertRaises(frames.DockerError):
                frames.pick(d, "v1.mp4", "v1")

    def test_unsafe_names_are_refused(self):
        frames.check("pt00000000000001", "0a1b" * 10, "mov")
        for args in (("../x",), ("a/b",), ("u", "h?t=1"), ("u", "h", "mp4/.."), ("",)):
            with self.assertRaises(ValueError):
                frames.check(*args)

    def test_download_uses_the_session_download_token(self):
        pp, d = FakePhotoPrism([photo("v1")]), tempdir(self)
        self.assertTrue(frames.download(pp, "v1", "vh", os.path.join(d, "v1.mp4")))
        self.assertEqual(pp.calls[-1][1], "/api/v1/dl/vh?t=download-token")
        self.assertFalse(frames.download(pp, "gone", "vh", os.path.join(d, "x.mp4")))


class InventoryTest(unittest.TestCase):
    def test_listing_joins_a_photo_split_across_pages(self):
        files = [{"UID": f"f{i}", "Hash": f"h{i}", "MediaType": "image"} for i in range(2)]
        pp = FakePhotoPrism(rows=[row("p1", files=files[:1]), row("p0"), row("p1", files=files[1:])])
        with mock.patch.object(inventory, "PAGE", 2), mock.patch.object(inventory.time, "sleep"):
            photos = inventory.listing(pp)
        self.assertEqual(sorted(photos), ["p0", "p1"])
        self.assertEqual(len(inventory.record(photos["p1"], False)["files"]), 2)

    def test_record_and_summary(self):
        r = inventory.record(row("v1", type="video", files=[video_file("v1", 90)]), True)
        self.assertEqual((r["uid"], r["hidden"], r["files"][0]["duration"]), ("v1", True, 90e9))
        s = inventory.summarise([r], archived=0)
        self.assertEqual((s["in_scope"], s["video_survey"]["count"], s["video_survey"]["median_s"]), (1, 1, 90.0))
        self.assertEqual([inventory.bucket(x) for x in (5, 45, 4000)], ["<10 s", "30-60 s", ">=30 min"])


if __name__ == "__main__":
    unittest.main()
