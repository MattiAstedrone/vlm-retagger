"""The PhotoPrism REST client: OAuth2 client credentials, JSON calls, thumbnails and downloads.

PhotoPrism(access) reads PHOTOPRISM_URL and PHOTOPRISM_<ACCESS>_CLIENT_ID / _CLIENT_SECRET (access "read" or "write")
from temp.local/photoprism.env, and caches its access token in temp.local/state/token-<access>.json. Every call goes
over TLS checked by the operating system's certificate store (truststore). Errors are ApiError, with tokens redacted."""
import json, os, re, ssl, threading, time, urllib.error, urllib.parse, urllib.request
try:
    import truststore
except ImportError:
    raise SystemExit("truststore is missing: python -m pip install --require-hashes -r requirements.txt") from None

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LOCAL = os.path.join(ROOT, "temp.local")
TLS = truststore.SSLContext(ssl.PROTOCOL_TLS_CLIENT)   # Python's own store would ignore Windows' distrust list


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args):   # following one would send the bearer token to wherever it points
        return None


OPENER = urllib.request.build_opener(urllib.request.HTTPSHandler(context=TLS), NoRedirect)


def redact(s):
    """s without the preview and download tokens PhotoPrism puts in thumbnail paths and ?t= parameters."""
    s = re.sub(r"([?&]t=)[^&\s\"']+", r"\1<token>", str(s))
    return re.sub(r"(/api/v1/(?:t|dl|videos)/[^/\s\"']+/)[^/\s\"']+(/)", r"\1<token>\2", s)


def load_env(path=None):
    """KEY=value lines of an env file; '#' starts a comment line."""
    env = {}
    with open(path or os.path.join(LOCAL, "photoprism.env"), encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                env[k.strip()] = v.strip()
    return env


class ApiError(Exception):
    """An HTTP error answer; .status is its code. The message holds no query string and no token."""

    def __init__(self, status, method, path, body=b""):
        super().__init__(redact(f"{method} {path.split('?')[0]}: HTTP {status} {body[:200].decode(errors='replace')}"))
        self.status = status


class NoThumbnail(Exception):
    """PhotoPrism has no thumbnail of the photo (a file it couldn't convert, such as some raws) and answers with its
    placeholder icon instead."""


class PhotoPrism:
    def __init__(self, access="read", env=None):
        env = env or load_env()
        self.url = env["PHOTOPRISM_URL"].rstrip("/")
        self.client_id = env.get(f"PHOTOPRISM_{access.upper()}_CLIENT_ID", "")
        self.client_secret = env.get(f"PHOTOPRISM_{access.upper()}_CLIENT_SECRET", "")
        if not (self.client_id and self.client_secret):
            raise SystemExit(f"temp.local/photoprism.env has no {access} client ID and secret")
        self.cache = os.path.join(LOCAL, "state", f"token-{access}.json")
        self.access_token, self.expires, self.scope = "", 0.0, ""
        self.lock = threading.Lock()   # worker threads share one client: without it they renew the token together

    def token(self, renew=False):
        """A valid access token: from memory, the cache file (same client only), or a new one. Renewed an hour before
        it expires."""
        with self.lock:
            if not renew and not self.access_token and os.path.exists(self.cache):
                with open(self.cache, encoding="utf-8") as f:
                    c = json.load(f)
                if c.get("client_id") == self.client_id:
                    self.access_token, self.expires, self.scope = c["access_token"], c["expires"], c.get("scope", "")
            if renew or time.time() > self.expires - 3600:
                form = urllib.parse.urlencode({"grant_type": "client_credentials", "client_id": self.client_id,
                                               "client_secret": self.client_secret}).encode()
                d, _ = self._send("POST", "/api/v1/oauth/token", form,
                                  {"Content-Type": "application/x-www-form-urlencoded"})
                self.access_token, self.scope = d["access_token"], d.get("scope", "")
                self.expires = time.time() + int(d.get("expires_in", 0))
                os.makedirs(os.path.dirname(self.cache), exist_ok=True)
                with open(self.cache, "w", encoding="utf-8") as f:
                    json.dump({"client_id": self.client_id, "access_token": self.access_token, "expires": self.expires,
                               "scope": self.scope}, f)
            return self.access_token

    def _send(self, method, path, data=None, headers=None, raw=False, limit=None, timeout=120):
        """One request to PHOTOPRISM_URL + path (a redirect raises ApiError); an absolute URL elsewhere gets no token."""
        url = path if path.startswith("http") else self.url + path
        if not url.startswith(self.url + "/"):
            headers = {k: v for k, v in (headers or {}).items() if k != "Authorization"}
        req = urllib.request.Request(url, data, headers or {}, method=method)
        try:
            with OPENER.open(req, timeout=timeout) as r:
                body = r.read(limit)   # None reads it all
                return (body if raw else json.loads(body or b"null")), r.headers
        except urllib.error.HTTPError as e:
            with e:
                raise ApiError(e.code, method, path, e.read()) from None

    def call(self, method, path, params=None, body=None, raw=False, limit=None):
        """(response JSON or bytes, headers). A 401 renews the token once; a second 401 raises."""
        if params:
            path += "?" + urllib.parse.urlencode(params)
        data = json.dumps(body).encode() if body is not None else None
        for attempt in (0, 1):
            headers = {"Authorization": "Bearer " + self.token(renew=attempt == 1)}
            if data is not None:
                headers["Content-Type"] = "application/json"
            try:
                return self._send(method, path, data, headers, raw, limit)
            except ApiError as e:
                if e.status != 401 or attempt == 1:
                    raise

    def get(self, path, **params):
        return self.call("GET", path, params)[0]

    def search(self, **params):
        """One page of /api/v1/photos: (rows, headers). With merged=true, count and offset count file rows."""
        return self.call("GET", "/api/v1/photos", params)

    def photo(self, uid):
        return self.get(f"/api/v1/photos/{uid}")

    def labels(self, page=1000):
        """Every label PhotoPrism lists (those on at least one photo, deleted ones aside), as dicts with Name, Slug and
        CustomSlug. ApiError 403 unless the client's scope includes labels."""
        out = []
        while True:   # ordered by slug: the default order shifts with photo counts between pages
            rows = self.get("/api/v1/labels", count=page, offset=len(out), all="true", order="slug") or []
            out += rows
            if len(rows) < page:
                return out

    def view(self, uid, hidden=False):
        """The photo's viewer entry (Thumbs, DownloadUrl, with this session's tokens), or None if the default listing
        (or the hidden one) doesn't show it."""
        params = {"uid": uid, "count": 1, "offset": 0, "merged": "true"} | ({"hidden": "true"} if hidden else {})
        rows = self.get("/api/v1/photos/view", **params)
        return rows[0] if rows else None

    def fetch(self, path, limit=None):
        """(bytes, headers) of a thumbnail or download URL from a viewer entry."""
        return self.call("GET", path, raw=True, limit=limit)

    def thumb(self, uid, size="fit_1280", hidden=False):
        """JPEG bytes of a photo's thumbnail; LookupError if the photo isn't listed, NoThumbnail if PhotoPrism answers
        with its placeholder icon."""
        v = self.view(uid, hidden)
        if v is None:
            raise LookupError(uid)
        data = self.fetch(v["Thumbs"][size]["src"])[0]
        if not data.startswith(b"\xff\xd8"):   # the icon is a small SVG answered with 200: the model can't decode it
            raise NoThumbnail(uid)
        return data

    def download_to(self, path, dest, chunk=1 << 20):
        """Streams a download to dest through dest + '.part', so dest is complete or absent."""
        req = urllib.request.Request(self.url + path, headers={"Authorization": "Bearer " + self.token()})
        tmp = dest + ".part"
        try:
            with OPENER.open(req, timeout=120) as r, open(tmp, "wb") as f:
                while block := r.read(chunk):
                    f.write(block)
        except urllib.error.HTTPError as e:
            with e:
                raise ApiError(e.code, "GET", path, e.read()) from None
        os.replace(tmp, dest)
        return dest
