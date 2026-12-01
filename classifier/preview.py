"""The JPEG preview a raw file carries, as the still for a raw PhotoPrism has no thumbnail of (D37): the original is
downloaded, its largest embedded JPEG taken out here, and turned upright and fitted to PhotoPrism's fit_1280 box by
ffmpeg in the frames container (no network, no capabilities, read-only root, only its own two files)."""
import os, shutil, struct, subprocess
from . import frames
from .ppapi import NoThumbnail

FIT = (1280, 1024)   # PhotoPrism's fit_1280: the size answers were tested at (D27)
TURN = {3: "transpose=1,transpose=1", 6: "transpose=1", 8: "transpose=2"}   # TIFF orientation -> ffmpeg filter


def largest_jpeg(data):
    """The embedded baseline or progressive JPEG with the most pixels (SOI to its EOI), or None; raw data stored as
    lossless JPEG is passed over. Segments are walked by their lengths up to the scan, so a thumbnail inside a JPEG's
    own EXIF doesn't end it early."""
    best, i = (0, None), 0
    while (i := data.find(b"\xff\xd8\xff", i)) != -1:
        j, size = i + 2, None
        while j + 4 <= len(data) and data[j] == 0xFF:
            marker, length = data[j + 1], struct.unpack(">H", data[j + 2:j + 4])[0]
            if marker in (0xC0, 0xC1, 0xC2) and j + 9 <= len(data):
                h, w = struct.unpack(">HH", data[j + 5:j + 9])
                size = w * h
            if marker == 0xDA:   # the scan: its data runs to the EOI (an FF in it is stuffed, so FF D9 is the end)
                end = data.find(b"\xff\xd9", j + 2 + length)
                if size and end != -1 and size > best[0]:
                    best = (size, data[i:end + 2])
                break
            j += 2 + length
        i += 3
    return best[1]


def orientation(data):
    """The Orientation tag (1-8) of a TIFF-based raw's first IFD (NEF, CR2, ARW, DNG…), or 1 if there is none."""
    order = {b"MM": ">", b"II": "<"}.get(data[:2])
    if not order or len(data) < 8:
        return 1
    ifd = struct.unpack(order + "I", data[4:8])[0]
    if ifd + 2 > len(data):
        return 1
    for k in range(struct.unpack(order + "H", data[ifd:ifd + 2])[0]):
        e = ifd + 2 + 12 * k
        if e + 12 > len(data):
            break
        if struct.unpack(order + "H", data[e:e + 2])[0] == 0x0112:
            value = struct.unpack(order + "H", data[e + 8:e + 10])[0]
            return value if 1 <= value <= 8 else 1
    return 1


def raw_file(rec):
    """The hash of the first raw file of a photo as inventory.record() keeps it, or None."""
    return next((f["hash"] for f in rec.get("files") or [] if f.get("type") == "raw"), None)


def still(pp, uid, file_hash, work, hidden=False, timeout=120):
    """The photo's raw original's preview as JPEG bytes, upright and fitted to FIT. Uses work/<uid>/ and removes it.
    Raises NoThumbnail if the file carries no JPEG, frames.DockerError when Docker fails, and ApiError or OSError as
    the download does."""
    frames.check(uid, file_hash)
    tmp = os.path.abspath(os.path.join(work, uid))   # docker takes a relative mount for a named volume
    shutil.rmtree(tmp, ignore_errors=True)
    os.makedirs(tmp)
    try:
        raw = os.path.join(tmp, "original")
        if not frames.download(pp, uid, file_hash, raw, hidden):
            raise LookupError(uid)
        with open(raw, "rb") as f:
            data = f.read()
        jpeg = largest_jpeg(data)
        if jpeg is None:
            raise NoThumbnail(uid)
        with open(os.path.join(tmp, "in.jpg"), "wb") as f:
            f.write(jpeg)
        os.remove(raw)
        fit = f"scale={FIT[0]}:{FIT[1]}:force_original_aspect_ratio=decrease"
        name = f"photoprism-preview-{uid}"
        cmd = ["docker", "run", "--rm", "--name", name, "--pull", "never", "--network", "none", "--cap-drop", "ALL",
               "--security-opt", "no-new-privileges", "--read-only", "--tmpfs", "/tmp", "--memory", "1g",
               "--pids-limit", "256", "--cpus", "2", "--user", "65534:65534", "--entrypoint", "ffmpeg",
               # ffmpeg starts a thread per host core unless told: past the pids limit its filter fails
               "-v", f"{tmp}:/w", frames.FRAMES_IMAGE, "-v", "error", "-threads", "2", "-filter_threads", "2",
               "-i", "/w/in.jpg",
               "-vf", ",".join(f for f in (TURN.get(orientation(data)), fit) if f), "-q:v", "2", "-y", "/w/out.jpg"]
        try:
            r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=timeout)
        except FileNotFoundError:
            raise frames.DockerError("docker isn't installed or isn't on PATH") from None
        except subprocess.TimeoutExpired:
            subprocess.run(["docker", "kill", name], capture_output=True)
            raise frames.DockerError(f"ffmpeg timed out after {timeout} s") from None
        if r.returncode == 125:   # docker run's own failure code
            raise frames.DockerError(r.stderr.strip()[-300:])
        if r.returncode != 0:
            raise ValueError(f"ffmpeg: {r.stderr.strip()[-300:] or r.returncode}")
        with open(os.path.join(tmp, "out.jpg"), "rb") as f:
            return f.read()
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
