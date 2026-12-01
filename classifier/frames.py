"""Video frames: download a video original, pick frames from it with picker/sample_frames.py in a locked-down container
(no network, no capabilities, read-only root, only its own video), and keep only the frames.

FRAMES_IMAGE names a local image with python3, numpy and ffmpeg; it is never pulled. picker/Dockerfile builds the
default one."""
import json, math, os, re, shutil, stat, subprocess

PICKER = os.path.join(os.path.dirname(os.path.abspath(__file__)), "picker")
FRAMES_IMAGE = os.environ.get("FRAMES_IMAGE", "vlm-retagger-frames")
SAFE = re.compile(r"[0-9A-Za-z_-]{1,128}")   # UIDs and hashes become file names and URL segments: no '/', '.' or '?'
SAFE_TYPE = re.compile(r"[0-9a-z]{1,10}")


class DockerError(Exception):
    """Docker itself failed (not installed, daemon down, image missing): no fault of the video."""


def check(uid, file_hash="x", file_type="mp4"):
    """Raises ValueError unless the UID, file hash and file type from PhotoPrism are safe in a file name."""
    if not (SAFE.fullmatch(uid or "") and SAFE.fullmatch(file_hash or "") and SAFE_TYPE.fullmatch(file_type or "")):
        raise ValueError(f"unsafe name from PhotoPrism: {uid!r} {file_hash!r} {file_type!r}")


def download(pp, uid, file_hash, dest, hidden=False):
    """The video original to dest; False if the photo is gone. The download token comes from the photo's viewer entry."""
    check(uid, file_hash)
    v = pp.view(uid, hidden)
    if v is None:
        return False
    token = v["DownloadUrl"].split("t=")[1]
    pp.download_to(f"/api/v1/dl/{file_hash}?t={token}", dest)
    return True


def pick(media, video, uid, n=8, timeout=600):
    """Pick n frames from media/<video> into a fresh media/<uid>-frames/ (f0.jpg… and frames.json), then delete the
    video. Returns '' or the picker's error; raises DockerError when Docker itself fails. A picker still running after
    timeout seconds is killed."""
    check(uid, *video.rsplit(".", 1)) if "." in video else check("", "")
    out = os.path.join(media, f"{uid}-frames")
    shutil.rmtree(out, ignore_errors=True)
    os.makedirs(out)
    name = f"photoprism-frames-{uid}"
    cmd = ["docker", "run", "--rm", "--name", name, "--pull", "never", "--network", "none", "--cap-drop", "ALL",
           "--security-opt", "no-new-privileges", "--read-only", "--tmpfs", "/tmp", "--memory", "4g",
           "--pids-limit", "256", "--cpus", "4", "--user", "65534:65534", "--entrypoint", "python3",
           "-v", f"{os.path.join(media, video)}:/in/{video}:ro", "-v", f"{out}:/out", "-v", f"{PICKER}:/p:ro",
           FRAMES_IMAGE, "/p/sample_frames.py", f"/in/{video}", "/out", str(n)]
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=timeout)
    except FileNotFoundError:
        raise DockerError("docker isn't installed or isn't on PATH") from None
    except subprocess.TimeoutExpired:
        subprocess.run(["docker", "kill", name], capture_output=True)
        return f"timed out after {timeout} s"
    if r.returncode == 125:   # docker run's own failure code
        raise DockerError(r.stderr.strip()[-300:])
    if r.returncode != 0:
        return r.stderr.strip()[-300:] or f"exit code {r.returncode}"
    os.remove(os.path.join(media, video))
    return ""


def read(fdir):
    """(JPEG paths, times in seconds) from a frames folder, in order, for the frames that are plain files (the
    container wrote them, so no links). ValueError for a time that isn't a finite number."""
    with open(os.path.join(fdir, "frames.json"), encoding="utf-8") as f:
        meta = json.load(f)["frames"]
    pairs = []
    for i, x in enumerate(meta):
        t, p = float(x["t"]), os.path.join(fdir, f"f{i}.jpg")
        if not math.isfinite(t):
            raise ValueError(f"frame time {x['t']!r}")
        if os.path.lexists(p) and stat.S_ISREG(os.lstat(p).st_mode):
            pairs.append((p, t))
    return [p for p, _ in pairs], [t for _, t in pairs]
