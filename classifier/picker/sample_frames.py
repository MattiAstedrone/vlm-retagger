"""Picks up to n informative frames of a video where the picture changes (D5).

  sample_frames.py <video> <out_dir> [n=8]     inside a container with ffmpeg and numpy (classifier/frames.py runs it)

Writes f0.jpg… in time order (720 px on the long side) and frames.json ({"video", "duration", "scanned", "frames":
[{"file", "t", "why", "change", "detail"}]}). Chooses: the first and last informative frames (near-empty ones, such as
plain sky, only if nothing else is left), the biggest frame-to-frame changes each with the frame before it, then even
fill."""
import json, os, subprocess, sys
import numpy as np

video, out = sys.argv[1], sys.argv[2]
N = int(sys.argv[3]) if len(sys.argv) > 3 else 8
SCAN_FPS, W, H = 4, 96, 96
os.makedirs(out, exist_ok=True)
dur = float(subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", video],
                           capture_output=True, text=True).stdout.strip())
raw = subprocess.run(["ffmpeg", "-v", "error", "-i", video, "-vf", f"fps={SCAN_FPS},scale={W}:{H},format=gray",
                      "-f", "rawvideo", "-"], capture_output=True).stdout
fr = np.frombuffer(raw, np.uint8).reshape(-1, H, W).astype(np.float32)
t = np.arange(len(fr)) / SCAN_FPS
detail = np.array([np.std(f) + np.mean(np.abs(np.diff(f, axis=1))) for f in fr])      # flat sky -> low
change = np.r_[0, np.mean(np.abs(np.diff(fr, axis=0)), axis=(1, 2))]
informative = detail > max(4.0, np.percentile(detail, 25) * 0.6)
if informative.sum() < N:
    informative[:] = True
idx = np.where(informative)[0]
chosen = {}
chosen[int(idx[0])] = "first scene"
chosen.setdefault(int(idx[-1]), "how it ends")
gap = max(1, int(len(fr) / (N * 2)))
for i in np.argsort(-change):
    if len(chosen) >= N or change[i] < 1.0:
        break
    i = int(i)
    if not informative[i] or any(abs(i - j) < gap for j in chosen):
        continue
    chosen[max(i - 1, 0)] = chosen.get(max(i - 1, 0), f"before change {change[i]:.1f}")
    if len(chosen) < N:
        chosen[i] = f"change {change[i]:.1f}"
for i in np.linspace(idx[0], idx[-1], N + 2).astype(int):
    if len(chosen) >= N:
        break
    if int(i) not in chosen and informative[i]:
        chosen[int(i)] = "even fill"
picked = sorted(chosen)[:N]
meta = []
for k, i in enumerate(picked):
    ts = min(float(t[i]), max(dur - 0.05, 0))
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", f"{ts:.3f}", "-i", video, "-frames:v", "1",
                    "-vf", "scale=720:720:force_original_aspect_ratio=decrease", "-q:v", "4", os.path.join(out, f"f{k}.jpg")])
    meta.append({"file": f"f{k}.jpg", "t": round(ts, 2), "why": chosen[i], "change": round(float(change[i]), 2),
                 "detail": round(float(detail[i]), 1)})
json.dump({"video": os.path.basename(video), "duration": round(dur, 2), "scanned": len(fr), "frames": meta},
          open(os.path.join(out, "frames.json"), "w"), indent=1)
for m in meta:
    print(f"{m['file']}  t={m['t']:6.2f}s  {m['why']:22} change={m['change']:5.1f} detail={m['detail']:5.1f}")
