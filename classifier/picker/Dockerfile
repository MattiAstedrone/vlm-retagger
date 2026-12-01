# The frames image (FRAMES_IMAGE): python3, numpy and ffmpeg. frames.py and preview.py run it without network, as
# nobody, on a read-only root, with the picker script mounted in, so nothing of this repo is built into it.
#   docker build -t vlm-retagger-frames classifier/picker
FROM alpine:3.24
RUN apk add --no-cache ffmpeg python3 py3-numpy
