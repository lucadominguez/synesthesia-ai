"""Encode the real captured motion frames and resize the cover.

Run from the repository root with Pillow installed, after capture-publication.mjs
and render-publication.mjs. No animation is synthesized by this encoder.
"""
import json
import os
from pathlib import Path

from PIL import Image, ImageChops

assets = Path("docs/assets")
frame_root = Path(os.environ.get("PREVIEW_FRAMES", "/tmp/synesthesia-publication-frames"))
proof = json.loads((assets / "example-provenance.json").read_text())
records = proof["frames"]
assert len(records) > 1, "Need real captured frames"
frames = []
for record in records:
    assert Path(record["file"]).name == record["file"], "Frame names must be basenames"
    with Image.open(frame_root / record["file"]) as image:
        frames.append(image.convert("RGB").copy())
assert all(frame.size == frames[0].size for frame in frames)
assert any(ImageChops.difference(frames[0], frame).getbbox() for frame in frames[1:]), "Motion capture is static"
durations = [b["elapsed_ms"] - a["elapsed_ms"] for a, b in zip(records, records[1:])]
assert all(duration > 0 for duration in durations)
# The capture script holds the final frame for another 250 ms.
durations.append(250)
frames[0].save(assets / "motion.gif", save_all=True, append_images=frames[1:],
               duration=durations, loop=0, disposal=2, optimize=True)
with Image.open(assets / "hero.png") as hero:
    hero.resize((1280, 640), Image.Resampling.LANCZOS).save(assets / "social-preview.png")
print(f"Encoded {len(frames)} real frames and the social-preview image")
