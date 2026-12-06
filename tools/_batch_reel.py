"""Edit audited source-frame windows into a real-time 20 Hz field reel."""

import json
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import imageio_ffmpeg
from PIL import ImageDraw

from tools import _preview_layout as ui
from tools._occlusion_preview import OcclusionReplay
from tools._reappearance_reel import ReappearanceReplay, select_returns
from tools.preview_recording import Recording, Stream, inside


def _hss_pattern(event):
    counts = event["hss_during_occlusion"]
    if counts["zero_frames"] == 0:
        return "persistent"
    return "absent" if counts["max"] == 0 else "intermittent"


def select_clips(segments):
    clips = []
    used_views = set()
    used_return_patterns = set()
    for seg in segments:
        first, last = seg["first_frame"], seg["last_frame"]
        common = {k: seg[k] for k in ("name", "seed", "recording", "config_sha256")}
        if "reappearances" in seg:
            clips.extend(select_returns(seg, used_views))
        else:
            events = seg["events"]
            longest = max(e["duration_s"] for e in events)

            # First show extended events from different viewpoints. Once those
            # repeat, prefer an observed change in HSS visibility, even if brief.
            ranks = [
                (
                    (event["person"], event["camera"]) not in used_views and event["duration_s"] >= longest / 2,
                    _hss_pattern(event) not in used_return_patterns,
                    event["duration_s"],
                )
                for event in events
            ]
            event_index = max(range(len(events)), key=ranks.__getitem__)
            e = events[event_index]
            pattern = _hss_pattern(e)
            used_views.add((e["person"], e["camera"]))
            used_return_patterns.add(pattern)
            start = max(first, min(e["joint_before"], e["hidden"][0] - 30))
            end = min(last, e["after"][1], max(e["joint_after"], e["after"][0] + 40))
            clips.append(
                {
                    **common,
                    "kind": "occlusion",
                    "event_index": event_index,
                    "person": e["person"],
                    "camera": e["camera"],
                    "hidden": e["hidden"],
                    "duration_s": e["duration_s"],
                    "hss_return_pattern": pattern,
                    "hss_during_occlusion": e["hss_during_occlusion"],
                    "reappeared_frame": e["after"][0],
                    "joint_observation_frames": [e["joint_before"], e["joint_after"]],
                    "first_frame": start,
                    "last_frame": end,
                }
            )
        gate = seg["checkpoint_frame"]
        clips.append(
            {
                **common,
                "kind": "checkpoint",
                "checkpoint_frame": gate,
                "first_frame": max(first, gate - 25),
                "last_frame": min(last, gate + 34),
            }
        )
    return clips


def render_reel(root, result):
    clips = select_clips(result["segments"])
    with TemporaryDirectory(dir=root, prefix=".reel-") as temporary:
        directory = Path(temporary)
        out = directory / "highlights.mp4"
        command = [
            imageio_ffmpeg.get_ffmpeg_exe(),
            "-loglevel",
            "error",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            f"{ui.W}x{ui.H}",
            "-r",
            "20",
            "-i",
            "pipe:0",
            "-an",
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-crf",
            "18",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(out),
        ]
        selected = None
        output_count = 0
        with subprocess.Popen(command, stdin=subprocess.PIPE) as encoder:
            try:
                for clip in clips:
                    if selected != clip["recording"]:
                        run = Recording(inside(root, clip["recording"]))
                        if run.meta["config_sha256"] != clip["config_sha256"]:
                            raise ValueError("Edited source recording differs from batch report")
                        selected = clip["recording"]
                    if clip["kind"] == "occlusion":
                        replay = OcclusionReplay(
                            run, Stream(run.root / run.actor, "hss_lidar", "hss_lidar"), clip["event_index"]
                        )
                    elif clip["kind"] == "reappearance":
                        replay = ReappearanceReplay(run, clip)
                    clip["output_first_frame"] = output_count
                    for frame in range(clip["first_frame"], clip["last_frame"] + 1):
                        i = frame - int(run.frames[0]["frame"])
                        if int(run.frames[i]["frame"]) != frame:
                            raise ValueError(f"Missing source frame {frame}")
                        values, state = run.read(i)
                        if clip["kind"] == "occlusion":
                            im = replay.compose(run, i, values)
                            title = (
                                "HSS returns persist"
                                if clip["hss_return_pattern"] == "persistent"
                                else "Pedestrian occlusion"
                            )
                        elif clip["kind"] == "reappearance":
                            im = replay.compose(run, i, values)
                            title = clip["event"]["kind"].capitalize() + " reappearance"
                        else:
                            im = ui.surround(
                                run, i, values, run.ipm.stitch(values), state, i / (len(run.frames) - 1), 1.0
                            )
                            title = "Route checkpoint"
                        draw = ImageDraw.Draw(im)
                        draw.rectangle((0, 0, 760, 94), fill=ui.BG)
                        ui.text(
                            draw,
                            28,
                            15,
                            f"TOWN 10 HD    /    {clip['name'].replace('_', ' ').upper()}    /    SEED {clip['seed']}",
                            17,
                            ui.MINT,
                            "mono",
                        )
                        ui.text(draw, 26, 40, title, 41, ui.WHITE, "display")
                        encoder.stdin.write(im.tobytes())
                        output_count += 1
                    clip["output_last_frame"] = output_count - 1
                encoder.stdin.close()
                if encoder.wait():
                    raise ValueError("FFmpeg failed to encode batch reel")
            except BaseException:
                encoder.kill()
                raise
        reader = cv2.VideoCapture(str(out))
        decoded = 0
        try:
            if reader.get(cv2.CAP_PROP_FPS) != 20:
                raise ValueError("Unexpected reel playback rate")
            while True:
                ok, image = reader.read()
                if not ok:
                    break
                if image.shape != (ui.H, ui.W, 3):
                    raise ValueError("Unexpected decoded reel layout")
                decoded += 1
        finally:
            reader.release()
        if decoded != output_count:
            raise ValueError(f"Decoded {decoded} video frames, expected {output_count}")
        edit = directory / "edit.json"
        edit.write_text(
            json.dumps(
                {"fps": 20, "decoded_frames": decoded, "duration_seconds": decoded / 20, "clips": clips},
                indent=2,
            )
            + "\n"
        )
        out.replace(root / "highlights.mp4")
        edit.replace(root / "edit.json")
