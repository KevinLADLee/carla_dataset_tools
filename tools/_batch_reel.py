"""Edit audited source-frame windows into a real-time 20 Hz field reel."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
from PIL import ImageDraw

from core.verification.checks import check
from tools import _preview_layout as ui
from tools._occlusion_preview import OcclusionReplay
from tools._reappearance_reel import ReappearanceReplay, clip_window, select_returns
from tools.preview_recording import Recording, Stream, inside, video_encoder


def _hss_pattern(event):
    counts = event["hss_during_occlusion"]
    if counts["zero_frames"] == 0:
        return "persistent"
    return "absent" if counts["max"] == 0 else "intermittent"


def select_clips(segments):
    clips, used_views, used_return_patterns = [], set(), set()
    for seg in segments:
        if "reappearances" in seg:
            clips.extend(select_returns(seg, used_views))
        else:
            events = seg["events"]
            longest = max(e["duration_s"] for e in events)

            # Prefer extended events from new viewpoints, then a change in HSS visibility.
            def rank(pair):
                _, event = pair
                fresh = (event["person"], event["camera"]) not in used_views
                duration = event["duration_s"]
                return (
                    fresh and duration >= longest / 2,
                    _hss_pattern(event) not in used_return_patterns,
                    duration,
                )

            event_index, e = max(enumerate(events), key=rank)
            pattern = _hss_pattern(e)
            used_views.add((e["person"], e["camera"]))
            used_return_patterns.add(pattern)
            start = min(e["joint_before"], e["hidden"][0] - 30)
            end = min(e["after"][1], max(e["joint_after"], e["after"][0] + 40))
            detail = {k: e[k] for k in ("person", "camera", "hidden", "duration_s")}
            window = clip_window(
                seg,
                "occlusion",
                start,
                end,
                event_index=event_index,
                **detail,
                hss_return_pattern=pattern,
                hss_during_occlusion=e["hss_during_occlusion"],
                reappeared_frame=e["after"][0],
                joint_observation_frames=[e["joint_before"], e["joint_after"]],
            )
            clips.append(window)
        gate = seg["checkpoint_frame"]
        checkpoint = clip_window(
            seg, "checkpoint", gate - 25, gate + 34, checkpoint_frame=gate
        )
        clips.append(checkpoint)
    return clips


def _scene(run, clip):
    if clip["kind"] == "occlusion":
        replay = OcclusionReplay(run, Stream.hss(run), clip["event_index"])
        persistent = clip["hss_return_pattern"] == "persistent"
        return replay, "HSS returns persist" if persistent else "Pedestrian occlusion"
    if clip["kind"] == "reappearance":
        kind = clip["event"]["kind"].capitalize()
        return ReappearanceReplay(run, clip), f"{kind} reappearance"
    return None, "Route checkpoint"


def _clip_frames(run, clip):
    replay, title = _scene(run, clip)
    name = clip["name"].replace("_", " ").upper()
    for frame in range(clip["first_frame"], clip["last_frame"] + 1):
        i = frame - int(run.frames[0]["frame"])
        check(int(run.frames[i]["frame"]) == frame, f"Missing source frame {frame}")
        values, state = run.read(i)
        if replay is not None:
            im = replay.compose(run, i, values)
        else:
            birdseye = run.ipm.stitch(values)
            progress = i / (len(run.frames) - 1)
            im = ui.surround(run, i, values, birdseye, state, progress, 1.0)
        draw = ImageDraw.Draw(im)
        draw.rectangle((0, 0, 760, 94), fill=ui.BG)
        caption = f"TOWN 10 HD    /    {name}    /    SEED {clip['seed']}"
        ui.text(draw, 28, 15, caption, 17, ui.MINT, "mono")
        ui.text(draw, 26, 40, title, 41, ui.WHITE, "display")
        yield im


def render_reel(root, result):
    clips = select_clips(result["segments"])
    with TemporaryDirectory(dir=root, prefix=".reel-") as temporary:
        out, edit = Path(temporary) / "highlights.mp4", Path(temporary) / "edit.json"
        selected, output_count = None, 0
        with video_encoder(out, 20, crf=18) as write:
            for clip in clips:
                if selected != clip["recording"]:
                    run = Recording(inside(root, clip["recording"]))
                    check(
                        run.meta["config_sha256"] == clip["config_sha256"],
                        "Edited source recording differs from batch report",
                    )
                    selected = clip["recording"]
                clip["output_first_frame"] = output_count
                for image in _clip_frames(run, clip):
                    write(image.tobytes())
                    output_count += 1
                clip["output_last_frame"] = output_count - 1
        reader, decoded = cv2.VideoCapture(str(out)), 0
        try:
            check(reader.get(cv2.CAP_PROP_FPS) == 20, "Unexpected reel playback rate")
            while (data := reader.read())[0]:
                check(
                    data[1].shape == (ui.H, ui.W, 3), "Unexpected decoded reel layout"
                )
                decoded += 1
        finally:
            reader.release()
        check(
            decoded == output_count,
            f"Decoded {decoded} video frames, expected {output_count}",
        )
        result = dict(
            fps=20, decoded_frames=decoded, duration_seconds=decoded / 20, clips=clips
        )
        edit.write_text(json.dumps(result, indent=2) + "\n")
        out.replace(root / "highlights.mp4")
        edit.replace(root / "edit.json")
