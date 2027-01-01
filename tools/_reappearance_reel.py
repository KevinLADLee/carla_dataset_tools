"""Render an audited first-visible frame using its original fisheye, instance PNG and HSS scan."""

import csv
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from core.instances import instance_ids
from core.recording_index import indexed_file
from tools import _preview_layout as ui
from tools._surround_ipm import fisheye_pixels, reference_rays
from tools.preview_recording import Stream


def clip_window(segment, kind, start, end, **details):
    """Keep the audited source identity and constrain cuts to the segment."""
    source = {
        key: segment[key] for key in ("name", "seed", "recording", "config_sha256")
    }
    first = max(segment["first_frame"], start)
    last = min(segment["last_frame"], end)
    return dict(source, kind=kind, **details, first_frame=first, last_frame=last)


def select_returns(segment, used):
    clips = []

    # Prefer a clear return and vary subjects or viewpoints between routes.
    def rank(e):
        return (
            e["first_geometry"] - e["before"] <= 150,
            (e["target"], e["camera"]) not in used,
            e["matching_probe_pixels"] >= 2,
            e["complete_hidden_ticks"],
            e["pixels_on_reappearance"],
        )

    for kind in ("pedestrian", "vehicle"):
        event = max(
            (e for e in segment["reappearances"] if e["kind"] == kind), key=rank
        )
        used.add((event["target"], event["camera"]))
        start, end = event["before"] - 16, event["first_geometry"] + 22
        clips.append(clip_window(segment, "reappearance", start, end, event=event))
    return clips


class ReappearanceReplay:
    def __init__(self, run, clip):
        self.event = event = clip["event"]
        self.start, self.end = clip["first_frame"], clip["last_frame"]
        self.camera = Path(event["camera"]).name
        self.lens = self.camera.replace("instance_", "fisheye_", 1)
        self.cameras = [s.name for s in run.streams]
        self.primary = next(
            i for i, name in enumerate(self.cameras) if name == self.lens
        )
        self.lidar = Stream.hss(run)
        self.folder = run.root / event["camera"]
        with (self.folder / "camera_info.csv").open() as file:
            intr = next(csv.DictReader(file))
            self.pinhole = {key: float(value) for key, value in intr.items()}
        self.fisheye = run.streams[self.primary].metadata["camera_info"]
        with (run.root / "reappearance_frames.csv").open() as file:
            self.rows = {
                f: r
                for r in csv.DictReader(file)
                if self.start <= (f := int(r["frame"])) <= self.end
                and r["camera"] == event["camera"]
                and r["target"] == event["target"]
            }
        self.sites = {}
        with (run.root / run.meta["visibility_reference"]).open() as file:
            for sample in map(json.loads, file):
                frame = sample["frame"]
                if frame > self.end:
                    break
                if frame >= self.start:
                    rays = sample["cameras"][event["camera"]][event["target"]]["rays"]
                    uv = np.array([r[:2] for r in rays], dtype=float)
                    self.sites[frame] = uv.reshape(-1, 2)
        expected = set(range(self.start, self.end + 1))
        if not self.rows.keys() == expected == self.sites.keys():
            raise ValueError("Missing source frame in the selected visibility evidence")
        for frame in (event["before"], event["first_geometry"]):
            row = self.rows[frame]
            if (
                int(row["actor_id"]) != event["actor_id"]
                or int(row["instance"]) != event["instance"]
                or row["geometry"] != "visible"
                or int(row["labelled_hits"]) < 1
            ):
                raise ValueError(
                    f"Source identity disagrees with the audited event at frame {frame}"
                )

    def mask_detail(self, run, frame):
        name = run.indices[frame][self.camera + "_file"]
        path = indexed_file(self.folder, name, frame, self.camera)
        raw = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        ids, sites = instance_ids(raw), self.sites[frame]
        crop = np.s_[:, :]
        if len(sites):
            x0, y0, x1, y1 = ui.detail_bounds(
                ids.shape[::-1], sites.mean(axis=0), np.ptp(sites, axis=0), 3, 64
            )
            crop = np.s_[y0:y1, x0:x1]
        # Low-contrast instance context; mint pixels carry the exact previously bound instance code.
        context = (
            ids[crop].astype(np.uint32) * 23 + raw[crop][:, :, 2].astype(np.uint32) * 31
        ) % 49
        colored = np.uint8(context[:, :, None] + [24, 38, 49])
        colored[ids[crop] == self.event["instance"]] = ui.MINT
        return Image.fromarray(colored).resize((288, 366), Image.Resampling.NEAREST)

    def fisheye_aim(self, frame):
        sites = self.sites[frame]
        if not len(sites):
            return None
        rays = reference_rays(*sites.mean(axis=0), self.pinhole)
        uv = fisheye_pixels(rays, self.fisheye)
        return uv.ravel() / [self.fisheye["width"], self.fisheye["height"]]

    def compose(self, run, i, images):
        event, frame = self.event, int(run.frames[i]["frame"])
        row = self.rows[frame]
        state = row["geometry"].upper()
        if not row["instance"]:
            state = "UNBOUND"
        elif frame == event["first_geometry"]:
            state = "FIRST RETURN"
        elif row["geometry"] != "visible" and int(row["pixels"]) > 0:
            state = "EDGE VISIBLE"
        color = ui.ORANGE if state == "BLOCKED" else ui.MINT
        identity = f"ACTOR {event['actor_id']}   /   INSTANCE {event['instance']}"
        lens = ui.camera_label(self.lens)
        im, draw, text = ui.event_header(
            run.times[i] - run.times[0], identity, color, lens, instance=True
        )
        ui.show_target(im, draw, Image.fromarray(images[self.primary]), None, color)
        aim = self.fisheye_aim(frame)
        if aim is not None and np.all((aim > 0.02) & (aim < 0.98)):
            x, y = np.rint(aim * [488, 366]).astype(int) + [28, 137]
            draw.ellipse((x - 8, y - 8, x + 8, y + 8), outline=color, width=2)
        im.paste(self.mask_detail(run, frame), (532, 137))
        points = self.lidar.read(run.indices[frame])
        im.paste(ui.cloud_view(points, (574, 366), 0.5), (836, 137))
        text(28, 514, event["target"] + "  /  " + state, color=color, style="mono")
        text(532, 514, f"{row['pixels']} target pixels", color=ui.MINT, style="mono")
        hits = event["hss_points_in_box"]
        message = f"{len(points):,} points   /   {hits} in box at first return"
        text(836, 514, message, color=ui.MUTED, style="mono")
        order = range(len(self.cameras))
        ui.fisheye_strip(
            im, draw, images, self.cameras, order, self.primary, color, border=2
        )
        shades = {}
        for key, data in self.rows.items():
            shade = ui.ORANGE if data["geometry"] == "blocked" else ui.LINE
            shades[key - self.start] = ui.MINT if int(data["pixels"]) > 0 else shade
        ui.timeline(draw, shades, frame - self.start, instance=True)
        caption = f"FIRST GEOMETRIC RETURN  {event['first_geometry']}"
        ui.event_footer(draw, frame, caption, instance=True)
        return im
