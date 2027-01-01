"""Replay a verified occlusion with true source pixels and a moving-rig point cloud."""

import csv
import json

import cv2
import numpy as np
from PIL import Image

if __package__:
    from . import _preview_layout as ui
    from ._surround_ipm import pose
else:
    import _preview_layout as ui
    from _surround_ipm import pose
STATES = dict(
    visible="VISIBLE",
    occluded="OCCLUDED",
    uncertain="UNCONFIRMED",
    edge="FIELD EDGE",
    outside="OUT OF VIEW",
    reference_edge="REFERENCE EDGE",
)
COLORS = dict(occluded=ui.ORANGE, visible=ui.MINT)


class OcclusionReplay:
    def __init__(self, run, lidar, event_index=0):
        self.report = json.loads((run.root / "occlusion_acceptance.json").read_text())
        self.rows = self.report["frames"]
        if (
            not run.ipm
            or len(run.streams) != 6
            or not all(self.report["checks"].values())
            or self.report["run"] != run.root.name
            or self.report["config_sha256"] != run.meta["config_sha256"]
            or not ui.matches_clock(run, self.rows)
        ):
            raise ValueError(
                "A passing six-view audit matching this recording is required"
            )
        self.event = self.report["events"][event_index]
        self.name, self.lidar = self.event["person"], lidar
        self.cameras = [s.name for s in run.streams]
        self.primary = self.cameras.index(self.event["camera"])
        self.order = ui.camera_order(run.ipm)
        self.tracks = {
            n: np.array([r["people"][n]["xyz"] for r in self.rows])
            for n in self.report["tracks"]
        }
        with (lidar.folder / "poses.csv").open(newline="") as f:
            self.poses = {int(p["frame"]): p for p in csv.DictReader(f)}
        self.sample_colors = {
            n: ui.MINT if n == self.name else (190, 159, 249) for n in self.tracks
        }
        self.vehicle_names = {
            a: n.replace("_", " ").upper()
            for n, a in self.report["vehicle_ids"].items()
        }
        self.timeline = [
            r["people"][self.name]["views"][self.event["camera"]]["state"]
            for r in self.rows
        ]
        self.shades = {
            i: COLORS.get(state, ui.LINE) for i, state in enumerate(self.timeline)
        }

    def cloud(self, run, row, i):
        frame = row["frame"]
        im, xy, uv = ui.cloud_plane(self.lidar.read(run.indices[frame]))
        rot, origin = pose(self.poses[frame])
        for name, track in self.tracks.items():
            data, color = row["people"][name], self.sample_colors[name]
            trail = uv(((track[: i + 1] - origin) @ rot)[:, :2])
            if len(trail) > 1:
                cv2.polylines(im, [trail], False, color, 2, cv2.LINE_AA)
            x, y = trail[-1]
            cv2.circle(im, (x, y), 5, color, 1, cv2.LINE_AA)
            if 0 < x < im.shape[1] - 35 and 12 < y < im.shape[0]:
                actor = self.report["tracks"][name]["actor_id"]
                pos = (x + 7, y - 5)
                font = cv2.FONT_HERSHEY_SIMPLEX
                cv2.putText(im, str(actor), pos, font, 0.43, color, 1, cv2.LINE_AA)
            for x, y in xy[data["hss_indices"]]:
                cv2.circle(im, (x, y), 2, ui.ORANGE if name == self.name else color, -1)
        cv2.fillConvexPoly(
            im, np.array([[287, 299], [282, 316], [292, 316]], np.int32), ui.WHITE
        )
        return Image.fromarray(im)

    def compose(self, run, i, images):
        row = self.rows[i]
        frame, target = row["frame"], row["people"][self.name]
        views, j = target["views"], self.primary
        # Stay on the event camera through reacquisition, then follow into adjacent views.
        if (
            frame > self.event["after"][1]
            and views[self.cameras[j]]["state"] != "visible"
        ):

            def rank(n):
                v = views[self.cameras[n]]
                return v["state"] == "visible", v["instance_pixels"], n == self.primary

            j = max(range(6), key=rank)
        view = views[self.cameras[j]]
        actor = self.report["tracks"][self.name]["actor_id"]
        state = STATES[view["state"]]
        since_return = frame - self.event["after"][0]
        if 0 <= since_return < 20 and j == self.primary and state == "VISIBLE":
            state = "REACQUIRED"
        color = COLORS.get(view["state"], ui.MUTED)
        observation = state
        if view["state"] == "occluded" and (
            blocker := self.vehicle_names.get(view.get("blocker"))
        ):
            observation += f" BY {blocker}"
        im, d, label = ui.event_header(
            run.times[i] - run.times[0],
            f"WALKER {actor}   /   {observation}",
            color,
            ui.camera_label(self.cameras[j]),
        )
        label(28, 14, "TOWN 10 HD     /     MOBILE SENSOR RIG", 16, ui.MINT, "mono")
        label(26, 39, "Crossing in traffic", 42, ui.WHITE, "display")
        ui.show_target(im, d, Image.fromarray(images[j]), view.get("hull"), color)
        if not view.get("hull"):
            d.rectangle((532, 137, 819, 502), fill=ui.PANEL)
            label(676, 305, "Outside view", 22, ui.MUTED, "body", "mt")
        im.paste(self.cloud(run, row, i), (836, 137))
        label(28, 513, f"Ego  {run.speeds[i]:.1f} km/h", 16, ui.MUTED, "mono")
        label(532, 513, f"ID {actor}    {state}", 15, color, "mono")
        label(836, 513, "World trails", 15, ui.MINT, "mono")
        label(
            978, 513, f"{target['hss_returns']} target returns", 15, ui.ORANGE, "mono"
        )
        label(1410, 513, "5 m grid", 15, ui.MUTED, "mono", "rt")
        ui.fisheye_strip(im, d, images, self.cameras, self.order, j, color)

        # The timeline always refers to the camera where the audited event occurred.
        ui.timeline(d, self.shades, i)
        lens = ui.camera_label(self.event["camera"])
        ui.event_footer(
            d, frame, f"{lens} VISIBILITY   /   TEAL  SEEN     ORANGE  HIDDEN"
        )
        return im
