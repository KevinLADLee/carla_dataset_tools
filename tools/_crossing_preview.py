"""Crossing replay composed from six recorded views, the actual HSS cloud and the verified track."""

import json

import cv2
import numpy as np
from PIL import Image

if __package__:
    from . import _preview_layout as ui
else:
    import _preview_layout as ui


class CrossingReplay:
    def __init__(self, run, lidar):
        if not run.ipm or len(run.streams) != 6:
            raise ValueError("Crossing playback needs the six-camera surround rig")
        self.lidar = lidar
        self.report = json.loads((run.root / "crossing_acceptance.json").read_text())
        self.rows = self.report["frames"]
        if (
            self.report["run"] != run.root.name
            or self.report["actor"]
            != run.meta["pedestrians"]["actors"][self.report["name"]]["actor_id"]
            or not ui.matches_clock(run, self.rows)
        ):
            raise ValueError("Crossing evidence does not match the selected recording")
        self.cameras = [s.name for s in run.streams]
        self.front = next(
            j for j, name in enumerate(self.cameras) if name == "fisheye_front"
        )
        self.target_track = np.array([row["target_lidar"][:2] for row in self.rows])
        self.order = ui.camera_order(run.ipm)

    def compose(self, run, i, images):
        row = self.rows[i]
        im, d, show = ui.canvas()
        target, time = self.report["actor"], run.times[i] - run.times[0]
        show(32, 20, "TOWN 10 HD     /     PEDESTRIAN CAPTURE", 18, ui.MINT, "mono")
        show(30, 46, "Crosswalk", 49, ui.WHITE, "display")
        if row["arrived"]:
            phase = "ARRIVED"
        else:
            phase = "ON DRIVING LANE" if row["on_lane"] else "AT ROADSIDE"
        show(1406, 28, f"WALKER {target}   /   {phase}", 18, ui.ORANGE, "mono", "rt")
        show(1406, 56, ui.clock(time), 36, ui.WHITE, "mono", "rt")
        d.line((32, 105, 1408, 105), fill=ui.LINE)

        for x, title in (
            (32, "Front fisheye"),
            (560, "Pedestrian detail"),
            (837, "Hybrid solid-state LiDAR"),
        ):
            show(x, 121, title, 22, ui.WHITE, "bold")
        source = Image.fromarray(images[self.front])
        hull = row["boxes"].get("fisheye_front")
        ui.show_target(im, d, source, hull, ui.ORANGE, parked=True)
        d.rectangle((560, 156, 814, 539), outline=ui.LINE)
        points = self.lidar.read(run.indices[row["frame"]])
        cloud, uv, pixels = ui.cloud_plane(points, parked=True)
        track = pixels(self.target_track[: i + 1])
        if len(track) > 1:
            cv2.polylines(cloud, [track], False, ui.MINT, 2, cv2.LINE_AA)
        hits = row["hss_indices"]
        for x, y in uv[hits]:
            cv2.circle(cloud, (x, y), 2, ui.ORANGE, -1, cv2.LINE_AA)
        cv2.circle(cloud, tuple(track[-1]), 9, ui.MINT, 1, cv2.LINE_AA)
        cv2.fillConvexPoly(
            cloud, np.array([[285, 352], [280, 365], [290, 365]], np.int32), ui.WHITE
        )
        im.paste(Image.fromarray(cloud), (837, 156))
        show(850, 166, "FORWARD UP     GRID  5 m", 15, ui.WHITE, "mono")
        d.line((850, 518, 877, 518), fill=ui.MINT, width=3)
        show(884, 512, "TRACK", 14, ui.MINT, "mono")
        d.ellipse((975, 515, 982, 522), fill=ui.ORANGE)
        show(990, 512, f"{len(hits)} BOX RETURNS", 14, ui.ORANGE, "mono")

        ui.fisheye_strip(
            im, d, images, self.cameras, self.order, None, ui.ORANGE, boxes=row["boxes"]
        )
        x = 32 + round(1376 * i / max(1, len(self.rows) - 1))
        d.line((32, 764, 1408, 764), fill=ui.LINE, width=2)
        d.line((32, 764, x, 764), fill=ui.MINT, width=3)
        frame = f"FRAME {row['frame']}    /    RGB × 6  +  HSS"
        rate = f"{run.meta['frame_rate']:g} Hz   /   SIMULATION TIME"
        show(32, 780, frame, 15, ui.WHITE, "mono")
        show(1408, 780, rate, 15, ui.MUTED, "mono", "rt")
        return im
