"""Replay a verified occlusion with true source pixels and a moving-rig point cloud."""

import csv
import json

import cv2
import numpy as np
from PIL import Image, ImageDraw
from transforms3d.euler import euler2mat

if __package__:
    from . import _preview_layout as ui
else:
    import _preview_layout as ui


STATES = {
    "visible": "VISIBLE",
    "occluded": "OCCLUDED",
    "uncertain": "UNCONFIRMED",
    "edge": "FIELD EDGE",
    "outside": "OUT OF VIEW",
    "reference_edge": "REFERENCE EDGE",
}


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
            or len(self.rows) != len(run.frames)
            or any(
                r["frame"] != int(s["frame"]) or abs(r["timestamp"] - t) > 1e-6
                for r, s, t in zip(self.rows, run.frames, run.times)
            )
        ):
            raise ValueError("A passing six-view audit matching this recording is required")
        self.event = self.report["events"][event_index]
        self.name = self.event["person"]
        self.lidar = lidar
        self.cameras = [s.name for s in run.streams]
        self.primary = self.cameras.index(self.event["camera"])
        self.order = sorted(range(6), key=lambda j: round(run.ipm.headings[j]) % 360)
        self.tracks = {
            name: np.array([r["people"][name]["xyz"] for r in self.rows]) for name in self.report["tracks"]
        }
        with (lidar.folder / "poses.csv").open(newline="") as f:
            self.poses = {int(p["frame"]): p for p in csv.DictReader(f)}
        self.sample_colors = {self.name: ui.MINT}
        for name in self.tracks:
            self.sample_colors.setdefault(name, (190, 159, 249))
        self.vehicle_names = {
            actor: name.replace("_", " ").upper() for name, actor in self.report["vehicle_ids"].items()
        }
        self.timeline = [r["people"][self.name]["views"][self.event["camera"]]["state"] for r in self.rows]

    def cloud(self, run, row, i):
        width, height = 574, 366
        im = np.full((height, width, 3), ui.PANEL, np.uint8)

        def uv(xy):
            return np.rint(np.column_stack((width / 2 - xy[:, 1] * 8.2, 310 - xy[:, 0] * 8.2))).astype(
                "int32"
            )

        for metre in range(-35, 45, 5):
            x, y = uv(np.array([[metre, metre]]))[0]
            cv2.line(im, (x, 0), (x, height), ui.LINE, 1)
            cv2.line(im, (0, y), (width, y), ui.LINE, 1)
        frame = row["frame"]
        points = self.lidar.read(run.indices[frame])
        xy = uv(points[:, :2])
        valid = (xy[:, 0] >= 0) & (xy[:, 0] < width) & (xy[:, 1] >= 0) & (xy[:, 1] < height)
        im[xy[valid, 1], xy[valid, 0]] = (
            ui.RANGE_COLORS[np.clip((np.linalg.norm(points[valid, :2], axis=1) * 5).astype(int), 0, 255)]
            * 0.64
        )
        sensor = self.poses[frame]
        rot = euler2mat(*np.deg2rad([float(sensor[k]) for k in ("roll", "pitch", "yaw")]))
        origin = np.array([float(sensor[k]) for k in "xyz"])
        for name, track in self.tracks.items():
            data = row["people"][name]
            color = self.sample_colors[name]
            trail = uv(((track[: i + 1] - origin) @ rot)[:, :2])
            if len(trail) > 1:
                cv2.polylines(im, [trail], False, color, 2, cv2.LINE_AA)
            x, y = trail[-1]
            cv2.circle(im, (x, y), 5, color, 1, cv2.LINE_AA)
            if 0 < x < width - 35 and 12 < y < height:
                cv2.putText(
                    im,
                    str(self.report["tracks"][name]["actor_id"]),
                    (x + 7, y - 5),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.43,
                    color,
                    1,
                    cv2.LINE_AA,
                )
            for x, y in xy[data["hss_indices"]]:
                cv2.circle(im, (x, y), 2, ui.ORANGE if name == self.name else color, -1)
        cv2.fillConvexPoly(im, np.array([[287, 299], [282, 316], [292, 316]], np.int32), ui.WHITE)
        return Image.fromarray(im)

    def compose(self, run, i, images):
        row = self.rows[i]
        frame = row["frame"]
        target = row["people"][self.name]
        views = target["views"]
        j = self.primary
        # Stay on the event camera through reacquisition, then follow into adjacent views.
        if frame > self.event["after"][1] and views[self.cameras[j]]["state"] != "visible":
            j = max(
                range(6),
                key=lambda n: (
                    views[self.cameras[n]]["state"] == "visible",
                    views[self.cameras[n]]["instance_pixels"],
                    n == self.primary,
                ),
            )
        view = views[self.cameras[j]]
        name = self.cameras[j].removeprefix("fisheye_").replace("_", " ").upper()
        actor = self.report["tracks"][self.name]["actor_id"]
        elapsed = run.times[i] - run.times[0]
        state = STATES[view["state"]]
        if (
            self.event["after"][0] <= frame < self.event["after"][0] + 20
            and j == self.primary
            and state == "VISIBLE"
        ):
            state = "REACQUIRED"
        color = (
            ui.ORANGE if view["state"] == "occluded" else ui.MINT if view["state"] == "visible" else ui.MUTED
        )
        im = Image.new("RGB", (ui.W, ui.H), ui.BG)
        d = ImageDraw.Draw(im)

        def label(x, y, value, size=16, tint=ui.WHITE, style="body", anchor="lt"):
            ui.text(d, x, y, value, size, tint, style, anchor)

        label(28, 14, "TOWN 10 HD     /     MOBILE SENSOR RIG", 16, ui.MINT, "mono")
        label(26, 39, "Crossing in traffic", 42, ui.WHITE, "display")
        blocker = self.vehicle_names.get(view.get("blocker")) if view["state"] == "occluded" else None
        observation = f"{state} BY {blocker}" if blocker else state
        label(1410, 15, f"WALKER {actor}   /   {observation}", 20, color, "mono", "rt")
        label(1410, 44, ui.clock(elapsed), 33, ui.WHITE, "mono", "rt")
        d.line((28, 96, 1410, 96), fill=ui.LINE)
        label(28, 109, f"{name}  /  FISHEYE", 17, ui.WHITE, "bold")
        label(532, 109, "TARGET DETAIL", 17, ui.WHITE, "bold")
        label(836, 109, "HSS   /   EGO COORDINATES", 17, ui.WHITE, "bold")
        source = Image.fromarray(images[j])
        sx, sy = source.size
        im.paste(source.resize((488, 366), Image.Resampling.LANCZOS), (28, 137))
        hull = view.get("hull")
        if hull:
            lo, hi = np.min(hull, axis=0), np.max(hull, axis=0)
            ext = np.maximum(hi - lo, 1)
            a, b = (lo + hi) / 2
            # Magnification uses original RGB. Only the wide shot carries the world-box guide.
            h = min(sy, max(49.0, ext[1] * 2.1, ext[0] * 2.1 * 366 / 288))
            w = h * 288 / 366
            a, b = np.clip(a, w / 2, sx - w / 2), np.clip(b, h / 2, sy - h / 2)
            crop = source.crop((round(a - w / 2), round(b - h / 2), round(a + w / 2), round(b + h / 2)))
            im.paste(crop.resize((288, 366), Image.Resampling.BICUBIC), (532, 137))
            x0, y0 = lo * [488 / sx, 366 / sy] + [28, 137]
            x1, y1 = hi * [488 / sx, 366 / sy] + [28, 137]
            d.rectangle((x0 - 2, y0 - 2, x1 + 2, y1 + 2), outline=color, width=2)
        else:
            d.rectangle((532, 137, 819, 502), fill=ui.PANEL)
            label(676, 305, "Outside view", 22, ui.MUTED, "body", "mt")
        im.paste(self.cloud(run, row, i), (836, 137))
        label(28, 513, f"Ego  {run.speeds[i]:.1f} km/h", 16, ui.MUTED, "mono")
        label(532, 513, f"ID {actor}    {state}", 15, color, "mono")
        label(836, 513, "World trails", 15, ui.MINT, "mono")
        label(978, 513, f"{target['hss_returns']} target returns", 15, ui.ORANGE, "mono")
        label(1410, 513, "5 m grid", 15, ui.MUTED, "mono", "rt")
        for rank, n in enumerate(self.order):
            x = 28 + rank * 233
            thumb = Image.fromarray(images[n]).resize((218, 164), Image.Resampling.LANCZOS)
            im.paste(thumb, (x, 551))
            d.rectangle(
                (x, 551, x + 217, 714), outline=color if n == j else ui.LINE, width=2 if n == j else 1
            )
            label(
                x,
                722,
                self.cameras[n].removeprefix("fisheye_").replace("_", " ").upper(),
                14,
                ui.MUTED,
                "mono",
            )
        # The timeline always refers to the camera where the audited event occurred.
        x_at = lambda k: 28 + round(1380 * k / len(self.rows))
        for k, s in enumerate(self.timeline):
            shade = ui.ORANGE if s == "occluded" else ui.MINT if s == "visible" else ui.LINE
            d.rectangle((x_at(k), 750, x_at(k + 1), 755), fill=shade)
        d.line((x_at(i), 745, x_at(i), 761), fill=ui.WHITE, width=3)
        label(28, 778, f"WORLD FRAME {frame}", 15, ui.WHITE, "mono")
        lens = self.event["camera"].removeprefix("fisheye_").replace("_", " ").upper()
        label(720, 778, f"{lens} VISIBILITY   /   TEAL  SEEN     ORANGE  HIDDEN", 15, ui.MUTED, "mono", "mt")
        label(1410, 778, "20 Hz   /   SIMULATION TIME", 15, ui.WHITE, "mono", "rt")
        return im
