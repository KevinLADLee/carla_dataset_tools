"""Metric inverse perspective mapping from recorded CARLA optical-to-body extrinsics."""

import json
import math

import cv2
import numpy as np
from transforms3d.euler import euler2mat


def preferred_actor(root, meta):
    from core.recording_index import inside

    parents = {s["parent"] for s in meta["sensors"].values()}
    available = [
        name
        for name in meta["actors"]
        if name in parents or (inside(root, name) / "vehicle_status.csv").is_file()
    ]
    return min(available, key=lambda name: "ego" not in name.lower(), default=None)


def fisheyes(meta, actor):
    """Manifest order is significant for camera pairings and event ties."""
    return [
        key.rsplit("/", 1)[-1]
        for key, s in meta["sensors"].items()
        if s["parent"] == actor
        and s["type"] == "sensor.camera.rt_lens"
        and s.get("camera_model") == "kannala_brandt"
    ]


def pose(row):
    from core.geometry import pose_components

    return pose_components(row)


def usable_angle(info):
    # Projection above 85 degrees can duplicate border rays, even with explicit intrinsics.
    return math.radians(
        min(85.0, float(info["fov"]) / 2, float(info["theta_max_deg"]) or 85.0)
    )


def reference_rays(x, y, ref):
    right = (x + 0.5 - ref["cx"]) / ref["fx"]
    down = (y + 0.5 - ref["cy"]) / ref["fy"]
    return np.column_stack((right, down, np.ones_like(x, dtype=float)))


def fisheye_pixels(rays, info):
    k = np.diag([info["fx"], info["fy"], 1.0])
    k[:2, 2] = [info["cx"] - 0.5, info["cy"] - 0.5]
    points = np.ascontiguousarray(rays.reshape(-1, 1, 3))
    coeffs = np.asarray(info["distortion_coeffs"])
    zero = np.zeros(3)
    uv, _ = cv2.fisheye.projectPoints(points, zero, zero, k, coeffs)
    return uv.reshape(-1, 2)


def optical_pose(metadata):
    pose = metadata["transform"]["relative_to_parent"]
    rpy = np.deg2rad([pose[k] for k in ("roll", "pitch", "yaw")])
    position = np.array([pose[k] for k in "xyz"], dtype=float)
    if not (np.isfinite(rpy).all() and np.isfinite(position).all()):
        raise ValueError("Non-finite optical extrinsics")
    return euler2mat(*rpy), position


class SurroundIPM:
    size, metres_per_pixel = 500, 0.04

    @staticmethod
    def heading(rotation):
        x, y, _ = rotation[:, 2]
        return math.degrees(math.atan2(y, x)) % 360

    @staticmethod
    def max_gap(headings):
        angles = np.sort(headings)
        return np.diff(np.r_[angles, angles[0] + 360]).max()

    @classmethod
    def detect(cls, rig, lenses):
        """A partial arc is valid for preview but cannot cover a ground-plane mosaic."""
        bearings = [cls.heading(optical_pose(lens.metadata)[0]) for lens in lenses]
        path = rig / "vehicle_metadata.json"
        meta = json.loads(path.read_text()) if path.exists() else {}
        if "footprint_xy_m" in meta and cls.max_gap(bearings) <= 105:
            return cls(lenses, meta["footprint_xy_m"])

    def __init__(self, streams, footprint):
        if len(streams) not in (4, 6):
            raise ValueError("A surround rig needs four or six calibrated fisheyes")
        grid = ((self.size - 1) / 2 - np.arange(self.size)) * self.metres_per_pixel
        # Forward projects up and the vehicle's left side projects left.
        x, y = np.meshgrid(grid, grid, indexing="ij")
        self.ground = np.stack((x, y, np.zeros_like(x)), axis=-1)
        xmin, xmax, ymin, ymax = (
            float(footprint[k]) for k in ("x_min", "x_max", "y_min", "y_max")
        )
        if not (
            np.isfinite([xmin, xmax, ymin, ymax]).all() and xmin < xmax and ymin < ymax
        ):
            raise ValueError("Invalid vehicle footprint in metres")
        self.body = (x >= xmin) & (x <= xmax) & (y >= ymin) & (y <= ymax)
        self.maps, self.headings, self.shapes = [], [], []
        self.corners_in_fov, weights = [], []
        for stream in streams:
            info = stream.metadata["camera_info"]
            if (
                info["camera_model"] != "kannala_brandt"
                or info["intrinsics_source"] != "explicit"
            ):
                raise ValueError(
                    f"{stream.name}: expected explicit Kannala–Brandt pixel intrinsics"
                )
            fx, fy, cx, cy = (float(info[k]) for k in ("fx", "fy", "cx", "cy"))
            coeff = info["distortion_coeffs"]
            if (
                len(coeff) != 4
                or not np.isfinite([fx, fy, cx, cy, *coeff]).all()
                or min(fx, fy) <= 0
            ):
                raise ValueError(f"{stream.name}: invalid fisheye calibration")
            w, h = int(info["width"]), int(info["height"])
            rotation, origin = optical_pose(stream.metadata)
            # For row vectors, right multiplication by R maps body to optical.
            delta = self.ground - origin
            a, b, c = np.moveaxis(delta @ rotation, -1, 0)
            radius = np.hypot(a, b)
            theta = np.arctan2(radius, c)
            t2, (k1, k2, k3, k4) = theta**2, coeff
            distorted = theta * (1 + t2 * (k1 + t2 * (k2 + t2 * (k3 + t2 * k4))))
            scale = np.divide(
                distorted, radius, out=np.zeros_like(radius), where=radius > 0
            )
            # CARLA rays use viewport UV at pixel centres, OpenCV samples at integer centres.
            u, v = cx - 0.5 + fx * a * scale, cy - 0.5 + fy * b * scale
            edge = np.minimum.reduce([u, w - 1 - u, v, h - 1 - v])
            # Exclude rays crossing inboard from the mounting face, even if the lens looks down.
            distances = np.abs(origin[:2, None] - [[xmax, xmin], [ymax, ymin]])
            axis, side = divmod(distances.argmin(), 2)
            outward = delta[:, :, axis] * (1 if side == 0 else -1)
            limit = usable_angle(info)
            corner = math.hypot(
                max(abs(0.5 - cx), abs(w - 0.5 - cx)) / fx,
                max(abs(0.5 - cy), abs(h - 0.5 - cy)) / fy,
            )
            radii = np.polynomial.polynomial.polyval(
                np.linspace(0, limit, 128), [0, 1, 0, k1, 0, k2, 0, k3, 0, k4]
            )
            if not np.all(np.diff(radii) > 0):
                raise ValueError(
                    f"{stream.name}: lens must have increasing radius over its usable field"
                )
            self.corners_in_fov.append(bool(corner <= radii[-1]))
            valid = (theta < limit) & (edge > 1) & (outward >= 0) & ~self.body
            # Feather the angular bisectors and attenuate the last few image pixels.
            weight = np.clip(np.cos(theta), 0, 1) ** 6 * np.clip(edge / 16, 0, 1)
            weights.append(np.where(valid, weight, 0).astype(np.float32))
            self.maps.append(
                cv2.convertMaps(u.astype("f"), v.astype("f"), cv2.CV_16SC2)
            )
            self.shapes.append((h, w, 3))
            self.headings.append(self.heading(rotation))

        if self.max_gap(self.headings) > 105:
            raise ValueError(
                "Optical axes do not form a surround rig (azimuth gap exceeds 105 degrees)"
            )
        self.coverage = np.count_nonzero(weights, axis=0).astype(np.uint8)
        total = np.sum(weights, axis=0)
        self.weights = [
            np.divide(w, total, out=np.zeros_like(w), where=total > 0) for w in weights
        ]
        radius = np.hypot(x, y)
        ring = (radius >= 3) & (radius <= 8) & ~self.body
        self.stats = dict(
            ring_radius_m=[3, 8],
            one_or_more_fraction=float(np.mean(self.coverage[ring] >= 1)),
            two_or_more_fraction=float(np.mean(self.coverage[ring] >= 2)),
        )

    def stitch(self, images):
        result = np.zeros((self.size, self.size, 3), np.float32)
        for image, shape, maps, weight in zip(
            images, self.shapes, self.maps, self.weights, strict=True
        ):
            if image.shape != shape or image.dtype != np.uint8:
                raise ValueError(
                    f"Expected a uint8 RGB image of shape {shape}, got {image.shape} {image.dtype}"
                )
            result += cv2.remap(image, *maps, cv2.INTER_LINEAR) * weight[:, :, None]
        return np.rint(result).astype(np.uint8)
