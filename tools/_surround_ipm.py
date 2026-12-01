"""Metric inverse perspective mapping from recorded CARLA optical-to-body extrinsics."""
import math

import cv2
import numpy as np
from transforms3d.euler import euler2mat


def optical_pose(metadata):
    pose = metadata['transform']['relative_to_parent']
    rpy = np.deg2rad([pose[k] for k in ('roll', 'pitch', 'yaw')])
    position = np.array([pose[k] for k in 'xyz'], dtype=float)
    if not (np.isfinite(rpy).all() and np.isfinite(position).all()):
        raise ValueError('Non-finite optical extrinsics')
    return euler2mat(*rpy), position


class SurroundIPM:
    size = 500
    metres_per_pixel = .04

    def __init__(self, streams, footprint):
        if len(streams) not in (4, 6):
            raise ValueError('A surround rig needs four or six calibrated fisheyes')
        grid = ((self.size - 1) / 2 - np.arange(self.size)) * self.metres_per_pixel
        x, y = np.meshgrid(grid, grid, indexing='ij')  # up = forwards, left = vehicle left
        self.ground = np.stack((x, y, np.zeros_like(x)), axis=-1)
        xmin, xmax, ymin, ymax = (float(footprint[k]) for k in ('x_min', 'x_max', 'y_min', 'y_max'))
        if not (np.isfinite([xmin, xmax, ymin, ymax]).all() and xmin < xmax and ymin < ymax):
            raise ValueError('Invalid vehicle footprint in metres')
        self.body = (x >= xmin) & (x <= xmax) & (y >= ymin) & (y <= ymax)
        self.maps = []
        self.headings = []
        self.shapes = []
        self.corners_in_fov = []
        weights = []
        for stream in streams:
            meta = stream.metadata
            info = meta['camera_info']
            if info['camera_model'] != 'kannala_brandt' or info['intrinsics_source'] != 'explicit':
                raise ValueError(f'{stream.name}: expected explicit Kannala–Brandt pixel intrinsics')
            fx, fy, cx, cy = (float(info[k]) for k in ('fx', 'fy', 'cx', 'cy'))
            coeff = info['distortion_coeffs']
            if (len(coeff) != 4 or not np.isfinite([fx, fy, cx, cy, *coeff]).all() or min(fx, fy) <= 0):
                raise ValueError(f'{stream.name}: invalid fisheye calibration')
            w, h = int(info['width']), int(info['height'])
            rotation, origin = optical_pose(meta)
            # For row vectors, right multiplication by R maps body to optical.
            delta = self.ground - origin
            a, b, c = np.moveaxis(delta @ rotation, -1, 0)
            radius = np.hypot(a, b)
            theta = np.arctan2(radius, c)
            t2 = theta**2
            k1, k2, k3, k4 = coeff
            distorted = theta * (1 + t2 * (k1 + t2 * (k2 + t2 * (k3 + t2 * k4))))
            scale = np.divide(distorted, radius, out=np.zeros_like(radius), where=radius > 0)
            # CARLA rays use viewport UV at pixel centres, OpenCV samples at integer centres.
            u, v = cx - .5 + fx*a*scale, cy - .5 + fy*b*scale
            edge = np.minimum.reduce([u, w - 1 - u, v, h - 1 - v])
            heading = math.atan2(rotation[1, 2], rotation[0, 2])
            # A perimeter-mounted lens can look down beside its own flank even when
            # the ground point lies behind its horizontal heading. Exclude rays
            # crossing inboard from its mounting face to avoid seeing the car.
            face = np.argmin(np.abs([origin[0]-xmax, origin[0]-xmin, origin[1]-ymax, origin[1]-ymin]))
            outward = (delta[:, :, 0], -delta[:, :, 0], delta[:, :, 1], -delta[:, :, 1])[face]
            # The 1.0 package can repeat border rays if the capture FOV is
            # narrower than the explicit calibration, even with explicit fx/fy.
            limit = math.radians(min(85., float(info['fov'])/2, float(info['theta_max_deg']) or 85.))
            corner = math.hypot(max(abs(.5-cx), abs(w-.5-cx))/fx, max(abs(.5-cy), abs(h-.5-cy))/fy)
            domain = np.linspace(0, limit, 128)
            radii = np.polynomial.polynomial.polyval(domain, [0, 1, 0, k1, 0, k2, 0, k3, 0, k4])
            if not np.all(np.diff(radii) > 0):
                raise ValueError(f'{stream.name}: lens must have increasing radius over its usable field')
            self.corners_in_fov.append(bool(corner <= radii[-1]))
            valid = (theta < limit) & (edge > 1) & (outward >= 0) & ~self.body
            # Feather the angular bisectors and attenuate the last few image pixels.
            weight = np.clip(np.cos(theta), 0, 1)**6 * np.clip(edge / 16, 0, 1)
            weights.append(np.where(valid, weight, 0).astype(np.float32))
            self.maps.append(cv2.convertMaps(u.astype('f'), v.astype('f'), cv2.CV_16SC2))
            self.shapes.append((h, w, 3))
            self.headings.append(math.degrees(heading) % 360)

        headings = np.sort(self.headings)
        if np.diff(np.r_[headings, headings[0]+360]).max() > 105:
            raise ValueError('Optical axes do not form a surround rig (azimuth gap exceeds 105 degrees)')
        self.coverage = np.count_nonzero(weights, axis=0).astype(np.uint8)
        total = np.sum(weights, axis=0)
        self.weights = [np.divide(w, total, out=np.zeros_like(w), where=total > 0) for w in weights]
        ring = (np.hypot(x, y) >= 3) & (np.hypot(x, y) <= 8) & ~self.body
        self.stats = {
            'ring_radius_m': [3, 8], 'one_or_more_fraction': float(np.mean(self.coverage[ring] >= 1)),
            'two_or_more_fraction': float(np.mean(self.coverage[ring] >= 2)),
        }

    def stitch(self, images):
        result = np.zeros((self.size, self.size, 3), np.float32)
        for image, shape, maps, weight in zip(images, self.shapes, self.maps, self.weights, strict=True):
            if image.shape != shape or image.dtype != np.uint8:
                raise ValueError(f'Expected a uint8 RGB image of shape {shape}, got {image.shape} {image.dtype}')
            warped = cv2.remap(image, *maps, cv2.INTER_LINEAR)
            result += warped * weight[:, :, None]
        return np.rint(result).astype(np.uint8)
