"""Reference the Town10HD experiment and exercise the projection independently of CARLA."""
from collections import Counter
from types import SimpleNamespace
import unittest

import numpy as np
import yaml

from config.sensor_catalog import RT_DISTANCE, RT_INSTANCE, RT_RGB
from tests.smoke_rt_lens import inputs, HSS
from tests.validate_rt_lens import directions, residual
from tools.quality.trajectory import project


class LensGeometryTests(unittest.TestCase):
    def setUp(self):
        plans = inputs()
        self.full = yaml.safe_load(plans['triplets'])
        self.baseline = yaml.safe_load(plans['baseline'])
        self.ego = self.full['actors'][0]

    def test_benchmark_only_adds_distance_and_instance(self):
        counts = Counter(s['type'] for s in self.ego['sensors'])
        self.assertEqual(counts, {RT_RGB: 6, RT_DISTANCE: 6, RT_INSTANCE: 6, HSS: 1})
        self.ego['sensors'] = [s for s in self.ego['sensors'] if s['type'] in (RT_RGB, HSS)]
        self.assertEqual(self.full, self.baseline)

    def test_off_axis_rays_and_range_are_not_planar_depth(self):
        s = self.ego['sensors'][0]
        info = dict(camera_model=s['camera_model'], intrinsics_source='explicit',
                    width=s['image_size_x'], height=s['image_size_y'], fov=s['fov'],
                    fx=s['fx']*s['image_size_x'], fy=s['fy']*s['image_size_y'],
                    cx=s['cx']*s['image_size_x'], cy=s['cy']*s['image_size_y'],
                    theta_max_deg=s['theta_max_deg'],
                    distortion_coeffs=[float(k) for k in s['distortion_coeffs'].split(',')])
        y, x, rays = directions(info, step=16)
        points = rays.reshape(-1, 3) * 10
        uv, _ = project(points, info)
        np.testing.assert_allclose(uv, np.column_stack([x.ravel(), y.ravel()]), atol=1e-6)
        plane = np.full((info['height'], info['width']), 10.)
        pose = dict.fromkeys(('x', 'y', 'z', 'roll', 'pitch', 'yaw'), 0.)
        frame = SimpleNamespace(frame=1, distance_m=plane, pose=pose)
        mask = np.ones_like(plane, dtype=bool)
        self.assertLess(residual(points, frame, mask, info)['p95_m'], 1e-6)
        self.assertAlmostEqual(residual(points * 1.2, frame, mask, info)['median_m'], 2.)

    def test_visibility_and_road_diagnostics_preserve_raw_outliers(self):
        info = dict(width=8, height=8, fx=4., fy=4., cx=4., cy=4., fov=170., theta_max_deg=85.,
                    camera_model='kannala_brandt', distortion_coeffs=[0.] * 4)
        pose = dict.fromkeys(('x', 'y', 'z', 'roll', 'pitch', 'yaw'), 0.)
        road = np.ones((8, 8), dtype=np.uint8)
        frame = SimpleNamespace(frame=1, pose=pose, semantic=road, distance_m=np.full((8, 8), 10.))
        errors = []
        points = np.array([[0., 0., 10.], [0., 0., 30.]])
        stats = residual(points, frame, road.astype(bool), info, hss_errors=errors)
        np.testing.assert_allclose(errors, [[0., 20.]])
        self.assertEqual(stats['median_m'], 10.)
        self.assertEqual(stats['frontmost']['samples'], 1)
        self.assertEqual(stats['frontmost']['median_m'], 0.)
        self.assertEqual(stats['road_bilinear']['samples'], 2)
        self.assertEqual(stats['road_bilinear']['median_m'], 10.)
