"""A synthetic perimeter rig supplies optical axes and ground landmarks with known pixels."""
from dataclasses import dataclass
from pathlib import Path
import csv
import json
from tempfile import TemporaryDirectory
import unittest

import cv2
import numpy as np
from transforms3d.euler import euler2mat, mat2euler

from tools._surround_ipm import SurroundIPM, optical_pose
from tools.preview_recording import Recording, export_ipm


@dataclass
class Camera:
    name: str
    metadata: dict


FOOTPRINT = dict(x_min=-2, x_max=2, y_min=-1, y_max=1)


def cameras(count):
    optical_to_forward = np.array([[0, 0, 1], [-1, 0, 0], [0, -1, 0]])
    result = []
    for i in range(count):
        yaw = 2*np.pi*i/count
        rotation = euler2mat(0, np.deg2rad(28), yaw) @ optical_to_forward
        roll, pitch, heading = np.rad2deg(mat2euler(rotation))
        pose = dict(x=2*np.cos(yaw), y=np.sin(yaw), z=1.5, roll=roll, pitch=pitch, yaw=heading)
        info = dict(width=320, height=240, fx=96., fy=96., cx=160., cy=120., fov=170., theta_max_deg=85.,
                    camera_model='kannala_brandt',
                    intrinsics_source='explicit', distortion_coeffs=[.03, .001, 0., 0.])
        result.append(Camera(f'cam{i}', {'transform': {'relative_to_parent': pose}, 'camera_info': info}))
    return result


class SurroundTests(unittest.TestCase):
    def test_four_and_six_facing_out_and_masked(self):
        for count in (4, 6):
            with self.subTest(count=count):
                cams = cameras(count)
                ipm = SurroundIPM(cams, FOOTPRINT)
                self.assertGreater(ipm.stats['one_or_more_fraction'], .98)
                colors = [np.full((240, 320, 3), 200, np.uint8) for _ in cams]
                image = ipm.stitch(colors)
                np.testing.assert_array_equal(image[ipm.coverage > 0], 200)
                np.testing.assert_array_equal(image[ipm.body], 0)
                np.testing.assert_array_equal(ipm.coverage[ipm.body], 0)
                # A forward, left-of-centre road marker projects left in the front lens.
                row, col = 100, 211
                world = ipm.ground[row, col]
                self.assertGreater(world[0], 0)
                self.assertGreater(world[1], 0)
                rotation, pos = optical_pose(cams[0].metadata)
                local = rotation.T @ (world-pos)
                intrinsics = np.array([[96., 0., 159.5], [0., 96., 119.5], [0., 0., 1.]])
                xy, _ = cv2.fisheye.projectPoints(local.reshape(1,1,3), np.zeros(3), np.zeros(3),
                                                   intrinsics, np.array([.03,.001,0.,0.]))
                u, v = cv2.convertMaps(*ipm.maps[0], cv2.CV_32FC1)
                np.testing.assert_allclose([u[row,col], v[row,col]], xy.ravel(), atol=.017)
                self.assertLess(u[row,col], 159.5)

    def test_forward_only_and_bad_calibration(self):
        cams = cameras(4)
        with self.assertRaisesRegex(ValueError, 'azimuth gap'):
            SurroundIPM([cams[0]]*4, FOOTPRINT)
        cams[1].metadata['camera_info']['distortion_coeffs'] = [0, 0]
        with self.assertRaisesRegex(ValueError, 'invalid fisheye calibration'):
            SurroundIPM(cams, FOOTPRINT)

    def test_native_capture_fov_limits_explicit_calibration(self):
        cams = cameras(6)
        for cam in cams:
            cam.metadata['camera_info'].update(fx=128., fy=128.)
        full = SurroundIPM(cams, FOOTPRINT)
        self.assertTrue(all(full.corners_in_fov))
        # Same intrinsics with the native 90° default repeated border rays on CARLA 1.0.
        for cam in cams:
            cam.metadata['camera_info']['fov'] = 90.
        clamped = SurroundIPM(cams, FOOTPRINT)
        self.assertFalse(any(clamped.corners_in_fov))
        self.assertGreater(full.stats['two_or_more_fraction'], .70)
        self.assertLess(clamped.stats['two_or_more_fraction'], full.stats['two_or_more_fraction'] / 2)

    def test_capture_index_pose_sync_and_complete_export(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            rig = root / 'ego'
            rig.mkdir()
            cams = cameras(4)
            sensors = {s.name: {'parent': 'ego', 'type': 'sensor.camera.rt_lens', 'camera_model': 'kannala_brandt'}
                       for s in cams}
            (root/'dataset_info.json').write_text(json.dumps({'map': 'Town10HD_Opt', 'actors': {'ego': {}},
                                                             'frame_rate': 20, 'sensors': sensors}))
            (rig/'vehicle_metadata.json').write_text(json.dumps({'footprint_xy_m': FOOTPRINT}))
            clock = 'frame,timestamp\n101,5.05\n102,5.1\n'
            (root/'master_index.csv').write_text(clock)
            with (rig/'sensor_index.csv').open('w', newline='') as f:
                writer = csv.writer(f)
                writer.writerow(['frame', 'timestamp', *(s.name+'_file' for s in cams)])
                for n in (101, 102):
                    writer.writerow([n, n*.05, *([f'{n:010}.png'] * 4)])
            for s in cams:
                folder = rig / s.name
                folder.mkdir()
                (folder/'poses.csv').write_text(clock)
                (folder/'sensor_metadata.json').write_text(json.dumps(s.metadata))
                for n in (101, 102):
                    cv2.imwrite(str(folder/f'{n:010}.png'), np.full((240, 320, 3), n, np.uint8))
            run = Recording(root)
            dest = root/'ipm'
            export_ipm(run, dest)
            rgba = cv2.imread(str(dest/'0000000102.png'), cv2.IMREAD_UNCHANGED)
            np.testing.assert_array_equal(rgba[run.ipm.body, 3], 0)
            np.testing.assert_array_equal(rgba[run.ipm.coverage > 0, 3], 255)
            self.assertEqual((dest/'index.csv').read_text().splitlines()[-1], '102,5.1,0000000102.png')
            self.assertIsNone(Recording(root, primary='cam0').ipm)
            (rig/'cam0'/'poses.csv').write_text(clock.replace('5.1\n', '5.2\n'))
            with self.assertRaisesRegex(ValueError, 'misaligned cam0 at frame 102'):
                Recording(root)
