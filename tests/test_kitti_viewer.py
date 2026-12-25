"""Offline KITTI CLI checks. All cases use file output."""
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from tools import viz_kitti_2d_bbox as viewer


class KittiViewerTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.image = self.root / 'image_2/000001.png'
        self.label = self.root / 'label_2/000001.txt'
        self.image.parent.mkdir()
        self.label.parent.mkdir()
        self.assertTrue(cv2.imwrite(str(self.image), np.zeros((80, 120, 3), np.uint8)))
        self.valid = 'Car 0 0 0 10 10 50 40 1 1 2 0 0 3 0\n'
        self.label.write_text(self.valid)
        self.output = self.root / 'out.png'
        self.single = ['--image', self.image, '--label', self.label, '--save', self.output]
        self.directory = ['--kitti-dir', self.root, '--save', self.root / 'out']

    def cli(self, args, error=None):
        stderr = StringIO()
        with patch('sys.argv', ['viz_kitti_2d_bbox.py', *map(str, args)]), \
                redirect_stdout(StringIO()), redirect_stderr(stderr):
            if error is None:
                viewer.main()
                return
            with self.assertRaises(SystemExit) as exit_code:
                viewer.main()
            self.assertNotEqual(exit_code.exception.code, 0)
            self.assertIn(error, stderr.getvalue())

    def test_empty_label_and_optional_score_are_valid(self):
        self.label.write_text('')
        self.cli(self.single)
        self.assertIsNotNone(cv2.imread(str(self.output)))
        self.label.write_text(self.valid.strip() + ' 0.98\n')
        self.cli(self.directory)
        self.assertIsNotNone(cv2.imread(str(self.root / 'out/000001_annotated.png')))

    def test_missing_or_unreadable_image_fails(self):
        self.image.unlink()
        self.cli(self.single, self.image.name)
        self.cli(self.directory, 'No PNG')
        self.image.write_bytes(b'torn')
        self.cli(self.directory, self.image.name)

    def test_missing_labels_fail_in_both_modes(self):
        self.label.unlink()
        for args in (self.single, self.directory):
            with self.subTest(args=args):
                self.cli(args, self.label.name)

    def test_bad_line_in_valid_file_fails_with_line_number(self):
        for bad in ('Car 0', self.valid.replace('10', 'abc'), self.valid.strip() + ' nan'):
            with self.subTest(bad=bad):
                self.label.write_text(self.valid + bad)
                self.cli(self.single, self.label.name + ':2')
                self.assertFalse(self.output.exists())

    def test_failed_write_is_reported_in_both_modes(self):
        with patch.object(cv2, 'imwrite', return_value=False):
            for args in (self.single, self.directory):
                with self.subTest(args=args):
                    self.cli(args, 'Failed to save')
