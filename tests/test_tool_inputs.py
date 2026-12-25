"""File-only CLI paths should not need a running CARLA server."""
from contextlib import redirect_stdout, redirect_stderr
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from tools import config_list, data_generate_imageset


class ToolInputTests(unittest.TestCase):
    def test_imageset_requires_a_new_output_and_nonempty_range(self):
        with TemporaryDirectory() as tmp, redirect_stderr(StringIO()):
            target = Path(tmp) / 'training.txt'
            args = [str(target), '3', '9', '--step', '2']
            with self.assertRaises(SystemExit):
                data_generate_imageset.main([*args[:4], '0'])
            self.assertFalse(target.exists())
            data_generate_imageset.main(args)
            with self.assertRaises(SystemExit):
                data_generate_imageset.main([str(target), '1', '2'])
            self.assertEqual(target.read_text(), '000003\n000005\n000007\n')

    def test_config_list_counts_fixed_spawns_and_reports_broken_profiles(self):
        with patch.object(config_list.ConfigManager, 'list_profiles', return_value=['missing', 'default']), \
                redirect_stdout(StringIO()) as out:
            self.assertEqual(config_list.main([]), 1)
        self.assertIn('Error loading profile', out.getvalue())
        self.assertIn('Background vehicles: 63', out.getvalue())
        self.assertIn('tools/config_validate.py', out.getvalue())
