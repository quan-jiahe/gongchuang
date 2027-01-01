"""Local monitoring tests. All generated weights live in temporary directories."""
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
import json
import unittest
from unittest.mock import patch

from b3.cli import parser, train
from b3.feed import publish


class MonitorTests(unittest.TestCase):
    def test_locked_snapshot_preserves_last_version(self):
        with TemporaryDirectory() as path:
            target = Path(path) / 'actor.npz'
            publish(target, b'first')
            with patch('b3.feed.os.replace', side_effect=PermissionError), patch('b3.feed.time.sleep'):
                with self.assertRaises(PermissionError):
                    publish(target, b'incomplete')
            self.assertEqual(target.read_bytes(), b'first')
            publish(target, b'next')
            self.assertEqual(target.read_bytes(), b'next')

    def test_save_stop_does_not_fake_an_update(self):
        with TemporaryDirectory() as path:
            stop = Event()
            stop.set()
            a = parser().parse_args(['train', '--preview', '--stage', 'solo', '--steps',
                                     '256', '--run', path, '--device', 'cpu'])
            train(a, stop)
            status = json.loads((a.run / 'progress.json').read_bytes())
            self.assertEqual(status['phase'], 'stopped')
            self.assertLess(status['step'], 256)
            self.assertEqual(status['version'], 0)
            self.assertFalse((a.run / 'actor.npz').exists())
            self.assertTrue((a.run / 'policy.zip').is_file())
            self.assertFalse((a.run / 'policy.partial.zip').exists())
