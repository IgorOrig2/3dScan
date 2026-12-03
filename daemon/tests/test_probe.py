import contextlib
import io
import os
import sys
import types
import unittest
from unittest.mock import patch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import senseforge_daemon as daemon

class FakeDevice:
    def supports(self, key):
        return key != 'usb'
    def get_info(self, key):
        if key == 'usb':
            raise RuntimeError('unsupported')
        return {'name': 'SR300', 'serial': 'test', 'firmware': '3.0'}[key]

class ProbeTests(unittest.TestCase):
    def test_optional_usb_info_does_not_abort_probe(self):
        rs = types.SimpleNamespace(camera_info=types.SimpleNamespace(name='name', serial_number='serial', firmware_version='firmware', usb_type_descriptor='usb'), context=lambda: types.SimpleNamespace(query_devices=lambda: [FakeDevice()]))
        with patch.dict(sys.modules, {'pyrealsense2': rs}), patch.object(daemon, 'list_usb_devices', return_value=[{'vid': '8086', 'pid': '0aa5', 'bus': ''}]), contextlib.redirect_stdout(io.StringIO()) as output:
            self.assertEqual(daemon.probe(), 0)
        self.assertIn('librealsense2: 1 device(s)', output.getvalue())
        self.assertIn('usb unknown', output.getvalue())

if __name__ == '__main__':
    unittest.main()
