import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import threading
from types import SimpleNamespace
import unittest
import urllib.request
from unittest.mock import Mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
from console_hardware import LinuxGpuSampler, SystemDiskSampler


class DiskTests(unittest.TestCase):
    def test_rates_use_actual_monotonic_interval_and_cache(self):
        reader = Mock(side_effect=[SimpleNamespace(read_bytes=100, write_bytes=200),
                                   SimpleNamespace(read_bytes=500, write_bytes=1000)])
        sampler = SystemDiskSampler(reader, Mock(side_effect=[10, 12]), Mock(side_effect=[100, 90]))
        sampler.sample()
        self.assertIsNone(sampler.snapshot()['system_disk_read_bytes_per_second'])
        sampler.sample()
        value = sampler.snapshot()
        self.assertEqual(value['system_disk_read_bytes_per_second'], 200)
        self.assertEqual(value['system_disk_write_bytes_per_second'], 400)
        self.assertEqual(value['interval_ms'], 2000)
        self.assertEqual(value['sampled_at_ms'], 90000)
        for _ in range(20):
            self.assertEqual(sampler.snapshot(), value)
        self.assertEqual(reader.call_count, 2)
        value['status'] = 'tampered'
        self.assertEqual(sampler.snapshot()['status'], 'ready')

    def test_failures_reset_and_recovery_never_publish_false_zero_or_negative(self):
        counts = lambda n: SimpleNamespace(read_bytes=n, write_bytes=2*n)
        reader = Mock(side_effect=[counts(100), None, counts(200), OSError(),
                                   counts(300), counts(10), counts(20), counts(20)])
        sampler = SystemDiskSampler(reader, Mock(side_effect=range(10)), lambda: 100)
        for _ in range(6):
            sampler.sample()
            self.assertIsNone(sampler.snapshot()['system_disk_read_bytes_per_second'])
        sampler.sample()
        self.assertEqual(sampler.snapshot()['system_disk_read_bytes_per_second'], 10)
        sampler.sample()
        self.assertEqual(sampler.snapshot()['system_disk_read_bytes_per_second'], 0)

    def test_sampler_lifecycle(self):
        read = threading.Event()
        def reader():
            read.set()
            return None
        sampler = SystemDiskSampler(reader).start()
        try:
            self.assertTrue(read.wait(2))
            self.assertIs(sampler.start(), sampler)
        finally:
            sampler.close()
        self.assertFalse(sampler.thread.is_alive())

    def test_http_endpoint_is_independent_of_engine_and_uses_security_guard(self):
        spec = importlib.util.spec_from_file_location('hardware_console', ROOT / 'scripts/local-console.py')
        console = importlib.util.module_from_spec(spec); spec.loader.exec_module(console)
        server = console.Server(('127.0.0.1', 0), console.Handler)
        server.hardware = SystemDiskSampler(lambda: None)
        server.control = SimpleNamespace(port=server.server_port)
        worker = threading.Thread(target=server.serve_forever, daemon=True); worker.start()
        try:
            url = f'http://127.0.0.1:{server.server_port}/api/launcher/hardware'
            with urllib.request.urlopen(url) as response:
                value = json.load(response)
                self.assertEqual(value['scope'], 'system')
                self.assertEqual(value['source'], 'psutil')
            request = urllib.request.Request(url, headers={'Sec-Fetch-Site': 'cross-site'})
            with self.assertRaises(urllib.error.HTTPError) as error:
                urllib.request.urlopen(request)
            self.assertEqual(error.exception.code, 403)
        finally:
            server.shutdown(); worker.join(); server.server_close()


class LinuxGpuSamplerTests(unittest.TestCase):
    @staticmethod
    def write(root, relative, value):
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(value)

    def test_reads_kfd_ordered_amdgpu_sysfs(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.write(root, 'class/kfd/kfd/topology/nodes/0/properties', 'simd_count 0\nunique_id 0\n')
            self.write(root, 'class/kfd/kfd/topology/nodes/1/properties',
                       'simd_count 168\nunique_id 12959848570594563142\ndrm_render_minor 128\n')
            self.write(root, 'class/kfd/kfd/topology/nodes/2/properties',
                       'simd_count 4\nunique_id 0\ndrm_render_minor 129\n')
            gpu = 'class/drm/renderD128/device/'
            self.write(root, gpu + 'mem_info_vram_total', '21458059264\n')
            self.write(root, gpu + 'mem_info_vram_used', '21176721408\n')
            self.write(root, gpu + 'gpu_busy_percent', '99\n')
            self.write(root, gpu + 'current_link_speed', '16.0 GT/s PCIe\n')
            self.write(root, gpu + 'current_link_width', '16\n')
            self.write(root, gpu + 'uevent', 'DRIVER=amdgpu\nPCI_SLOT_NAME=0000:03:00.0\n')
            self.write(root, gpu + 'hwmon/hwmon4/temp1_input', '55000\n')
            self.write(root, gpu + 'hwmon/hwmon4/power1_average', '252000000\n')
            self.write(root, gpu + 'hwmon/hwmon4/power1_cap', '257000000\n')
            igpu = 'class/drm/renderD129/device/'
            self.write(root, igpu + 'mem_info_vram_total', '2147483648\n')
            self.write(root, igpu + 'mem_info_vram_used', '1895776256\n')
            self.write(root, igpu + 'gpu_busy_percent', '100\n')
            self.write(root, igpu + 'uevent', 'PCI_SLOT_NAME=0000:15:00.0\n')
            self.write(root, igpu + 'hwmon/hwmon5/temp1_input', '38000\n')
            self.write(root, igpu + 'hwmon/hwmon5/power1_input', '48647000\n')
            sampler = LinuxGpuSampler(root=tmp, names={'GPU-b3daa19c59249446': 'AMD Radeon RX 7900 XT'})
            sampler.sample()
            value = sampler.snapshot()
            self.assertEqual(value['gpu_status'], 'ready')
            self.assertGreaterEqual(value['gpu_sampled_at_ms'], 0)
            discrete, integrated = value['gpus']
            self.assertEqual(discrete['uuid'], 'GPU-b3daa19c59249446')
            self.assertEqual(discrete['hip_ordinal'], 0)
            self.assertEqual(discrete['name'], 'AMD Radeon RX 7900 XT')
            self.assertEqual(discrete['pci_bus_id'], '0000:03:00.0')
            self.assertEqual(discrete['total_bytes'], 21458059264)
            self.assertEqual(discrete['used_bytes'], 21176721408)
            self.assertEqual(discrete['utilization_percent'], 99)
            self.assertEqual(discrete['temperature_c'], 55)
            self.assertEqual(discrete['power_w'], 252)
            self.assertEqual(discrete['power_limit_w'], 257)
            self.assertEqual((discrete['pcie_generation'], discrete['pcie_width']), (4, 16))
            self.assertEqual(discrete['unavailable_metrics'], [])
            self.assertEqual(integrated['uuid'], 'GPU-0000000000000000')
            self.assertEqual(integrated['hip_ordinal'], 1)
            self.assertEqual(integrated['name'], 'AMD GPU 0000:15:00.0')
            self.assertEqual(integrated['power_w'], 48.647)
            self.assertIsNone(integrated['pcie_generation'])

    def test_missing_files_are_reported_not_zeroed(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.write(root, 'class/kfd/kfd/topology/nodes/1/properties',
                       'simd_count 168\nunique_id 7\ndrm_render_minor 128\n')
            self.write(root, 'class/drm/renderD128/device/mem_info_vram_total', '1024\n')
            sampler = LinuxGpuSampler(root=tmp, names={})
            sampler.sample()
            value = sampler.snapshot()
            gpu = value['gpus'][0]
            self.assertEqual(gpu['total_bytes'], 1024)
            for key in ('used_bytes', 'utilization_percent', 'temperature_c', 'power_w'):
                self.assertIsNone(gpu[key])
                self.assertIn(key, gpu['unavailable_metrics'])
            sampler.value = {'sampled_at_ms': 1, 'gpus': [gpu]}
            stale = sampler.snapshot()
            self.assertEqual((stale['gpus'], stale['gpu_status']), ([], 'unavailable'))

    def test_mixed_amd_cards_and_missing_render_minor(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.write(root, 'class/kfd/kfd/topology/nodes/1/properties',
                       'simd_count 168\nunique_id 1\ndrm_render_minor 128\n')
            # Older topology can omit drm_render_minor; the card node still carries unique_id.
            self.write(root, 'class/kfd/kfd/topology/nodes/2/properties',
                       'simd_count 96\nunique_id 2\n')
            self.write(root, 'class/drm/renderD128/device/mem_info_vram_total', '25753026560\n')
            self.write(root, 'class/drm/renderD128/device/mem_info_vram_used', '1024\n')
            self.write(root, 'class/drm/renderD128/device/gpu_busy_percent', '12\n')
            self.write(root, 'class/drm/renderD128/device/hwmon/hwmon0/power1_input', '8000000\n')
            self.write(root, 'class/drm/card2/device/unique_id', '2\n')
            self.write(root, 'class/drm/card2/device/mem_info_vram_total', '17179869184\n')
            self.write(root, 'class/drm/card2/device/mem_info_vram_used', '2048\n')
            self.write(root, 'class/drm/card2/device/gpu_busy_percent', '0\n')
            self.write(root, 'class/drm/card2-DP-1/device/unique_id', '2\n')
            sampler = LinuxGpuSampler(root=tmp, names={'GPU-0000000000000001': 'AMD Radeon RX 7900 XTX',
                                                       'GPU-0000000000000002': 'AMD Radeon RX 6800'})
            sampler.sample()
            first, second = sampler.snapshot()['gpus']
            self.assertEqual((first['hip_ordinal'], first['name'], first['total_bytes']), (0, 'AMD Radeon RX 7900 XTX', 25753026560))
            self.assertEqual(first['power_w'], 8)
            self.assertEqual((second['hip_ordinal'], second['name'], second['total_bytes']), (1, 'AMD Radeon RX 6800', 17179869184))
            self.assertEqual((second['used_bytes'], second['utilization_percent']), (2048, 0))

    def test_host_without_kfd_reports_no_gpus_and_does_not_raise(self):
        with tempfile.TemporaryDirectory() as tmp:
            sampler = LinuxGpuSampler(root=tmp, names={})
            sampler.sample()
            self.assertEqual(sampler.snapshot()['gpus'], [])
            self.assertEqual(sampler.snapshot()['gpu_status'], 'unavailable')

    def test_windows_hip_inventory_accepts_sdk_root_flat_dir_and_direct_dll(self):
        import console_hardware
        from unittest.mock import patch
        import subprocess
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            sdk = root / 'rocm'
            (sdk / 'bin').mkdir(parents=True)
            sdk_dll = sdk / 'bin/amdhip64_7.dll'; sdk_dll.write_bytes(b'dll')
            flat = root / 'flat'
            flat.mkdir()
            flat_dll = flat / 'amdhip64_7.dll'; flat_dll.write_bytes(b'dll')
            seen = []
            def fake_run(cmd, **kwargs):
                seen.append(Path(cmd[-1]).resolve())
                return subprocess.CompletedProcess(cmd, 0, stdout=b'[{"ordinal":0,"uuid":"GPU-' + b'a' * 32 + b'"}]')
            with patch.object(console_hardware.subprocess, 'run', side_effect=fake_run), \
                 patch.object(console_hardware.subprocess, 'CREATE_NO_WINDOW', 0, create=True):
                self.assertEqual(len(console_hardware.windows_hip_inventory(str(sdk))), 1)
                self.assertEqual(len(console_hardware.windows_hip_inventory(str(flat))), 1)
                self.assertEqual(len(console_hardware.windows_hip_inventory(str(flat_dll))), 1)
            self.assertEqual(seen, [sdk_dll.resolve(), flat_dll.resolve(), flat_dll.resolve()])


if __name__ == '__main__':
    unittest.main()
