import threading
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import wgpu  # type: ignore
from negpy.infrastructure.gpu.device import GPUDevice, _poll_in_steps
from negpy.infrastructure.gpu.resources import GPUTexture, GPUBuffer
from negpy.infrastructure.gpu.shader_loader import ShaderLoader


class TestGPUInfrastructure(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.gpu = GPUDevice.get()

    def test_device_singleton(self):
        """GPUDevice should be a singleton."""
        device2 = GPUDevice.get()
        self.assertIs(self.gpu, device2)

    def test_shader_loader(self):
        """ShaderLoader should load valid WGSL files."""
        import os

        # Test with a known shader file
        shader_path = os.path.join("src", "features", "geometry", "shaders", "transform.wgsl")
        if os.path.exists(shader_path):
            module = ShaderLoader.load(shader_path)
            self.assertIsNotNone(module)
            # Second load should return from cache
            module2 = ShaderLoader.load(shader_path)
            self.assertIs(module, module2)

    def test_shader_loader_follows_a_new_device(self):
        """A module compiled on a destroyed device is never handed to the next one."""
        import os

        if not self.gpu.is_available:
            self.skipTest("GPU not available")
        shader_path = os.path.join("negpy", "features", "geometry", "shaders", "transform.wgsl")
        before = ShaderLoader.load(shader_path)
        GPUDevice.destroy_singleton()
        device = GPUDevice.get().device
        after = ShaderLoader.load(shader_path)
        self.assertIsNot(before, after)
        device.create_compute_pipeline(layout="auto", compute={"module": after, "entry_point": "main"})

    def test_a_wait_for_the_gpu_leaves_the_device_free(self):
        """One long poll holds a lock that the canvas's draw on the other thread needs."""
        waits = []
        device = SimpleNamespace(_poller=SimpleNamespace(_poll_func=waits.append, _token_ids=set(), stop=lambda: None))
        _poll_in_steps(device)
        device._poller._poll_func(True)
        device._poller._poll_func(False)
        self.assertEqual(waits, [False, False])

        _poll_in_steps(SimpleNamespace())  # a wgpu-py without a poll thread
        if self.gpu.is_available:
            self.assertEqual(GPUDevice.get().device._poller._poll_func.__name__, "poll_step")

    def test_a_device_going_away_lets_open_waits_end(self):
        open_waits, left = {1}, []
        poller = SimpleNamespace(_poll_func=lambda wait: None, _token_ids=open_waits, stop=lambda: left.append(set(open_waits)))
        _poll_in_steps(SimpleNamespace(_poller=poller))
        answer = threading.Timer(0.05, open_waits.clear)
        answer.start()
        poller.stop()
        answer.join()
        self.assertEqual(left, [set()])

        open_waits.add(2)  # a GPU that never answers
        with patch("negpy.infrastructure.gpu.device._LAST_WAITS_S", 0.02):
            poller.stop()
        self.assertEqual(left, [set(), {2}])

    def test_gpu_texture(self):
        """GPUTexture should initialize and upload data."""
        if not self.gpu.is_available:
            self.skipTest("GPU not available")

        tex = GPUTexture(100, 100)
        self.assertEqual(tex.width, 100)
        self.assertEqual(tex.height, 100)
        self.assertIsNotNone(tex.texture)
        self.assertIsNotNone(tex.view)

        # Test upload
        data = np.random.rand(100, 100, 3).astype(np.float32)
        tex.upload(data)

        # Test readback
        read_data = tex.readback()
        self.assertEqual(read_data.shape, (100, 100, 4))
        # Verify first 3 channels match uploaded data (with small precision tolerance)
        np.testing.assert_allclose(read_data[:, :, :3], data, atol=1e-5)
        # Verify alpha channel is 1.0 (as uploaded in upload method)
        np.testing.assert_allclose(read_data[:, :, 3], 1.0, atol=1e-5)

        # Test explicit destroy
        tex.destroy()
        self.assertIsNone(tex.texture)
        self.assertIsNone(tex.view)

    def test_gpu_buffer(self):
        """GPUBuffer should initialize and upload data."""
        if not self.gpu.is_available:
            self.skipTest("GPU not available")

        buf = GPUBuffer(1024, wgpu.BufferUsage.UNIFORM | wgpu.BufferUsage.COPY_DST)
        self.assertIsNotNone(buf.buffer)
        self.assertEqual(buf.buffer.size, 1024)

        # Test upload
        data = np.zeros(256, dtype=np.float32)
        buf.upload(data)

        # Test explicit destroy
        buf.destroy()
        self.assertIsNone(buf.buffer)


if __name__ == "__main__":
    unittest.main()
