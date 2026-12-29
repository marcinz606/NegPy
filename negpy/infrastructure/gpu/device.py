import threading
import time
from typing import Any, Optional
import wgpu  # type: ignore
from negpy.infrastructure.gpu.cffi_warm import warm_wgpu_cffi_types
from negpy.kernel.system.logging import get_logger

logger = get_logger(__name__)

_POLL_S = 0.0005
# How long a device that is going away lets the open waits end. wgpu-py gives its own poll thread as long.
_LAST_WAITS_S = 1.0


def _poll_in_steps(device: Any) -> None:
    """Keep the device free for other threads while one waits for the GPU. wgpu-py waits inside one native
    call that locks the device, so the canvas could not submit its draw until the render's work was done."""
    poller = getattr(device, "_poller", None)
    poll = getattr(poller, "_poll_func", None)
    if poll is None or not hasattr(poller, "_token_ids"):
        return

    def poll_step(wait: bool) -> None:
        poll(False)
        if wait:
            time.sleep(_POLL_S)

    stop = poller.stop

    def stop_after_waits() -> None:
        end = time.monotonic() + _LAST_WAITS_S
        while poller._token_ids and time.monotonic() < end:
            time.sleep(_POLL_S)
        stop()

    poller._poll_func, poller.stop = poll_step, stop_after_waits


class GPUDevice:
    """
    Hardware adapter and device manager.
    Singleton pattern ensures single initialization per process.
    """

    _instance: Optional["GPUDevice"] = None
    _lock: threading.Lock = threading.Lock()

    def __init__(self) -> None:
        if GPUDevice._instance is not None:
            raise RuntimeError("GPUDevice is a singleton")
        self.adapter: Optional[wgpu.GPUAdapter] = None
        self.device: Optional[wgpu.GPUDevice] = None
        self._initialize()

    @classmethod
    def get(cls) -> "GPUDevice":
        if cls._instance is None:
            with cls._lock:
                if cls._instance is None:
                    cls._instance = GPUDevice()
        return cls._instance

    def _initialize(self) -> None:
        try:
            warm_wgpu_cffi_types()
            self.adapter = wgpu.gpu.request_adapter_sync(power_preference="high-performance")
            if self.adapter:
                self.device = self.adapter.request_device_sync()
                self.limits = self.device.limits
                _poll_in_steps(self.device)
                logger.info(f"WebGPU Backend: {self.adapter.summary}")
            else:
                logger.warning("No compatible GPU adapter found")
                self.limits = {}
        except Exception as e:
            logger.error(f"Hardware initialization failed: {e}")
            self.adapter = None
            self.device = None

    @property
    def is_available(self) -> bool:
        return self.device is not None

    @property
    def is_integrated(self) -> bool:
        """True for an integrated GPU sharing VRAM with system RAM, where a
        large scan's actual submittable memory can't be queried up front."""
        if not self.adapter:
            return False
        try:
            return str(self.adapter.info.get("adapter_type", "")) == "IntegratedGPU"
        except Exception:
            return False

    @property
    def backend_name(self) -> Optional[str]:
        if not self.adapter:
            return None
        summary = str(self.adapter.summary)
        if "(" in summary:
            return str(summary.split("(")[-1].replace(")", "").strip())
        return str(summary.split()[-1])

    def poll(self) -> None:
        """Forces hardware queue processing for async operations."""
        if self.device:
            if hasattr(self.device, "poll"):
                self.device.poll()
            elif hasattr(self.device, "_poll"):
                self.device._poll()

    @classmethod
    def destroy_singleton(cls) -> None:
        """Destroy the wgpu device and reset the singleton. Call before process exit."""
        with cls._lock:
            inst = cls._instance
            if inst is None:
                return
            try:
                if inst.device is not None:
                    inst.device.destroy()
                    inst.device = None
                inst.adapter = None
            except Exception:
                pass
            cls._instance = None
