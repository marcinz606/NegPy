"""Pin the 135i's `scan_ready` flag, so Plustek tests do not depend on the installed driver's value."""

import pytest


def _pin_135i_scan_ready(request: pytest.FixtureRequest, value: bool) -> None:
    """Set `MODEL_135I.scan_ready` for one test. The model is a frozen dataclass, so go around `__setattr__`."""
    pytest.importorskip("pyopticfilm")
    from pyopticfilm.device.model_135i import MODEL_135I

    original = MODEL_135I.scan_ready
    object.__setattr__(MODEL_135I, "scan_ready", value)
    request.addfinalizer(lambda: object.__setattr__(MODEL_135I, "scan_ready", original))


@pytest.fixture
def _loader_ready(request):
    """The driver marks the 135i scan-ready."""
    _pin_135i_scan_ready(request, True)


@pytest.fixture
def _loader_locked(request):
    """The driver keeps the 135i locked (a released driver, or a future locked model)."""
    _pin_135i_scan_ready(request, False)
