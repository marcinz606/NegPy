"""Camera capture through libgphoto2 — one session, no proprietary SDK, no helper binary.

`GphotoCamera` is both the capture device (the `Camera` protocol) and the live-view
source: libgphoto2 keeps a single PTP session per body, so previews, property writes and
stills all ride the same handle behind one lock. It writes the preview JPEG and a
settings JSON to the same paths the previous helper used, so the UI polls them unchanged.

Five behaviours of the library shape this module; each is guarded below:

* Reading an unset string value dereferences NULL and kills the process with SIGSEGV.
  Choices can still be present. See `_safe_value`.
* Property writes are asynchronous. The body needs ~1-2 s before it reports a new value
  back, so a write is confirmed by polling, never assumed. See `_set_verified`.
* After a still, the event queue must be drained or the *next* capture fails with a bare
  `[-1] unspecified error`. See `_drain_events`; after a successful still it runs on a
  small worker so the wait overlaps the next channel's LED settle (`_finish_shot_async`).
* Choice strings are run through gettext, so on a German desktop `focusmode` reads
  'Manuell'. The message locale is pinned before the library loads. See `_pin_locale`.
* A downloaded shot must also be *deleted* off the body. Bodies without a capture-target
  setting (Fujifilm) keep every tethered object and refuse further captures once their
  buffer fills — the X-T5 dies at exactly shot #13, ~1 GB. See the delete in `capture`.

Vendors name the same control differently and expose different subsets of it, so every
property is looked up rather than assumed — see `_PROPERTIES` and `_MAGNIFIERS`. Sony bodies
have the most testing.
"""

from __future__ import annotations

from negpy.kernel.system.i18n import tr
import ctypes
import functools
import json
import os
import re
import tempfile
import threading
import time
from dataclasses import dataclass
from functools import cache
from importlib import import_module
from typing import Any, Callable, Optional

from negpy.infrastructure import simulated
from negpy.infrastructure.loaders.constants import (
    SUPPORTED_JPEG_EXTENSIONS,
    SUPPORTED_RAW_EXTENSIONS,
    SUPPORTED_TIFF_EXTENSIONS,
)
from negpy.kernel.system.logging import get_logger

logger = get_logger(__name__)

#: libgphoto2 property names behind the settings the scan window exposes, in the order they
#: are tried. `iso` and `shutterspeed` are the same everywhere, but the aperture is not: the
#: generic name is `f-number` (Sony, Panasonic, Fujifilm) while Canon, Nikon, Olympus and
#: Sigma expose `aperture`. No body offers both.
#:
#: There is no white balance here: NegPy decodes with a fixed neutral WB, so the camera's
#: setting only tints the preview, never a scan.
_PROPERTIES: dict[str, tuple[str, ...]] = {
    "iso": ("iso",),
    "shutter": ("shutterspeed",),
    "aperture": ("f-number", "aperture"),
}


@dataclass(frozen=True)
class _Magnifier:
    """How one vendor exposes its live-view magnifier.

    Sony packs the zoom ratio and the target position into a single `"ratio,x,y"` string;
    Canon and Nikon split them across two properties with an unknown coordinate space, so
    their magnifier zooms wherever the body already points. Fujifilm zooms at its focus
    point, which `point` moves.
    """

    ratio: str
    #: Sony lists [Off, 1, 6.9, 13.7] where the first step only repositions; the others
    #: list [1, 5, 10] where the first entry *is* off.
    skip_first_step: bool = False
    packed: bool = False
    #: A raw PTP property number is another control on another vendor: match the driver name too.
    driver: str = ""
    #: The body keeps the zoom when the stream stops and into the next session, and it cannot
    #: take a still while magnified.
    sticky: bool = False
    #: A click selects the last step, where film grain shows, instead of the first.
    deepest: bool = False
    #: The focus point config, `"column,row,size"` counted from the centre point with right and
    #: up positive, and the config whose value names the grid as `"(rows x columns)"`.
    point: str = ""
    grid: str = ""


#: Tried in order: the first whose ratio property exists wins. Most bodies have none, which
#: is normal, and the feature disables itself instead of failing.
#: Canon and Nikon keep the target point in a second property whose coordinate space is
#: unknown here, so those bodies magnify wherever they already look. Fujifilm's `zoompos` is
#: the *lens* zoom; its magnifier is ThroughImageZoom (0xD01B), which libgphoto2 lists only by
#: number. Olympus and Panasonic expose nothing.
_MAGNIFIERS = (
    _Magnifier(ratio="focusmagnifier", skip_first_step=True, packed=True),  # PTP_VENDOR_SONY
    _Magnifier(ratio="eoszoom"),  # PTP_VENDOR_CANON
    _Magnifier(ratio="liveviewimagezoomratio"),  # PTP_VENDOR_NIKON
    _Magnifier(ratio="d01b", driver="fuji", sticky=True, deepest=True, point="focuspoint", grid="focuspoints"),  # PTP_VENDOR_FUJI
)

#: Driver entries whose magnifier stops the preview: the body answers every frame request "Device Busy"
#: until the ratio is back at full frame. The preview loop catches an unlisted body after one stalled frame.
_STALLING_MAGNIFIER_DRIVERS = frozenset({"Nikon DSC D3300"})

#: Where the camera should put the file it just took. Tethered capture wants it in memory,
#: not on a card: Canon and Nikon default to the card and fail outright without one.
_CAPTURE_TARGET = "capturetarget"

#: The body reports the magnifier position on a 640x480 grid, clamps it so the magnified box
#: stays inside the frame, and treats (0, 0) as "switch off". Keep x/y away from the edges
#: instead of trusting the clamp.
_GRID_W, _GRID_H = 640, 480
_GRID_MARGIN = 8
#: The share of the preview's width and height that a Fujifilm focus point grid covers.
_POINT_GRID_SPAN = (0.92, 0.855)

#: A property write is asynchronous; poll this long for the body to report it back.
_WRITE_SETTLE_S = 3.0
#: The magnifier takes a second or two to engage, which the same wait covers.
_EVENT_DRAIN_S = 1.0
#: The quiet window that ends an event drain. Fujifilm bodies deliver post-shot events with
#: long pauses, and events left unread block their next operation camera-side. Cutting the
#: drain at the first short quiet window is how the X-T5's live view died after every still
#: (issue #658), so the window is per-body: patient on Fujifilm, snappy elsewhere.
_DRAIN_SILENCE_MS = 50
_FUJI_DRAIN_SILENCE_MS = 300
_FUJI_DRAIN_BUDGET_S = 2.0

#: An open is retried on any error except a claim conflict, and that asymmetry is the point: a
#: busy transport clears on its own within seconds, while whoever holds a PTP body keeps it for
#: minutes, so retrying there only delays the one message that explains it. An allow-list of
#: transport codes was rejected as the alternative — it could only ever name the bodies already
#: seen, and the next body's hiccup would arrive under a code nobody has reported yet.
_OPEN_RETRY_DELAYS_S = (0.5, 1.5)
#: How long a Fujifilm control-priority write may take to read back as USB.
_PRIORITY_SETTLE_S = 1.0

_PREVIEW_INTERVAL_S = 0.05  # the body tops out near 24 fps; this leaves headroom
_SETTINGS_INTERVAL_S = 2.0
#: Consecutive preview failures before the session is treated as gone. One dropped frame
#: is normal; three in a row means the camera was unplugged, powered off, or taken away.
_MAX_PREVIEW_FAILURES = 3

# General NegPy imports also accept JPEG and TIFF, but camera scanning promises a linear RAW
# source. A body left in JPEG mode can produce a large file that passes the size guard while
# permanently discarding highlight and color information.
_CAMERA_RAW_EXTENSIONS = frozenset(SUPPORTED_RAW_EXTENSIONS - SUPPORTED_JPEG_EXTENSIONS - SUPPORTED_TIFF_EXTENSIONS)

#: The bulb button over USB as (property, press, release), tried in order. Canon names it a
#: remote release; Nikon and Sony publish a `bulb` toggle.
_BULB_RELEASES: tuple[tuple[str, Any, Any], ...] = (
    ("eosremoterelease", "Press Full", "Release Full"),
    ("bulb", 1, 0),
)
#: A Bulb exposure's RAW arrives as a file-added event once the shutter closes. Long-exposure noise
#: reduction can hold it for as long again as the exposure.
_BULB_FILE_TIMEOUT_S = 30.0
_BULB_EVENT_WAIT_MS = 500


def _require_raw(name: str) -> None:
    suffix = os.path.splitext(name)[1]
    if suffix.lower() not in _CAMERA_RAW_EXTENSIONS:
        shown = suffix or "(no extension)"
        raise GphotoError(tr("camera returned {value}, not a RAW file; set the camera to RAW-only image quality and retry", value=shown))


def _write_raw(out_path: str, camera_name: str, data: bytes) -> str:
    """Write `data` beside `out_path` under the camera's own suffix, and return the path."""
    suffix = os.path.splitext(camera_name)[1]
    if suffix:
        out_path = os.path.splitext(out_path)[0] + suffix
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    tmp = f"{out_path}.part"
    with open(tmp, "wb") as handle:
        handle.write(data)
    os.replace(tmp, out_path)
    return out_path


#: The catch-all entry unlisted PTP bodies fall back to. It claims every operation, so "not
#: in the database" must never be reported as unsupported on its own.
_GENERIC_DRIVER = "USB PTP Class Camera"


@dataclass(frozen=True)
class CameraCapabilities:
    """What libgphoto2's driver entry says this body can do.

    Read once per session from `Camera.get_abilities()`. Only trustworthy for bodies the
    database actually knows: an unlisted body matches the generic `USB PTP Class Camera`
    entry, which advertises everything (a7C II matches it and works fine), so a missing
    bit is evidence and a present one is not. Absence is therefore the only thing acted on.
    """

    driver_model: str  # the abilities entry that matched, not the device's own model name
    preview: bool = True
    config: bool = True

    @property
    def mtp_mode(self) -> bool:
        """Did we match a vendor's MTP-mode entry? Most bodies appear twice in the database,
        once per USB mode, and the MTP variant drops live view while the Control/PC-Remote
        one keeps it — so a missing preview bit there means "wrong mode", not "cannot"."""
        return "mtp" in self.driver_model.lower()

    @property
    def generic(self) -> bool:
        """Matched the catch-all PTP entry, i.e. this body is not in libgphoto2's database."""
        return self.driver_model == _GENERIC_DRIVER


class CameraUnavailable(RuntimeError):
    """python-gphoto2 is not installed, or no camera answered."""


class GphotoError(RuntimeError):
    """A camera operation failed."""


class LiveViewUnsupported(GphotoError):
    """This body's driver entry has no CAPTURE_PREVIEW, so live view must not be attempted.

    Typed because it is a normal state, not a fault: an a6000 scans perfectly well without a
    preview. Calling `capture_preview()` anyway is actively harmful — the body refuses it at
    the device level and the PTP session wedges until the camera is power-cycled (issue #621).
    """


class _NoScanningDevice(GphotoError):
    """The bus holds devices, but each one is a phone or a media player."""


class CameraClaimedError(GphotoError):
    """The body is on the bus but another program holds its USB claim (gphoto -53).

    On macOS the ImageCapture daemons hand the camera to Preview, Photos or Image Capture
    the moment one of them opens; only one program may claim it. Typed so the UI can show
    a persistent "in use by another app" state on the camera dot — enumeration alone
    cannot see this (the bus listing still succeeds while the claim fails)."""


def _pin_locale() -> None:
    """Force libgphoto2's choice strings to English.

    The library translates them through gettext, so `focusmode` comes back as 'Manuell'
    on a German desktop and 'Manual' on an English one. Only the *message* locale is
    pinned — touching `LC_ALL` would also change number formatting for the rest of the app.
    """
    os.environ["LANGUAGE"] = "C"


def _gp() -> Any:
    """Import python-gphoto2 lazily, so NegPy runs fine without it."""
    _pin_locale()
    if simulated.enabled():
        from negpy.infrastructure.simulated.gphoto import module

        return module()
    try:
        import gphoto2  # noqa: PLC0415 — optional dependency, imported on demand
    except ImportError as exc:  # pragma: no cover — depends on the install
        raise CameraUnavailable(
            tr(
                "Camera scanning needs python-gphoto2. Install it with `pip install gphoto2` (macOS and Linux only: libgphoto2 has no Windows build)."
            )
        ) from exc
    return gphoto2


def default_jpeg_path() -> str:
    """Where the live-view thread publishes the newest preview frame."""
    return os.path.join(tempfile.gettempdir(), "negpy_scanlight_live.jpg")


def default_settings_path() -> str:
    """Where the live-view thread publishes current camera settings (JSON). The simulator writes
    its own file, so a simulated run never feeds a real camera's panel."""
    name = "negpy_scanlight_settings_sim.json" if simulated.enabled() else "negpy_scanlight_settings.json"
    return os.path.join(tempfile.gettempdir(), name)


@cache
def _widget_value_library() -> Optional[ctypes.CDLL]:
    """Keep the widget library and its configured string reader alive."""
    try:
        module = import_module("gphoto2._widget")
        library = ctypes.CDLL(module.__file__)
        reader = library.gp_widget_get_value
        reader.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p)]
        reader.restype = ctypes.c_int
    except (ImportError, OSError, AttributeError) as exc:
        logger.warning("gphoto2: cannot check widget string values; reading them through the binding: %s", exc)
        return None
    return library


def _safe_value(gp: Any, widget: Any) -> Optional[str]:
    """Read a value without passing an unset native string to the binding."""
    kind = widget.get_type()
    if kind in (gp.GP_WIDGET_RADIO, gp.GP_WIDGET_MENU) and widget.count_choices() == 0:
        return None
    if kind in (gp.GP_WIDGET_RADIO, gp.GP_WIDGET_MENU, gp.GP_WIDGET_TEXT) and hasattr(widget, "this"):
        library = _widget_value_library()
        if library is None:
            return widget.get_value()
        pointer = ctypes.c_void_p()
        result = library.gp_widget_get_value(int(widget.this), ctypes.byref(pointer))
        if result != 0:
            raise gp.GPhoto2Error(result)
        if pointer.value is None:
            logger.debug("gphoto2: widget %r has no current string value", widget.get_name())
            return None
    return widget.get_value()


def _choices(gp: Any, widget: Any) -> list[str]:
    kind = widget.get_type()
    if kind not in (gp.GP_WIDGET_RADIO, gp.GP_WIDGET_MENU):
        return []
    return [widget.get_choice(i) for i in range(widget.count_choices())]


@functools.cache
def _abilities_list(gp: Any) -> Any:
    abilities = gp.CameraAbilitiesList()
    abilities.load()
    return abilities


_APPLE_USB_VENDOR = 0x05AC


def _can_scan(gp: Any, model: str) -> bool:
    """Whether the driver entry for `model` is a camera, not a phone or a media player. The
    capture flag cannot tell: most camera entries lack it, scanning bodies included. An MTP
    phone is typed as an audio player; an iPhone or iPad is a still camera with Apple's USB
    vendor. A failed lookup counts as a camera."""
    try:
        abilities = _abilities_list(gp)
        entry = abilities[abilities.lookup_model(model)]
        return entry.device_type != gp.GP_DEVICE_AUDIO_PLAYER and entry.usb_vendor != _APPLE_USB_VENDOR
    except Exception:  # noqa: BLE001 — introspection is advisory, never load-bearing
        return True


def _detect(gp: Any) -> tuple[list[dict], list[dict]]:
    """Every device on the bus, and the ones that can scan, as `{"model", "port"}` dicts."""
    found = gp.Camera.autodetect()
    devices = [{"model": found.get_name(i), "port": found.get_value(i)} for i in range(found.count())]
    return devices, [d for d in devices if _can_scan(gp, d["model"])]


def list_cameras() -> list[dict]:
    """The cameras on the bus that can scan, as `{"model", "port"}` dicts."""
    return _detect(_gp())[1]


def _aim(gp: Any, camera: Any, device: dict) -> None:
    """Point `camera` at `device`'s port. Without a port, init opens the first device on the
    bus, which can be a phone; with one, init detects the model on that port."""
    ports = gp.PortInfoList()
    ports.load()
    camera.set_port_info(ports[ports.lookup_path(device["port"])])


def _model_name(camera: Any) -> str:
    for line in str(camera.get_summary()).splitlines():
        if line.lower().startswith("model"):
            return line.split(":", 1)[-1].strip()
    return "camera"


class GphotoCamera:
    """One libgphoto2 session: live view, camera settings, focus magnifier and stills.

    Implements the `Camera` protocol (`capture`, `close`) plus the live-view surface the
    scan window drives. `gp_module` is injectable so the tests never touch hardware.
    """

    def __init__(
        self,
        *,
        jpeg_path: Optional[str] = None,
        settings_path: Optional[str] = None,
        gp_module: Optional[Any] = None,
        on_preview_died: Optional[Callable[[str], None]] = None,
        on_preview_unusable: Optional[Callable[[str], None]] = None,
        on_magnifier_unusable: Optional[Callable[[str], None]] = None,
    ) -> None:
        self._gp = gp_module or _gp()
        self._jpeg_path = jpeg_path or default_jpeg_path()
        self._settings_path = settings_path or default_settings_path()
        # Called from the preview thread when the stream dies after retries, never on a normal
        # stop(). Without it a body that stops answering (issue #617) leaves the UI spinning on
        # "loading live view" forever.
        self._on_preview_died = on_preview_died
        # Called instead of the above when the stream fails but the body still answers. The
        # session stays open and scanning continues; only the preview is given up.
        self._on_preview_unusable = on_preview_unusable
        # Called when a click asks for a magnifier this body cannot stream.
        self._on_magnifier_unusable = on_magnifier_unusable
        self._camera: Any = None
        self._model = ""
        # Cleared when the body stops answering. Unplugging it leaves the handle behind, and a
        # stale handle reports itself open forever.
        self._alive = False
        self._lock = threading.RLock()
        self._preview: Optional[threading.Thread] = None
        self._stop = threading.Event()
        # Raised while a still is in flight, so the preview thread does not queue another frame
        # grab ahead of the next channel of a triplet.
        self._busy = threading.Event()
        # The post-shot event drain of the last successful still (see _finish_shot_async).
        self._post_shot: Optional[threading.Thread] = None
        # Raised by a completed still, consumed by the preview loop before its next frame. A
        # flag rather than the loop watching `_busy`: a capture can begin and end between two
        # poll ticks, and a missed drain blocks the next preview on Fujifilm.
        self._drain_owed = threading.Event()
        self._reset_body_state()

    def _reset_body_state(self) -> None:
        """Forget controls whose names and semantics belong to one camera body."""
        self._capabilities = CameraCapabilities(driver_model="")
        self._fuji_control = False
        self._native_preview_active = False
        # Set once a stream has failed on a body that is otherwise fine, so nothing restarts it.
        # Retrying walks a Fujifilm off the USB bus entirely (issue #658).
        self._preview_broken = False
        self._drain_silence_ms = _DRAIN_SILENCE_MS
        self._drain_budget_s = _EVENT_DRAIN_S
        self._drain_owed.clear()  # a fresh body owes nothing until it has taken a shot
        self._written_since_shot: Optional[set[str]] = None  # property names; None before the first still
        self._magnifier: Optional[_Magnifier] = None
        self._magnifier_ratios: Optional[tuple[str, str]] = None
        self._magnifier_step = ""  # the choice a click selects
        self._magnifier_off = ""
        self._point_home: Optional[str] = None  # the focus point to put back after aiming
        self._magnifier_unmagnified: tuple[str, ...] = ()  # choices that show the full frame
        self._magnifier_probed = False
        self._magnifier_engaged = False
        self._magnifier_stalls = False
        self._aim_warned = False
        self._names: dict[str, Optional[str]] = {}  # settings key → this body's property name
        self._bulb_held: Optional[tuple[str, str, Optional[str]]] = None  # (shutter property, Bulb label, step to restore)
        self._position = (_GRID_W // 2, _GRID_H // 2)

    # ----- session ---------------------------------------------------------------

    @property
    def jpeg_path(self) -> str:
        return self._jpeg_path

    @property
    def settings_path(self) -> str:
        return self._settings_path

    @property
    def model(self) -> str:
        return self._model

    def open(self) -> None:
        if self.is_open():
            return
        self.close()  # drop a handle left behind by a body that went away
        camera = self._connect()
        self._camera = camera
        self._model = _model_name(camera)
        self._alive = True
        self._capabilities = self._read_capabilities(camera)
        self._fuji_control = "fuji" in self._capabilities.driver_model.lower()
        if self._fuji_control:
            self._drain_silence_ms = _FUJI_DRAIN_SILENCE_MS
            self._drain_budget_s = _FUJI_DRAIN_BUDGET_S
        logger.info(
            "gphoto2 session open: %s (driver %r, live view %s, settings %s)",
            self._model,
            self._capabilities.driver_model,
            "yes" if self._capabilities.preview else "NO",
            "yes" if self._capabilities.config else "NO",
        )
        self._prefer_memory_capture()

    def _connect(self) -> Any:
        """A new, initialized handle for the first scanning device, retried while the body settles."""
        for delay in (*_OPEN_RETRY_DELAYS_S, None):
            try:
                # Picked per attempt: a body that drops off the bus comes back at a new address.
                device = self._pick_device()
                camera = self._gp.Camera()
                if device is not None:
                    _aim(self._gp, camera, device)
                camera.init()
                return camera
            except _NoScanningDevice:
                # A body that drops off the bus during an open leaves only the phone behind.
                if delay is None:
                    raise
                time.sleep(delay)
            except self._gp.GPhoto2Error as exc:
                if getattr(exc, "code", None) == -53:
                    # Only one program may hold a PTP body. Typed (GP_ERROR_IO_USB_CLAIM) so the
                    # connection poll can pin an "in use by another app" state on the camera dot,
                    # which enumeration alone cannot see.
                    raise CameraClaimedError(
                        tr(
                            "could not open the camera: {value}. Another program holds it. On macOS that is usually the system's own camera daemon rather than a window you can see; it releases the camera after a few minutes, and unplugging the cable frees it at once.",
                            value=exc,
                        )
                    ) from exc
                if delay is None:
                    raise GphotoError(tr("could not open the camera: {value}", value=exc)) from exc
                time.sleep(delay)
        raise AssertionError("unreachable")

    def _pick_device(self) -> Optional[dict]:
        """The first device on the bus that can scan, or None for an empty bus, where init
        reports the error."""
        devices, usable = _detect(self._gp)
        if devices and not usable:
            raise _NoScanningDevice(
                tr("{model} cannot take photos over USB. Connect a camera in PC Remote mode.", model=devices[0]["model"])
            )
        return usable[0] if usable else None

    def _read_capabilities(self, camera: Any) -> CameraCapabilities:
        """What the matched driver entry advertises. Any failure means "assume it all works":
        a body that would have run fine must never be blocked by a failed introspection."""
        try:
            abilities = camera.get_abilities()
            operations = int(abilities.operations)
            return CameraCapabilities(
                driver_model=str(abilities.model),
                preview=bool(operations & self._gp.GP_OPERATION_CAPTURE_PREVIEW),
                config=bool(operations & self._gp.GP_OPERATION_CONFIG),
            )
        except Exception as exc:  # noqa: BLE001 — introspection is advisory, never load-bearing
            logger.warning("gphoto2: could not read camera abilities (%s); assuming full support", exc)
            return CameraCapabilities(driver_model="")

    @property
    def capabilities(self) -> CameraCapabilities:
        """The open session's advertised abilities; optimistic defaults while closed."""
        return self._capabilities

    def is_open(self) -> bool:
        return self._camera is not None and self._alive

    def close(self) -> None:
        self.stop()
        prev = self._post_shot
        if prev is not None and prev.is_alive():
            prev.join(timeout=3.0)  # let a post-shot drain finish before the handle goes away
        with self._lock:
            try:
                self.release_bulb()  # the body must not stay in Bulb after NegPy lets go of it
            except Exception as exc:  # noqa: BLE001 — teardown must not raise
                logger.warning("gphoto2: could not restore the shutter: %s", exc)
            self._alive = False
            if self._camera is not None:
                try:
                    self._camera.exit()
                except Exception as exc:  # noqa: BLE001 — teardown must not raise
                    logger.warning("gphoto2 exit: %s", exc)
                self._camera = None
            self._reset_body_state()

    def _require(self) -> Any:
        if self._camera is None:
            self.open()
        return self._camera

    # ----- properties ------------------------------------------------------------

    def _prepare_fuji_control(self) -> Any:
        """Leave native preview and select USB control before Fujifilm writes. Returns the session's
        handle, which a restart replaces: a handle taken before this call can be stale."""
        camera = self._require()
        if not self._fuji_control:
            return camera
        if self._native_preview_active:
            camera = self._restart_session()
        self._select_usb_control(camera)
        return camera

    def _restart_session(self) -> Any:
        """Stopping the Python worker leaves native open capture active, and the public Fujifilm API has
        no viewfinder toggle, so only a session restart ends it. The restart takes a new handle: init on
        a handle that has just exited can crash inside libusb."""
        self._release_sticky_magnifier(verify=True)  # the body cannot end its session while it is magnified
        self._alive = False
        camera, self._camera = self._camera, None
        try:
            camera.exit()
        except self._gp.GPhoto2Error as exc:
            logger.warning("gphoto2: Fujifilm session did not end cleanly: %s", exc)
        del camera
        self._native_preview_active = False
        self._drain_owed.clear()
        try:
            self._camera = self._connect()
        except GphotoError as exc:
            logger.error("gphoto2: Fujifilm session did not restart for exposure control; reconnect the camera: %s", exc)
            if self.is_running():
                self._report_preview_stopped(self._on_preview_died, str(exc))
            raise
        self._alive = True
        logger.info("gphoto2: restarted Fujifilm session for exposure control")
        return self._camera

    def _select_usb_control(self, camera: Any) -> None:
        """Best effort: a body that refuses USB priority still reports its own write or preview error."""
        try:
            widget = camera.get_single_config("prioritymode")
            if widget.get_readonly() or "USB" not in _choices(self._gp, widget) or _safe_value(self._gp, widget) == "USB":
                return
            widget.set_value("USB")
            camera.set_single_config("prioritymode", widget)
            deadline = time.monotonic() + _PRIORITY_SETTLE_S
            while _safe_value(self._gp, camera.get_single_config("prioritymode")) != "USB":
                if time.monotonic() >= deadline:
                    logger.warning("gphoto2: Fujifilm control priority did not settle on USB; continuing")
                    return
                time.sleep(0.1)
        except self._gp.GPhoto2Error as exc:
            if getattr(exc, "code", None) not in (-2, -6):
                logger.warning("gphoto2: could not set Fujifilm control priority to USB; continuing: %s", exc)
            return
        logger.info("gphoto2: Fujifilm control priority set to USB")

    def _set_verified(
        self,
        name: str,
        value: str,
        settle_s: float = _WRITE_SETTLE_S,
        match: Optional[Any] = None,
    ) -> bool:
        """Write a property and poll until the body reports it back. Writes are async.

        `match` decides when the read-back counts as the value landing; it defaults to
        equality. The magnifier needs its own test, because the body echoes a position
        alongside the ratio and clamps that position to keep the box inside the frame.

        A body can drop a write that follows a still, so a property's first write after one gets a second try.
        """
        first_after_shot = self._written_since_shot is not None and name not in self._written_since_shot
        if self._written_since_shot is not None:
            self._written_since_shot.add(name)
        settled = self._write_and_settle(name, value, settle_s, match)
        if settled is None and first_after_shot:
            logger.info("gphoto2: writing %s again; the body dropped its first write after a shot", name)
            settled = self._write_and_settle(name, value, settle_s, match)
        return bool(settled)

    def _write_and_settle(self, name: str, value: str, settle_s: float, match: Optional[Any]) -> Optional[bool]:
        """One write for `_set_verified`: True once the body reports it, False on a refusal or a
        read error, None when the body took the write and never reported it."""
        accepts = match or (lambda got: got == value)

        try:
            camera = self._prepare_fuji_control()
            # Written every time: the driver's cached read-back does not follow the dial, so a
            # value that reads as set may not be what the body exposes at.
            widget = camera.get_single_config(name)
            offered = _choices(self._gp, widget)
            if offered and value not in offered:
                # Writing a label the body never published is how a Sony-flavoured fallback
                # ladder reached a Nikon: libgphoto2 takes the string, the camera ignores it,
                # and the only symptom is a read-back that never settles (issue #768). Name
                # what the body does offer instead, at the cost of one log line.
                logger.warning(
                    "gphoto2: %s does not offer %r; this body publishes %d values (%s%s)",
                    name,
                    value,
                    len(offered),
                    ", ".join(offered[:8]),
                    ", …" if len(offered) > 8 else "",
                )
                return False
            widget.set_value(value)
            camera.set_single_config(name, widget)
        except self._gp.GPhoto2Error as exc:
            # A value this body does not offer, for example a shutter label from the fallback
            # ladder. Report it: a scan degrades to the current exposure instead of dying.
            logger.warning("gphoto2: could not set %s to %r: %s", name, value, exc)
            return False

        deadline = time.monotonic() + settle_s
        while time.monotonic() < deadline:
            try:
                got = _safe_value(self._gp, camera.get_single_config(name))
            except self._gp.GPhoto2Error as exc:
                logger.warning("gphoto2: could not verify %s at %r: %s", name, value, exc)
                return False
            if got is not None and accepts(got):
                return True
            time.sleep(0.1)
        logger.warning("gphoto2: %s did not settle on %r", name, value)
        return None

    def _prefer_memory_capture(self) -> None:
        """Ask the body to hand a still straight to us instead of writing it to a card.

        Sony already does; Canon and Nikon default to the card and refuse to shoot without
        one. The option is named differently everywhere ('sdram', 'Internal RAM'), so match
        on the word rather than a fixed label, and leave the body alone if nothing matches.
        """
        with self._lock:
            camera = self._require()
            try:
                widget = camera.get_single_config(_CAPTURE_TARGET)
            except self._gp.GPhoto2Error:
                # Absence is normal, since the X-T5 has no capture-target setting at all, but
                # say so: the silent skip cost a diagnosis round in issue #658.
                logger.info("gphoto2: this body has no capture-target setting; leaving it alone")
                return
            for choice in _choices(self._gp, widget):
                if re.search(r"\bram\b|sdram", choice, re.IGNORECASE):
                    if self._set_verified(_CAPTURE_TARGET, choice, settle_s=1.0):
                        logger.info("gphoto2: capture target set to %r", choice)
                    return
            logger.info("gphoto2: this body offers no in-memory capture target; it will use its card")

    def _property(self, key: str) -> Optional[str]:
        """This body's name for a setting, or None when it offers none of the candidates.

        Vendors name the same control differently, so ask the camera instead of assuming.
        Resolved once per session — the answer cannot change while a body stays plugged in.
        """
        if key in self._names:
            return self._names[key]
        camera = self._require()
        for name in _PROPERTIES[key]:
            try:
                camera.get_single_config(name)
            except self._gp.GPhoto2Error:
                continue
            self._names[key] = name
            return name
        logger.info("gphoto2: this body has no %s control", key)
        self._names[key] = None
        return None

    def _set_choice(self, key: str, index: int, label: Optional[str] = None) -> None:
        """Write the choice at `index`; with `label`, only while the body still lists that label there,
        so a panel seeded from another body's list cannot drive this one."""
        with self._lock:
            name = self._property(key)
            if name is None:
                return
            camera = self._require()
            widget = camera.get_single_config(name)
            choices = _choices(self._gp, widget)
            if not 0 <= index < len(choices):
                logger.warning("gphoto2: %s has no choice %d", name, index)
                return
            if label is not None and choices[index] != label:
                logger.warning("gphoto2: %s choice %d is %r, not %r; the panel's list is stale", name, index, choices[index], label)
                return
            self._set_verified(name, choices[index])
            self._publish_settings()  # the UI reads the body's state from the file, not from its own write

    def set_iso(self, raw: int, label: Optional[str] = None) -> None:
        self._set_choice("iso", int(raw), label)

    def set_shutter(self, raw: int, label: Optional[str] = None) -> None:
        self._set_choice("shutter", int(raw), label)

    def set_aperture(self, raw: int, label: Optional[str] = None) -> None:
        self._set_choice("aperture", int(raw), label)

    def read_settings(self) -> dict:
        """Current value + options for each settable property, in the UI's schema.

        A property the body cannot offer (aperture on a manual lens) is simply absent —
        the scan window then greys its stepper out.
        """
        with self._lock:
            camera = self._require()
            out: dict[str, dict] = {}
            for key in _PROPERTIES:
                name = self._property(key)
                if name is None:
                    continue
                widget = camera.get_single_config(name)
                choices = _choices(self._gp, widget)
                if not choices:
                    continue  # nothing to offer, and reading its value would segfault
                current = _safe_value(self._gp, widget)
                options = [{"label": label, "raw": i} for i, label in enumerate(choices)]
                cur = choices.index(current) if current in choices else -1
                if key == "iso":
                    # A scan wants a fixed, single-shot ISO. Sony also lists "Auto ISO" and the
                    # Multi Frame Noise Reduction pseudo-ISOs, which put the body in a mode the
                    # scan cannot use, so keep only the plain numeric ISOs. Each keeps its
                    # original raw index.
                    fixed = [o for o in options if o["label"].isdigit()]
                    if fixed:
                        options = fixed
                        if cur not in {o["raw"] for o in fixed}:
                            # The body is on Auto or MFNR. Instead of faking a fixed value in the
                            # stepper, switch the body to its lowest real ISO and report that.
                            # Fire-and-forget: the next settings read confirms it.
                            lowest = min(fixed, key=lambda o: int(o["label"]))
                            try:
                                camera = self._prepare_fuji_control()
                                widget = camera.get_single_config(name)
                                widget.set_value(choices[lowest["raw"]])
                                camera.set_single_config(name, widget)
                                cur = lowest["raw"]
                            except self._gp.GPhoto2Error as exc:
                                logger.warning("gphoto2: could not switch %s off Auto/MFNR: %s", name, exc)
                out[key] = {
                    "cur": cur,
                    "writable": not widget.get_readonly(),
                    "options": options,
                }
            # The body's own magnifier state, whoever engaged or released it. Sony packs "ratio,x,y".
            spec = self._probe_magnifier()
            if spec is not None:
                try:
                    current = _safe_value(self._gp, camera.get_single_config(spec.ratio))
                except self._gp.GPhoto2Error as exc:
                    logger.debug("gphoto2: magnifier state unreadable: %s", exc)
                    current = None
                if current is not None:
                    out["magnifier"] = {"on": current.split(",")[0] not in self._magnifier_unmagnified}
            return out

    # ----- focus magnifier -------------------------------------------------------

    def _probe_magnifier(self) -> Optional[_Magnifier]:
        """Find this body's live-view magnifier, or None. Probed once per session.

        Absence is the common case — only Sony, Canon, Nikon and Fujifilm expose one at all — and it
        must never raise: these calls arrive from a Qt slot, where an exception aborts the
        process.
        """
        if self._magnifier_probed:
            return self._magnifier
        self._magnifier_probed = True
        camera = self._require()
        for spec in _MAGNIFIERS:
            if spec.driver not in self._capabilities.driver_model.lower():
                continue
            try:
                widget = camera.get_single_config(spec.ratio)
            except self._gp.GPhoto2Error:
                continue
            choices = _choices(self._gp, widget)
            if len(choices) < 2:
                continue  # a magnifier with nothing to select is no magnifier
            if self._capabilities.driver_model in _STALLING_MAGNIFIER_DRIVERS:
                self._magnifier_stalls = True
                logger.info("gphoto2: %r stops the preview stream on this body; magnifier disabled", spec.ratio)
                return None
            steps = choices[1:]  # choices[0] is the off/1x entry
            if spec.skip_first_step and len(steps) >= 2:
                steps = steps[1:]  # Sony's first step repositions without magnifying
            self._magnifier = spec
            self._magnifier_off = choices[0]
            self._magnifier_unmagnified = tuple(choices[: len(choices) - len(steps)])
            self._magnifier_ratios = (steps[0], steps[-1])
            self._magnifier_step = steps[-1] if spec.deepest else steps[0]
            logger.info("gphoto2: focus magnifier via %r, steps %s", spec.ratio, self._magnifier_ratios)
            return spec
        logger.info("gphoto2: this body has no focus magnifier")
        return None

    def _write_magnifier(self, ratio: str) -> None:
        """Set the zoom ratio (carrying the aim point on bodies that pack them together) and
        return without waiting for the read-back.

        The body takes ~1-2 s to engage the magnifier, and polling the property for that whole
        time holds the single PTP claim — which freezes the live-view preview until it lands, and
        that freeze *is* the click-to-zoom lag. Fire-and-forget instead: send the write, release
        the lock, and the zoom shows up in the still-streaming preview as the body engages (the
        reads no longer compete with that engage either). Nothing downstream depends on the
        magnifier, so the confirmation isn't worth the freeze."""
        spec, (x, y) = self._magnifier, self._position
        assert spec is not None  # noqa: S101 — callers probe first
        value = ratio if not spec.packed else f"{ratio},{x},{y}"
        camera = self._require()
        try:
            widget = camera.get_single_config(spec.ratio)
            widget.set_value(value)
            camera.set_single_config(spec.ratio, widget)
            self._magnifier_engaged = ratio != self._magnifier_off
        except self._gp.GPhoto2Error as exc:
            logger.warning("gphoto2: could not set magnifier %r to %r: %s", spec.ratio, value, exc)

    def _magnifier_refusal(self) -> str:
        return tr("{model} cannot stream its magnified view. Use the focus meter under the image.", model=self._model or tr("This camera"))

    def _release_stalled_magnifier(self) -> bool:
        """Switch off a magnifier that stopped the stream and retire it for this session.

        Returns False when no magnifier is engaged, so the empty frame has another cause.
        """
        with self._lock:
            if not self._magnifier_engaged or self._magnifier is None:
                return False
            logger.warning("gphoto2: %r stopped the preview stream; magnifier disabled", self._magnifier.ratio)
            self._write_magnifier(self._magnifier_off)
            self._magnifier_engaged = False
            self._magnifier = None
            self._magnifier_stalls = True
        self._report_preview_stopped(self._on_magnifier_unusable, self._magnifier_refusal())
        return True

    def _release_sticky_magnifier(self, *, verify: bool) -> None:
        """Return a magnifier the body does not release itself to full frame.

        The property is read, not the engaged flag: the zoom can come from an earlier session.
        `verify` waits for the body to report full frame, which a still needs.
        """
        spec = self._probe_magnifier()
        if spec is None or not spec.sticky:
            return
        camera = self._require()
        try:
            current = _safe_value(self._gp, camera.get_single_config(spec.ratio))
        except self._gp.GPhoto2Error as exc:
            logger.warning("gphoto2: could not read magnifier %r: %s", spec.ratio, exc)
            return
        if current is None or current in self._magnifier_unmagnified:
            self._magnifier_engaged = False
            return
        # A plain write, not _set_verified: the body cannot end its session while it is magnified.
        self._write_magnifier(self._magnifier_off)
        deadline = time.monotonic() + (_WRITE_SETTLE_S if verify else 0.0)
        while time.monotonic() < deadline:
            try:
                if _safe_value(self._gp, camera.get_single_config(spec.ratio)) in self._magnifier_unmagnified:
                    return
            except self._gp.GPhoto2Error as exc:
                logger.warning("gphoto2: could not read magnifier %r: %s", spec.ratio, exc)
                return
            time.sleep(0.1)
        if verify:
            logger.warning("gphoto2: magnifier %r did not return to full frame", spec.ratio)

    def set_focus_magnifier(self, on: bool) -> None:
        with self._lock:
            if self._probe_magnifier() is None or self._magnifier_ratios is None:
                return
            self._write_magnifier(self._magnifier_step if on else self._magnifier_off)

    def set_focus_magnifier_at(self, x: int, y: int) -> None:
        """Magnify at a point on the 640x480 preview grid.

        Sony's property carries the point and Fujifilm takes it as a focus point; elsewhere
        the magnifier zooms wherever the body already looks.
        The origin is never sent (the body reads (0, 0) as "switch off"), and a point near
        an edge is pulled back so the magnified box still fits in the frame.
        """
        x = max(_GRID_MARGIN, min(int(x), _GRID_W - _GRID_MARGIN))
        y = max(_GRID_MARGIN, min(int(y), _GRID_H - _GRID_MARGIN))
        self._position = (x, y)
        with self._lock:
            spec = self._probe_magnifier()
            if spec is None or self._magnifier_ratios is None:
                if self._magnifier_stalls:
                    self._report_preview_stopped(self._on_magnifier_unusable, self._magnifier_refusal())
                return
            if spec.point:
                self._aim_focus_point(spec, x, y)
            elif not spec.packed and not self._aim_warned:
                self._aim_warned = True
                logger.info("gphoto2: %r cannot be aimed; magnifying at the body's own position", spec.ratio)
            self._write_magnifier(self._magnifier_step)

    def _aim_focus_point(self, spec: _Magnifier, x: int, y: int) -> None:
        """Move the focus point to the grid cell under (x, y). On a failure the zoom stays
        where the body looks."""
        camera = self._require()
        try:
            grid = re.search(r"\((\d+)x(\d+)\)", _safe_value(self._gp, camera.get_single_config(spec.grid)) or "")
            widget = camera.get_single_config(spec.point)
            current = _safe_value(self._gp, widget) or ""
            if grid is None or current.count(",") != 2:
                logger.info("gphoto2: %r reads %r; magnifying at the body's own position", spec.point, current)
                return
            rows, columns = int(grid[1]), int(grid[2])
            column = round((x / _GRID_W - 0.5) * columns / _POINT_GRID_SPAN[0])
            row = round((0.5 - y / _GRID_H) * rows / _POINT_GRID_SPAN[1])
            column = max(-(columns // 2), min(column, columns // 2))
            row = max(-(rows // 2), min(row, rows // 2))
            if self._point_home is None:
                self._point_home = current
            widget.set_value(f"{column},{row},{current.rsplit(',', 1)[1]}")
            camera.set_single_config(spec.point, widget)
        except self._gp.GPhoto2Error as exc:
            logger.warning("gphoto2: could not aim %r: %s", spec.point, exc)

    def _restore_focus_point(self) -> None:
        """Put back the focus point the operator had before the first aimed click."""
        spec, home, self._point_home = self._magnifier, self._point_home, None
        if spec is None or home is None:
            return
        try:
            self._write_action(self._require(), spec.point, home)
        except self._gp.GPhoto2Error as exc:
            logger.warning("gphoto2: could not restore %r: %s", spec.point, exc)

    # ----- capture ---------------------------------------------------------------

    def _drain_events(self, budget_s: Optional[float] = None) -> None:
        """Consume the events a still leaves behind.

        Skipping this makes the *next* `capture()` fail with a bare `[-1]`. The quiet window
        that ends the drain is per-body (see `_FUJI_DRAIN_SILENCE_MS`): on Fujifilm, events
        left unread past the first pause are what killed live view after every still.
        """
        camera = self._require()
        deadline = time.monotonic() + (self._drain_budget_s if budget_s is None else budget_s)
        while time.monotonic() < deadline:
            kind, _data = camera.wait_for_event(self._drain_silence_ms)
            if kind == self._gp.GP_EVENT_TIMEOUT:
                return

    def capture(self, out_path: str, shutter: Optional[str] = None, iso: Optional[str] = None, aperture: Optional[str] = None) -> str:
        """Take one still, write the RAW next to `out_path`, and return where it landed.

        The suffix comes from the camera — a Canon writes `.CR3`, a Nikon `.NEF` — so the
        returned path may differ from the one asked for. Callers must use the return value.
        Blocks the preview meanwhile. `iso`/`aperture` lock the body to the preset's exposure
        (a scan re-asserts them so a drifted setting can't falsify it); `_set_verified` writes every
        time, because the driver's cached read-back does not follow the dial.
        """
        prev = self._post_shot
        if prev is not None and prev.is_alive():
            prev.join()  # the previous shot's drain normally finished during the caller's LED settle
        self._busy.set()
        drained_async = False
        try:
            with self._lock:
                self._require()
                t0 = time.perf_counter()
                self.release_bulb()  # a plain shot at a held Bulb would expose for as long as the shutter stays open
                self._release_sticky_magnifier(verify=True)
                if shutter:
                    name = self._property("shutter")
                    if name is None or not self._set_verified(name, shutter):
                        raise GphotoError(tr("could not set shutter to {value!r}: camera rejected it or it did not settle", value=shutter))
                for prop, value in (("iso", iso), ("aperture", aperture)):
                    # Not fatal like the shutter: a warning plus the current setting beats
                    # aborting a scan, and the preset's value was settable at calibration.
                    if value:
                        name = self._property(prop)
                        if name is None or not self._set_verified(name, value):
                            logger.warning("gphoto2: could not lock %s to %r for the scan; using the current setting", prop, value)
                t_assert = time.perf_counter()
                try:
                    self._native_preview_active = False
                    camera = self._require()  # an exposure write above can have replaced the handle
                    path = camera.capture(self._gp.GP_CAPTURE_IMAGE)
                    t_shot = time.perf_counter()
                    _require_raw(path.name)
                    data = self._download(camera, path)
                    self._written_since_shot = set()
                    t_download = time.perf_counter()
                except BaseException:
                    # A failed shot drains inline, still under the lock: the error must leave a
                    # clean queue behind before the preview or a retry touches the session.
                    self._drain_events()
                    raise
        except self._gp.GPhoto2Error as exc:
            raise GphotoError(tr("capture failed: {value}", value=exc)) from exc
        else:
            self._drain_owed.set()  # the preview must clear this shot's stragglers before resuming
            self._finish_shot_async()
            drained_async = True
        finally:
            if not drained_async:
                self._busy.clear()

        out_path = _write_raw(out_path, path.name, data)
        logger.info(
            "gphoto2 captured %s (%.1f MB): assert %.0f ms, shot %.0f ms, download %.0f ms (%.0f MB/s)",
            os.path.basename(out_path),
            len(data) / 1e6,
            (t_assert - t0) * 1000,
            (t_shot - t_assert) * 1000,
            (t_download - t_shot) * 1000,
            len(data) / 1e6 / max(t_download - t_shot, 1e-9),
        )
        return out_path

    def capture_bulb(
        self,
        out_path: str,
        expose: Callable[[], None],
        *,
        usb_release: bool = True,
        iso: Optional[str] = None,
        aperture: Optional[str] = None,
        keep_bulb: bool = False,
        on_closed: Optional[Callable[[], None]] = None,
    ) -> str:
        """One Bulb exposure: set Bulb, open the shutter, run `expose`, close it, then download the
        RAW the body reports and return where it landed. With `usb_release` False, `expose` opens
        the shutter itself by cable, so only Bulb is set. The body's shutter step is put back after,
        unless `keep_bulb` holds Bulb for the next frame: `release_bulb`, `capture` and `close` put it back.
        `on_closed` runs once the shutter has closed, before the body hands over the file; it must not block.
        """
        prev = self._post_shot
        if prev is not None and prev.is_alive():
            prev.join()
        self._busy.set()
        drained_async = False
        try:
            with self._lock:
                camera = self._prepare_fuji_control()
                held, self._bulb_held = self._bulb_held, None
                if held is not None:
                    name, bulb, before = held
                else:
                    name = self._property("shutter")
                    before = _safe_value(self._gp, camera.get_single_config(name)) if name is not None else None
                    bulb = self._bulb_choice(camera, name)
                if bulb is None and usb_release:
                    raise GphotoError(tr("this camera offers no Bulb shutter over USB; set Bulb on the camera and use a release cable"))
                release = self._bulb_release(camera) if usb_release else None
                if usb_release and release is None:
                    raise GphotoError(tr("this camera has no bulb release over USB; use a release cable on the Scanlight"))
                self._release_sticky_magnifier(verify=True)
                for prop, value in (("iso", iso), ("aperture", aperture)):
                    if value:
                        prop_name = self._property(prop)
                        if prop_name is None or not self._set_verified(prop_name, value):
                            logger.warning("gphoto2: could not lock %s to %r for the scan; using the current setting", prop, value)
                if bulb is None:
                    logger.info("gphoto2: this body lists no Bulb step; the camera must be set to Bulb by hand")
                elif held is None and not self._set_verified(name, bulb):
                    # A body in a continuous drive mode refuses Bulb (a Sony one does), which no write can change.
                    raise GphotoError(
                        tr(
                            "the camera did not go to {value!r}; set its drive mode to single shooting and its mode dial to M, then scan again",
                            value=bulb,
                        )
                    )
                kept = False
                try:
                    try:
                        if release is not None:
                            self._write_action(camera, release[0], release[1])
                        expose()
                    finally:
                        if release is not None:
                            self._write_action(camera, release[0], release[2])
                    if on_closed is not None:
                        on_closed()
                    path = self._wait_for_raw(camera)
                    data = self._download(camera, path)
                    self._written_since_shot = set()
                    if keep_bulb and name is not None and bulb is not None:
                        self._bulb_held, kept = (name, bulb, before), True
                except BaseException:
                    self._drain_events()
                    raise
                finally:
                    if not kept:
                        self._restore_shutter(name, bulb, before)
        except self._gp.GPhoto2Error as exc:
            raise GphotoError(tr("bulb capture failed: {value}", value=exc)) from exc
        else:
            self._drain_owed.set()
            self._finish_shot_async()
            drained_async = True
        finally:
            if not drained_async:
                self._busy.clear()
        out_path = _write_raw(out_path, path.name, data)
        logger.info("gphoto2 captured bulb exposure %s (%.1f MB)", os.path.basename(out_path), len(data) / 1e6)
        return out_path

    def release_bulb(self) -> None:
        """Put back the shutter step a `keep_bulb` capture held at Bulb. Safe to call at any time."""
        with self._lock:
            held, self._bulb_held = self._bulb_held, None
            if held is not None and self._camera is not None and self._alive:
                self._restore_shutter(*held)

    def _restore_shutter(self, name: Optional[str], bulb: Optional[str], before: Optional[str]) -> None:
        """Live view and the next plain shot keep the operator's step, not Bulb."""
        if name is not None and bulb is not None and before and before != bulb:
            self._set_verified(name, before)

    def _bulb_choice(self, camera: Any, name: Optional[str]) -> Optional[str]:
        """This body's label for the Bulb shutter step, or None when it lists none."""
        if name is None:
            return None
        return next((c for c in _choices(self._gp, camera.get_single_config(name)) if c.strip().lower() == "bulb"), None)

    def _bulb_release(self, camera: Any) -> Optional[tuple[str, Any, Any]]:
        """(property, press, release) for this body's bulb button over USB, or None."""
        for spec in _BULB_RELEASES:
            try:
                camera.get_single_config(spec[0])
            except self._gp.GPhoto2Error:
                continue
            return spec
        return None

    def _write_action(self, camera: Any, name: str, value: Any) -> None:
        """Write a button-like property (a toggle or a remote release) with no read-back: it has no
        state to settle on."""
        widget = camera.get_single_config(name)
        widget.set_value(value)
        camera.set_single_config(name, widget)

    def _wait_for_raw(self, camera: Any) -> Any:
        """The camera path of the RAW a Bulb exposure adds. A JPEG the body adds beside it is
        deleted off the body; no RAW before the timeout is an error."""
        deadline = time.monotonic() + _BULB_FILE_TIMEOUT_S
        while time.monotonic() < deadline:
            kind, data = camera.wait_for_event(_BULB_EVENT_WAIT_MS)
            if kind != self._gp.GP_EVENT_FILE_ADDED:
                continue
            if os.path.splitext(data.name)[1].lower() in _CAMERA_RAW_EXTENSIONS:
                return data
            try:
                camera.file_delete(data.folder, data.name)
            except self._gp.GPhoto2Error as exc:
                logger.debug("gphoto2: could not delete %s off the camera: %s", data.name, exc)
        raise GphotoError(
            tr(
                "the camera sent no RAW file after the Bulb exposure; check that it is in Bulb, set to RAW, and that the release cable reaches it"
            )
        )

    def _download(self, camera: Any, path: Any) -> bytes:
        """The file's bytes, deleted off the body after the download. On a self-recycling RAM target
        the delete is redundant at worst, but a body without a capture target keeps every tethered
        object until it refuses to capture at all (issue #658)."""
        camera_file = camera.file_get(path.folder, path.name, self._gp.GP_FILE_TYPE_NORMAL)
        data = bytes(memoryview(camera_file.get_data_and_size()))
        try:
            camera.file_delete(path.folder, path.name)
        except self._gp.GPhoto2Error as exc:
            logger.debug("gphoto2: could not delete %s off the camera: %s", path.name, exc)
        return data

    def _finish_shot_async(self) -> None:
        """Drain the shot's leftover events off the caller's thread.

        The ~150 ms of wait_for_event after every still would otherwise sit between two
        channels of a triplet; on a worker it runs while the service is already switching
        the light and sleeping its LED settle. Vendor-neutral by construction — the order
        on the wire stays exactly sequential (shot → download → drain → next operation),
        because `_busy` keeps the preview parked until the queue is clean and the next
        `capture()` joins this thread before claiming the body.
        """

        def _run() -> None:
            start = time.perf_counter()
            try:
                with self._lock:
                    if self._camera is not None and self._alive:
                        self._drain_events()
                logger.info("gphoto2 post-shot drain %.0f ms (overlapped)", (time.perf_counter() - start) * 1000)
            except Exception as exc:  # noqa: BLE001 — a teardown race must not kill the worker
                logger.warning("gphoto2 post-shot drain: %s", exc)
            finally:
                self._busy.clear()

        thread = threading.Thread(target=_run, name="gphoto-drain", daemon=True)
        self._post_shot = thread
        thread.start()

    # ----- live view -------------------------------------------------------------

    def start(self) -> None:
        if self.is_running():
            return
        self.open()
        if self._preview_broken:
            # A stream already failed on this body while it kept answering. Restarting it turns
            # one bad preview into a reconnect loop, so refuse until the session is closed. A
            # reconnect or power cycle clears the flag through _reset_body_state.
            raise LiveViewUnsupported(self._live_view_refusal())
        if not self._capabilities.preview:
            # Refuse instead of letting _preview_loop find out. The body rejects
            # capture_preview at the device level, and that refusal wedges the PTP session
            # until the camera is power-cycled (issue #621). Retrying deepens the wedge, so
            # catch it before the first call.
            # Publish the settings once on the way out, which is normally the preview loop's
            # job. Without them the scan window's steppers stay empty and the preset's exposure
            # cannot resolve to this body's choice indices.
            self._publish_settings()
            raise LiveViewUnsupported(self._live_view_refusal())
        self._stop.clear()
        self._preview = threading.Thread(target=self._preview_loop, name="gphoto-liveview", daemon=True)
        self._preview.start()

    def _live_view_refusal(self) -> str:
        """Why live view is off, phrased for the operator.

        The distinction matters: most bodies list a Control/PC-Remote entry *with* preview and
        an MTP one without, so a missing bit under MTP is a wrong USB mode the user can fix,
        not a limit of the camera. Only a body that lacks it in its tethering mode (the a6000)
        genuinely cannot preview — and it still scans.
        """
        if self._preview_broken:
            # The body advertised the capability, then failed to deliver it. Say so plainly
            # instead of blaming the connection, and make clear that scanning still works.
            return tr(
                "{model} accepted the connection but its live view does not work "
                "(a gap in libgphoto2's support for this body). Scanning still works, just without a preview.",
                model=self._model or tr("this camera"),
            )
        if self._capabilities.mtp_mode:
            return tr(
                "{model} is connected in MTP mode, which has no live view. "
                "Switch the camera's USB setting to PC Remote (or Tether/Control) and reconnect.",
                model=self._model or tr("this camera"),
            )
        return tr(
            "{model} does not support live view. Scanning still works, just without a preview.", model=self._model or tr("this camera")
        )

    def is_running(self) -> bool:
        return self._preview is not None and self._preview.is_alive()

    def stop(self) -> None:
        self._stop.set()
        thread, self._preview = self._preview, None
        if thread is not None and thread.is_alive():
            thread.join(timeout=3.0)
        with self._lock:
            if self._camera is not None and self._alive and self._magnifier is not None:
                try:
                    self._release_sticky_magnifier(verify=False)
                    self._restore_focus_point()
                except Exception as exc:  # noqa: BLE001 — teardown must not raise
                    logger.warning("gphoto2: could not release the magnifier: %s", exc)

    def _preview_loop(self) -> None:
        next_settings = 0.0
        failures = 0
        # Drain after a still, never before one. Fujifilm queues post-shot events past the
        # overlapped drain's quiet window, and events left unread block capture_preview
        # (issue #658). Draining with nothing pending is worse than wasteful: on a freshly
        # opened Canon EOS, wait_for_event segfaults the process (issue #745) and no `except`
        # can catch it. `_drain_owed` is raised only by a completed still.
        saw_capture = False
        while not self._stop.is_set():
            if self._busy.is_set():  # stand aside for a capture rather than race it for the lock
                self._stop.wait(0.02)
                continue
            try:
                with self._lock:
                    if self._camera is None or not self._alive:
                        return
                    if self._drain_owed.is_set():
                        self._drain_owed.clear()
                        saw_capture = True
                        self._drain_events()
                    if not self._native_preview_active:
                        self._prepare_fuji_control()
                    self._native_preview_active = True
                    frame = self._camera.capture_preview()
                    data = bytes(memoryview(frame.get_data_and_size()))
                if not data and self._release_stalled_magnifier():
                    continue
                self._publish_frame(data)
                failures = 0
                if time.monotonic() >= next_settings:
                    self._publish_settings()
                    next_settings = time.monotonic() + _SETTINGS_INTERVAL_S
            except Exception as exc:  # noqa: BLE001 — a dropped frame must not kill the thread
                failures += 1
                if saw_capture:
                    self._drain_owed.set()  # unread events can block a retry, but only a capture leaves any
                logger.warning("gphoto2 live view (%d/%d): %s", failures, _MAX_PREVIEW_FAILURES, exc)
                if failures >= _MAX_PREVIEW_FAILURES:
                    # Repeated failures used to mean the body was gone, and the whole session was
                    # dropped. On Fujifilm bodies that verdict is wrong: capture_preview returns
                    # [-1] forever while the camera keeps shooting fine (issue #658). Tearing the
                    # session down kills a working scan, and the reopen-and-retry cycle walks the
                    # body off the USB bus. Ask the camera before deciding.
                    if self._camera_answers():
                        logger.warning("gphoto2: live view failed but the camera still answers — continuing without a preview")
                        self._preview_broken = True
                        self._report_preview_stopped(self._on_preview_unusable, self._live_view_refusal())
                        return
                    logger.warning("gphoto2: camera stopped answering, dropping the session")
                    self._alive = False  # nothing may reuse the handle; close() would join this thread
                    self._report_preview_stopped(self._on_preview_died, str(exc))
                    return
                self._stop.wait(0.5)
                continue
            self._stop.wait(_PREVIEW_INTERVAL_S)

    def _camera_answers(self) -> bool:
        """Does the body still respond to a plain property read?

        The one question that separates "this camera is gone" from "only its preview is
        broken". A config read is the cheapest vendor-neutral liveness check there is, and it
        touches nothing the preview owns. A body that advertises no CONFIG cannot be asked
        this way, so it keeps the old verdict — rare, and erring toward the safer teardown.
        """
        if not self._capabilities.config:
            return False
        try:
            with self._lock:
                camera = self._camera
                if camera is None or not self._alive:
                    return False
                name = self._property("iso")
                if name is None:
                    return False
                camera.get_single_config(name)
            return True
        except Exception:  # noqa: BLE001 — any failure here means "cannot confirm it is alive"
            return False

    def _report_preview_stopped(self, callback: Optional[Callable[[str], None]], reason: str) -> None:
        if callback is None:
            return
        try:
            callback(reason)
        except Exception:  # noqa: BLE001 — the report must not break teardown
            logger.exception("preview-stopped callback failed")

    def _publish_frame(self, data: bytes) -> None:
        tmp = f"{self._jpeg_path}.part"
        with open(tmp, "wb") as handle:
            handle.write(data)
        os.replace(tmp, self._jpeg_path)  # atomic: the UI only ever sees a whole frame

    def publish_settings(self) -> None:
        """Publish the body's settings while idle; the preview thread publishes while it streams."""
        if self.is_open() and not self.is_running():
            self._publish_settings()

    def _publish_settings(self) -> None:
        # The preview thread and the worker both publish. Read and write under the camera's lock,
        # so the newest read is the last written and one writer owns the temp file.
        with self._lock:
            try:
                payload = self.read_settings()
            except Exception as exc:  # noqa: BLE001
                logger.warning("gphoto2 settings: %s", exc)
                return
            payload["pid"] = os.getpid()  # the panel reads only a file its own session wrote
            tmp = f"{self._settings_path}.part"
            with open(tmp, "w") as handle:
                json.dump(payload, handle)
            os.replace(tmp, self._settings_path)
