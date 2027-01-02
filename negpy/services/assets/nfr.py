"""Roll notes import: the capture notes a film logging app kept while the roll was shot.

An NFR file (Negative Film Roll 1.x, https://github.com/MatthiasToberer/nfr-format) is a zip with
``roll.json`` at its root and one preview per frame, or a plain ``.nfr.json``. It is mapped onto the
older ``.negativicer`` layout, which is still read: a zip of ``<name>/roll.json`` and its previews.
A NegPy roll links to one file with its match options (``RollLink``). Each matched scan's notes are
kept under its unforked hash. Hydration fills only the empty Metadata fields from them, so a value
the user typed or the roll holds wins.
"""

import json
import math
import os
import re
import zipfile
from dataclasses import dataclass, field, replace
from typing import Any, Dict, List, Optional, Sequence, Tuple

from negpy.features.metadata.models import MetadataConfig
from negpy.services.assets.rolls import unforked_hash

NOTES_KEY = "nfr_frames"
LINKS_KEY = "nfr_rolls"
_FORMAT = "negativicer-roll"
_NFR_FORMAT = "nfr"
_NFR_MAJOR = "1"

_FILM_COLOR_TYPES = {
    "bw": "B&W Negative",
    "color": "ColorNegative",
    "c41": "ColorNegative",
    "slide": "ColorSlide",
    "e6": "ColorSlide",
    "bwslide": "B&W Slide",
}
_NFR_FILM_TYPES = {"bwnegative": "bw", "colornegative": "color", "colorslide": "slide", "bwslide": "bwslide"}


class UnsupportedVersion(ValueError):
    """An NFR file of a major version this reader does not know."""

    def __init__(self, version: str):
        super().__init__(f"NFR version {version} is not supported")
        self.version = version


_TRAILING_NUMBER = re.compile(r"(\d+)$")

MATCH_AUTO = "auto"
MATCH_NUMBER = "number"
MATCH_ORDER = "order"
MATCH_MODES = (MATCH_AUTO, MATCH_NUMBER, MATCH_ORDER)


@dataclass(frozen=True)
class RollLink:
    """A NegPy roll's NFR archive and how its scans pair with the archive's frames.
    ``frames`` holds the frame the user chose for a scan, by unforked hash; 0 pairs it with none."""

    archive: str
    match: str = MATCH_AUTO
    first_frame: int = 1
    measured_shutter: bool = False
    frames: Dict[str, int] = field(default_factory=dict)


@dataclass(frozen=True)
class MeteringPoint:
    """A metered spot: position on the phone preview (0..1, top left origin) and its target zone."""

    x: float
    y: float
    zone: float


@dataclass(frozen=True)
class NfrFrame:
    number: int
    metadata: Dict[str, Any]
    points: Tuple[MeteringPoint, ...] = ()
    preview: str = ""


@dataclass(frozen=True)
class NfrRoll:
    name: str
    frames: Dict[int, NfrFrame] = field(default_factory=dict)
    has_measurements: bool = False


def _split_make(name: str) -> Tuple[str, str]:
    """("Yashica", "FX-3") from "Yashica FX-3"; a one-word name is a model alone."""
    parts = name.strip().split(None, 1)
    return (parts[0], parts[1]) if len(parts) == 2 else ("", name.strip())


def _shutter_text(seconds: float) -> str:
    if seconds <= 0:
        return ""
    if seconds < 1:
        return f"1/{round(1 / seconds)}s"
    return f"{seconds:g}s"


def _measured_seconds(nominal: float, measurements: Sequence[dict]) -> Optional[float]:
    """The mean measured time of the camera's speed closest to *nominal*, within a sixth of a stop."""
    best: Optional[Tuple[float, float]] = None
    for m in measurements:
        set_to = float(m.get("nominalSeconds") or 0)
        samples = [float(s) for s in m.get("samples") or () if s]
        if set_to <= 0 or not samples:
            continue
        error = abs(math.log2(set_to / nominal))
        if error <= 1 / 6 and (best is None or error < best[0]):
            best = (error, sum(samples) / len(samples))
    return best[1] if best else None


def _exposure_text(exposure: dict, measurements: Sequence[dict] = ()) -> str:
    parts = []
    seconds = float(exposure.get("shutterSeconds") or 0)
    if shutter := _shutter_text(seconds):
        measured = _measured_seconds(seconds, measurements) if measurements else None
        parts.append(f"{shutter} (measured {_shutter_text(measured)})" if measured else shutter)
    if (aperture := str(exposure.get("apertureLabel") or "").strip()) not in ("", "-"):
        parts.append(f"f/{aperture}")
    if exposure.get("iso"):
        parts.append(f"ISO {int(exposure['iso'])}")
    # Negativicer's own compensation is an EV offset: positive means less light. Shown as on a camera's dial.
    comp = -float(exposure.get("compensationEV") or 0)
    if comp:
        parts.append(f"{comp:+g} EV")
    return " ".join(parts)


def _film_format(capture_format: str) -> str:
    fmt = capture_format.lower()
    if fmt.startswith("35mm"):
        return "35mm"
    if fmt.startswith("120"):
        return "120"
    if fmt.startswith(("4x5", "4×5")):
        return "4×5"
    if fmt.startswith(("8x10", "8×10")):
        return "8×10"
    return ""


def _normalized(text: str) -> str:
    return re.sub(r"[^a-z0-9]", "", text.lower())


def match_film_stock(film: dict, film_stocks: Sequence[Any]) -> str:
    """The id of the catalog stock of the same maker and ISO that the NFR film names, or ""."""
    brand = _normalized(str(film.get("brand") or ""))
    name = _normalized(str(film.get("name") or ""))
    iso = film.get("boxISO")
    for stock in film_stocks:
        maker = _normalized(stock.manufacturer)
        if not maker or not brand or not (maker in brand or brand in maker):
            continue
        if _normalized(stock.stock_name) == name and (iso is None or stock.iso == iso):
            return stock.id
    return ""


_DILUTION = re.compile(r"^(.*?)\s*\(?\b(\d+(?:[.,]\d+)?\s*[:+]\s*\d+|stock)\)?$", re.I)


def _development_metadata(development: dict) -> Dict[str, Any]:
    """Developer, dilution, time, temperature and push from the roll's development notes;
    a dilution written after the developer ("Rodinal 1:25") goes to its own field as "1+25"."""
    fields: Dict[str, Any] = {}
    developer = str(development.get("developer") or "").strip()
    if match := _DILUTION.match(developer):
        developer = match.group(1).strip()
        fields["process_dilution"] = re.sub(r"\s*[:+]\s*", "+", match.group(2))
    if dilution := str(development.get("dilution") or "").strip():
        fields["process_dilution"] = dilution
    fields["developer"] = developer
    if development.get("minutes"):
        fields["process_time_seconds"] = round(float(development["minutes"]) * 60)
    if development.get("temperatureC") is not None:
        fields["process_temperature_c"] = float(development["temperatureC"])
    if development.get("pushPull"):
        fields["push_pull"] = max(-3, min(3, int(development["pushPull"])))
    return fields


def _lens_metadata(lens: dict) -> Dict[str, Any]:
    if not lens.get("name"):
        return {}
    fields: Dict[str, Any] = {
        "lens_make": str(lens.get("make") or "").strip() or _split_make(str(lens["name"]))[0],
        "lens_model": str(lens["name"]).strip(),
    }
    if lens.get("focalLengthMM"):
        fields["focal_length_mm"] = float(lens["focalLengthMM"])
    # Negativicer names the f-number range; the widest opening is the smaller number.
    apertures = [float(a) for a in (lens.get("minAperture"), lens.get("maxAperture")) if a]
    if apertures:
        fields["max_aperture"] = min(apertures)
    return fields


def _roll_metadata(data: dict, name: str, film_stocks: Sequence[Any]) -> Dict[str, Any]:
    camera = data.get("camera") or {}
    lens = data.get("lens") or {}
    film = data.get("film") or {}
    fields: Dict[str, Any] = {"capture_roll": name}
    if camera.get("name"):
        fields["camera_make"], fields["camera_model"] = _split_make(str(camera["name"]))
        if camera.get("make") and camera.get("model"):
            fields["camera_make"], fields["camera_model"] = str(camera["make"]).strip(), str(camera["model"]).strip()
        fields["format"] = _film_format(str(camera.get("captureFormat") or ""))
    fields.update(_lens_metadata(lens))
    if film.get("name"):
        brand = str(film.get("brand") or "").strip()
        fields["film"] = f"{brand} {film['name']}".strip()
        fields["film_manufacturer"] = brand
        if film.get("boxISO"):
            fields["film_iso"] = int(film["boxISO"])
        fields["film_color_type"] = _FILM_COLOR_TYPES.get(str(film.get("stockType") or "").lower(), "")
        fields["film_stock_id"] = match_film_stock(film, film_stocks)
    fields.update(_development_metadata((data.get("roll") or {}).get("development") or {}))
    return {k: v for k, v in fields.items() if v not in ("", None)}


def _frame_metadata(exposure: dict, measurements: Sequence[dict]) -> Dict[str, Any]:
    fields: Dict[str, Any] = {
        "capture_frame": int(exposure["frameNumber"]),
        "capture_date": str(exposure.get("timestamp") or ""),
        "exposure_override": _exposure_text(exposure, measurements),
    }
    if exposure.get("gpsLatitude") is not None and exposure.get("gpsLongitude") is not None:
        fields["gps_latitude"] = float(exposure["gpsLatitude"])
        fields["gps_longitude"] = float(exposure["gpsLongitude"])
    return {k: v for k, v in fields.items() if v not in ("", None)}


def _points(exposure: dict) -> Tuple[MeteringPoint, ...]:
    """Spot readings only: an average reading has no position to pin."""
    return tuple(
        MeteringPoint(x=float(p["x"]), y=float(p["y"]), zone=float(p["zone"]))
        for p in exposure.get("meteringPoints") or ()
        if p.get("x") is not None and p.get("y") is not None and p.get("zone") is not None
    )


def parse_roll(data: dict, name: str, film_stocks: Sequence[Any] = (), measured_shutter: bool = False) -> NfrRoll:
    """A roll from the parsed ``roll.json``; *measured_shutter* adds the camera's measured time
    to each shutter speed. Raises ValueError when it is no NFR roll."""
    if data.get("format") != _FORMAT or not isinstance(data.get("roll"), dict):
        raise ValueError("not an NFR roll")
    roll_fields = _roll_metadata(data, name, film_stocks)
    camera_measurements = (data.get("camera") or {}).get("shutterMeasurements") or ()
    previews = data.get("frameImages") or {}
    frames: Dict[int, NfrFrame] = {}
    for exposure in data["roll"].get("exposures") or ():
        if exposure.get("frameNumber") is None:
            continue
        number = int(exposure["frameNumber"])
        # A frame's own lens (NFR) carries a leaf shutter's measurements.
        measurements = (exposure.get("shutterMeasurements") or camera_measurements) if measured_shutter else ()
        frames[number] = NfrFrame(
            number=number,
            metadata={**roll_fields, **_lens_metadata(exposure.get("lens") or {}), **_frame_metadata(exposure, measurements)},
            points=_points(exposure),
            preview=str(previews.get(str(number)) or ""),
        )
    has_measurements = bool(camera_measurements) or any(e.get("shutterMeasurements") for e in data["roll"].get("exposures") or ())
    return NfrRoll(name=name, frames=frames, has_measurements=has_measurements)


def _nfr_measurements(owner: dict) -> List[dict]:
    return [
        {"nominalSeconds": m.get("nominalSeconds"), "samples": m.get("measuredSeconds")} for m in owner.get("shutterMeasurements") or ()
    ]


def _nfr_capture_format(value: str) -> str:
    if value.startswith("135"):
        return "35mm"
    if value.startswith(("120-", "220-")):
        return "120"
    return value.removeprefix("sheet-") if value in ("sheet-4x5", "sheet-8x10") else ""


def _legacy_compensation(value: Any, negativicer_10: bool) -> Optional[float]:
    """An NFR compensation in the legacy sign. NFR 1.1 counts positive as more light; Negativicer wrote
    its 1.0 files in its own sign already."""
    if value is None:
        return None
    return float(value) if negativicer_10 else -float(value)


def _nfr_exposure(frame: dict, lenses: Dict[str, dict], negativicer_10: bool = False) -> dict:
    """An NFR frame as a legacy exposure; a blank frame keeps only its number."""
    exposure: Dict[str, Any] = {"frameNumber": frame["number"]}
    if frame.get("blank"):
        return exposure
    iso = frame.get("iso")
    location = frame.get("location") or {}
    metering = frame.get("metering") or {}
    lens = lenses.get(str(frame.get("lensId") or ""), {})
    exposure.update(
        apertureLabel=f"{float(frame['aperture']):g}" if frame.get("aperture") else "",
        shutterSeconds=frame.get("shutterSeconds"),
        iso=iso,
        compensationEV=_legacy_compensation(frame.get("exposureCompensationEV"), negativicer_10),
        timestamp=frame.get("takenAt"),
        gpsLatitude=location.get("latitude"),
        gpsLongitude=location.get("longitude"),
        lens=lens,
        shutterMeasurements=_nfr_measurements(lens),
        meteringPoints=[
            {
                **p,
                "evAtISO": float(p["ev100"]) + math.log2(float(iso) / 100) if iso and p.get("ev100") is not None else None,
            }
            for p in metering.get("points") or ()
            if isinstance(p, dict)
        ],
    )
    return exposure


def _from_nfr(data: dict, name: str) -> Tuple[dict, str]:
    """An NFR 1.x document as the legacy roll document, and the roll's name.
    Raises UnsupportedVersion for another major version."""
    version = str(data.get("specVersion") or "")
    if version.split(".")[0] != _NFR_MAJOR:
        raise UnsupportedVersion(version or "?")
    negativicer_10 = version == "1.0" and str((data.get("generator") or {}).get("name") or "") == "Negativicer"
    camera = data.get("camera") or {}
    lenses = {str(lens.get("id")): lens for lens in data.get("lenses") or () if isinstance(lens, dict)}
    film = data.get("film") or {}
    development = data.get("development") or {}
    frames = [f for f in data.get("frames") or () if isinstance(f, dict) and f.get("number") is not None]
    legacy = {
        "format": _FORMAT,
        "camera": {
            "name": camera.get("name"),
            "make": camera.get("make"),
            "model": camera.get("model"),
            "captureFormat": _nfr_capture_format(str(camera.get("format") or "")),
            "shutterMeasurements": _nfr_measurements(camera),
        },
        # The roll's lens is the first frame's; a frame with another lens names its own.
        "lens": next((lenses[str(f.get("lensId"))] for f in frames if str(f.get("lensId")) in lenses), {}),
        "film": {
            "brand": film.get("brand"),
            "name": film.get("name"),
            "boxISO": film.get("boxISO"),
            "stockType": _NFR_FILM_TYPES.get(str(film.get("type") or "").lower(), ""),
        },
        "frameImages": {str(f["number"]): f["image"] for f in frames if f.get("image")},
        "roll": {
            "exposures": [_nfr_exposure(f, lenses, negativicer_10) for f in frames],
            "development": {
                "developer": development.get("developer"),
                "dilution": development.get("dilution"),
                "minutes": development.get("timeMinutes"),
                "temperatureC": development.get("temperatureC"),
                "pushPull": round(float(development["pushPullStops"])) if development.get("pushPullStops") else None,
            },
        },
    }
    roll = data.get("roll") or {}
    title = str(roll.get("title") or "").strip()
    return legacy, title or (f"Roll {roll['number']}" if roll.get("number") else name)


def _read_document(path: str) -> Tuple[dict, str]:
    """The ``roll.json`` of a zip (at its root, or in one top folder) or of a plain JSON file, and the roll's name."""
    name = os.path.basename(path)
    for suffix in (".nfr.json", ".nfr", ".negativicer", ".json"):
        if name.lower().endswith(suffix):
            name = name[: -len(suffix)]
            break
    if not zipfile.is_zipfile(path):
        with open(path, "rb") as f:
            return json.loads(f.read()), name
    with zipfile.ZipFile(path) as archive:
        members = [n for n in archive.namelist() if n.rsplit("/", 1)[-1] == "roll.json"]
        if not members:
            raise ValueError("no roll.json in the archive")
        member = min(members, key=lambda n: n.count("/"))
        data = json.loads(archive.read(member))
    return data, member.rsplit("/", 1)[0] if "/" in member else name


def read_roll(path: str, film_stocks: Sequence[Any] = (), measured_shutter: bool = False) -> NfrRoll:
    """The roll in an NFR file or a ``.negativicer`` archive, told apart by their content.
    Raises OSError, zipfile.BadZipFile or ValueError (UnsupportedVersion for an unknown NFR major)."""
    data, name = _read_document(path)
    if not isinstance(data, dict):
        raise ValueError("roll.json holds no object")
    if data.get("format") == _NFR_FORMAT:
        data, name = _from_nfr(data, name)
    return parse_roll(data, name, film_stocks, measured_shutter)


def _with_roll_fields(roll: NfrRoll, fields: Dict[str, Any]) -> NfrRoll:
    frames = {n: replace(f, metadata={**f.metadata, **fields}) for n, f in roll.frames.items()}
    return replace(roll, frames=frames)


def _recipe(process: Any) -> tuple:
    return (
        _normalized(process.developer),
        process.dilution.replace(" ", "").replace(":", "+"),
        process.push_pull,
        process.time_seconds,
        process.temperature_c,
    )


def with_gear(roll: NfrRoll, library: Any) -> Tuple[NfrRoll, bool]:
    """The roll with its camera, lens, film and development linked to gear library items, which the Metadata
    tab selects by id. Missing items join *library* as personal gear; the flag says whether any did."""
    from negpy.features.metadata.gear_models import Camera, DevelopmentProcess, FilmColorType, FilmFormat, FilmStock, Lens

    if not roll.frames:
        return roll, False
    meta = next(iter(roll.frames.values())).metadata
    ids: Dict[str, Any] = {}
    added = False
    if meta.get("camera_model"):
        key = _normalized(f"{meta.get('camera_make', '')} {meta['camera_model']}")
        camera = next((c for c in library.cameras if _normalized(f"{c.make} {c.model}") == key), None)
        if camera is None:
            camera = Camera(make=meta.get("camera_make", ""), model=meta["camera_model"])
            library.cameras.append(camera)
            added = True
        ids["camera_id"] = camera.id
    if meta.get("lens_model"):
        key = _normalized(meta["lens_model"])
        focal = meta.get("focal_length_mm")
        lens = next(
            (
                lens
                for lens in library.lenses
                if _normalized(lens.lens_model or lens.display_name) == key and (focal is None or lens.focal_length_mm == focal)
            ),
            None,
        )
        if lens is None:
            lens = Lens(
                lens_model=meta["lens_model"],
                make=meta.get("lens_make", ""),
                focal_length_mm=focal,
                max_aperture=meta.get("max_aperture"),
            )
            library.lenses.append(lens)
            added = True
        ids["lens_id"] = lens.id
    if meta.get("film") and not meta.get("film_stock_id"):
        maker = meta.get("film_manufacturer", "")
        name = meta["film"][len(maker) :].strip() if maker and meta["film"].startswith(maker) else meta["film"]
        stock_id = match_film_stock({"brand": maker, "name": name, "boxISO": meta.get("film_iso")}, library.film_stocks)
        if not stock_id:
            stock = FilmStock(
                manufacturer=maker,
                stock_name=name,
                iso=int(meta.get("film_iso") or 100),
                format=FilmFormat.from_storage(meta.get("format") or "35mm"),
                color_type=FilmColorType.from_storage(meta.get("film_color_type") or "ColorNegative"),
            )
            library.film_stocks.append(stock)
            added = True
            stock_id = stock.id
        ids["film_stock_id"] = stock_id
    if meta.get("developer"):
        process = DevelopmentProcess(
            developer=meta["developer"],
            dilution=meta.get("process_dilution", ""),
            push_pull=meta.get("push_pull", 0),
            time_seconds=meta.get("process_time_seconds"),
            temperature_c=meta.get("process_temperature_c"),
        )
        saved = next((p for p in library.processes if _recipe(p) == _recipe(process)), None)
        if saved is None:
            library.processes.append(process)
            added = True
        ids["process_id"] = (saved or process).id
    return (_with_roll_fields(roll, ids) if ids else roll), added


def frame_number(path: str) -> Optional[int]:
    """The frame number a scan's file name ends in (``roll2_00007.ARW`` is 7), or None."""
    match = _TRAILING_NUMBER.search(os.path.splitext(os.path.basename(path))[0])
    number = int(match.group(1)) if match else 0
    return number or None


def _basename(asset: dict) -> str:
    return os.path.basename(asset["path"])


def match_frames(
    roll: NfrRoll,
    assets: Sequence[dict],
    mode: str = MATCH_AUTO,
    first_frame: int = 1,
    chosen: Optional[Dict[str, int]] = None,
) -> List[Tuple[dict, NfrFrame]]:
    """Each scan paired with an NFR frame. ``number`` takes the number the file name ends
    in; ``order`` pairs the numbered scans, sorted by name, with the frames from *first_frame* on.
    ``auto`` takes the number, or else the order if the counts agree, since a name can end in a
    camera counter (``_A7_2294.ARW``). A frame in *chosen* wins over both."""
    by_number = {unforked_hash(a["hash"]): n for a in assets if (n := frame_number(a["path"])) in roll.frames}
    numbered = sorted((a for a in assets if frame_number(a["path"])), key=_basename)
    frames = [n for n in sorted(roll.frames) if n >= first_frame]
    by_order = {unforked_hash(a["hash"]): n for a, n in zip(numbered, frames)}
    if mode == MATCH_NUMBER:
        paired = by_number
    elif mode == MATCH_ORDER:
        paired = by_order
    else:
        paired = by_number or (by_order if len(numbered) == len(frames) else {})
    paired = {**paired, **(chosen or {})}
    return [(a, roll.frames[n]) for a in assets if (n := paired.get(unforked_hash(a["hash"]), 0)) in roll.frames]


def remember(repo: Any, archive_path: str, matches: Sequence[Tuple[dict, NfrFrame]], assets: Sequence[dict] = ()) -> Dict[str, dict]:
    """Store the notes of each matched scan and drop those of the other *assets*, which no frame
    pairs with now. Returns the notes they replace, by unforked hash."""
    saved = repo.get_global_setting(NOTES_KEY, default=None)
    store = dict(saved) if isinstance(saved, dict) else {}
    previous = {}
    for asset in [*assets, *(a for a, _ in matches)]:
        key = unforked_hash(asset["hash"])
        if isinstance(store.get(key), dict):
            previous[key] = store.pop(key)
    for asset, frame in matches:
        store[unforked_hash(asset["hash"])] = {
            "archive": archive_path,
            "frame": frame.number,
            "metadata": frame.metadata,
            "points": [[p.x, p.y, p.zone] for p in frame.points],
            "preview": frame.preview,
        }
    repo.save_global_setting(NOTES_KEY, store)
    return previous


def roll_link(repo: Any, roll_id: str) -> Optional[RollLink]:
    entry = (repo.get_global_setting(LINKS_KEY, default=None) or {}).get(roll_id)
    if not isinstance(entry, dict) or not entry.get("archive"):
        return None
    return RollLink(
        archive=str(entry["archive"]),
        match=entry.get("match") if entry.get("match") in MATCH_MODES else MATCH_AUTO,
        first_frame=max(1, int(entry.get("first_frame") or 1)),
        measured_shutter=bool(entry.get("measured_shutter")),
        frames={str(k): int(v) for k, v in (entry.get("frames") or {}).items()},
    )


def save_link(repo: Any, roll_id: str, link: Optional[RollLink]) -> None:
    """Store *roll_id*'s link; None removes it."""
    store = dict(repo.get_global_setting(LINKS_KEY, default=None) or {})
    if link is None:
        store.pop(roll_id, None)
    else:
        store[roll_id] = {
            "archive": link.archive,
            "match": link.match,
            "first_frame": link.first_frame,
            "measured_shutter": link.measured_shutter,
            "frames": dict(link.frames),
        }
    repo.save_global_setting(LINKS_KEY, store)


def frame_notes(repo: Any, file_hash: str) -> Optional[dict]:
    store = repo.get_global_setting(NOTES_KEY, default=None)
    if not isinstance(store, dict) or not file_hash:
        return None
    notes = store.get(unforked_hash(file_hash))
    return notes if isinstance(notes, dict) else None


def metering_points(notes: Optional[dict]) -> Tuple[MeteringPoint, ...]:
    if not notes:
        return ()
    return tuple(MeteringPoint(x=float(p[0]), y=float(p[1]), zone=float(p[2])) for p in notes.get("points") or ())


def filled_metadata(meta: MetadataConfig, notes: Optional[dict], previous: Optional[dict] = None) -> MetadataConfig:
    """*meta* with each field that still holds the *previous* notes' value cleared, then each
    empty field taken from *notes*. A new import corrects an earlier one, never a typed value."""
    blank = MetadataConfig()
    before = (previous or {}).get("metadata") or {}
    cleared = {key: getattr(blank, key) for key, value in before.items() if hasattr(meta, key) and getattr(meta, key) == value}
    meta = replace(meta, **cleared) if cleared else meta
    taken = {
        key: value
        for key, value in ((notes or {}).get("metadata") or {}).items()
        if hasattr(meta, key) and getattr(meta, key) in ("", None, getattr(blank, key))
    }
    return replace(meta, **taken) if taken else meta


def preview_bytes(notes: Optional[dict]) -> Optional[bytes]:
    """The phone preview of the frame, read from its archive; None when the archive moved or lacks it."""
    if not notes or not notes.get("preview") or not notes.get("archive"):
        return None
    preview = str(notes["preview"])
    try:
        with zipfile.ZipFile(str(notes["archive"])) as archive:
            member = next((n for n in archive.namelist() if n == preview or n.endswith("/" + preview)), None)
            return archive.read(member) if member else None
    except (OSError, zipfile.BadZipFile):
        return None
