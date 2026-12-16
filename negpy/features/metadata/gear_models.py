"""Domain models for the metadata library (cameras, lenses, film stocks, processes, scan setups)."""

from __future__ import annotations

from negpy.kernel.system.i18n import tr
import uuid
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Optional


class FilmFormat(str, Enum):
    FORMAT_35MM = "35mm"
    FORMAT_120 = "120"
    FORMAT_110 = "110"
    FORMAT_4X5 = "4×5"
    FORMAT_8X10 = "8×10"
    OTHER = "Other"

    @classmethod
    def from_storage(cls, value: str) -> "FilmFormat":
        """Parse a format string from gear JSON (native value or legacy alias)."""
        if value in {e.value for e in cls}:
            return cls(value)
        legacy = {
            "Format35mm": cls.FORMAT_35MM,
            "Format120": cls.FORMAT_120,
            "Format110": cls.FORMAT_110,
            "LargeFormat": cls.FORMAT_4X5,
        }
        return legacy.get(value, cls.OTHER)

    def to_storage(self) -> str:
        return self.value


class FilmColorType(str, Enum):
    COLOR_NEGATIVE = "ColorNegative"
    BW_NEGATIVE = "B&W Negative"
    COLOR_SLIDE = "ColorSlide"
    BW_SLIDE = "B&W Slide"
    OTHER = "Other"

    @classmethod
    def from_storage(cls, value: str) -> "FilmColorType":
        """Parse a color-type string from gear JSON (native value or legacy alias)."""
        if value in {e.value for e in cls}:
            return cls(value)
        legacy = {
            "ColorNegative": cls.COLOR_NEGATIVE,
            "BlackAndWhiteNegative": cls.BW_NEGATIVE,
            "ColorSlide": cls.COLOR_SLIDE,
            "BlackAndWhiteSlide": cls.BW_SLIDE,
        }
        return legacy.get(value, cls.OTHER)

    def to_storage(self) -> str:
        return self.value


def _new_id() -> str:
    return uuid.uuid4().hex


def _opt_int(value: Any) -> Optional[int]:
    try:
        return int(value) if value is not None else None
    except (TypeError, ValueError):
        return None


def _opt_float(value: Any) -> Optional[float]:
    try:
        return float(value) if value is not None else None
    except (TypeError, ValueError):
        return None


@dataclass
class Camera:
    id: str = field(default_factory=_new_id)
    make: str = ""
    model: str = ""
    display_name: str = ""
    serial_number: str = ""
    notes: str = ""
    is_bundled: bool = False

    @property
    def resolved_display_name(self) -> str:
        if self.display_name.strip():
            return self.display_name.strip()
        return f"{self.make} {self.model}".strip()

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "make": self.make,
            "model": self.model,
            "displayName": self.display_name,
            "serialNumber": self.serial_number or None,
            "notes": self.notes or None,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Camera":
        return cls(
            id=str(data.get("id") or _new_id()),
            make=str(data.get("make") or ""),
            model=str(data.get("model") or ""),
            display_name=str(data.get("displayName") or data.get("display_name") or ""),
            serial_number=str(data.get("serialNumber") or data.get("serial_number") or ""),
            notes=str(data.get("notes") or ""),
        )


@dataclass
class Lens:
    id: str = field(default_factory=_new_id)
    lens_model: str = ""
    make: str = ""
    display_name: str = ""
    focal_length_mm: Optional[float] = None
    max_aperture: Optional[float] = None
    serial_number: str = ""
    notes: str = ""
    is_bundled: bool = False

    @property
    def resolved_display_name(self) -> str:
        if self.display_name.strip():
            return self.display_name.strip()
        if self.lens_model.strip():
            return self.lens_model.strip()
        return tr("Unnamed lens")

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {
            "id": self.id,
            "lensModel": self.lens_model,
            "make": self.make or None,
            "displayName": self.display_name,
            "serialNumber": self.serial_number or None,
            "notes": self.notes or None,
        }
        if self.focal_length_mm is not None:
            d["focalLength"] = self.focal_length_mm
        if self.max_aperture is not None:
            d["maxAperture"] = self.max_aperture
        return d

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Lens":
        fl = data.get("focalLength", data.get("focal_length_mm"))
        ap = data.get("maxAperture", data.get("max_aperture"))
        return cls(
            id=str(data.get("id") or _new_id()),
            lens_model=str(data.get("lensModel") or data.get("lens_model") or ""),
            make=str(data.get("make") or ""),
            display_name=str(data.get("displayName") or data.get("display_name") or ""),
            focal_length_mm=float(fl) if fl is not None else None,
            max_aperture=float(ap) if ap is not None else None,
            serial_number=str(data.get("serialNumber") or data.get("serial_number") or ""),
            notes=str(data.get("notes") or ""),
        )


@dataclass(frozen=True)
class EdgeColorLine:
    """A colored line printed on the film edge, `at` mm in from the edge, in a named `color` (green or red).
    `thickness` is the line's height in mm; `None` takes the shared default, so the inner and outer lines can differ in weight.
    `dashed` marks a line broken into solid segments with gaps, the other color staying solid (a few stocks print it so)."""

    at: float
    color: str
    thickness: Optional[float] = None
    dashed: bool = False


@dataclass(frozen=True)
class FilmEdge:
    """What a stock prints on its rebate; an empty field falls back to the stock's name.

    `style` is a film edge layout key, `dx` reads "part1-part2", and `prints_as` names the stock whose edge print
    this film carries (a respooled cine stock), which then decides every other field."""

    style: str = ""
    maker: str = ""
    text: str = ""
    code: str = ""
    dx: str = ""
    prints_as: str = ""
    source: str = ""
    color_lines: tuple[EdgeColorLine, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        values = {
            "style": self.style,
            "maker": self.maker,
            "text": self.text,
            "code": self.code,
            "dx": self.dx,
            "printsAs": self.prints_as,
            "source": self.source,
        }
        result = {key: value for key, value in values.items() if value}
        if self.color_lines:
            color_lines = []
            for line in self.color_lines:
                entry = {"at": line.at, "color": line.color}
                if line.thickness is not None:
                    entry["thickness"] = line.thickness
                if line.dashed:
                    entry["dashed"] = True
                color_lines.append(entry)
            result["colorLines"] = color_lines
        return result

    @classmethod
    def from_dict(cls, data: Any) -> Optional["FilmEdge"]:
        if not isinstance(data, dict):
            return None
        return cls(
            style=str(data.get("style") or ""),
            maker=str(data.get("maker") or ""),
            text=str(data.get("text") or ""),
            code=str(data.get("code") or ""),
            dx=str(data.get("dx") or ""),
            prints_as=str(data.get("printsAs") or data.get("prints_as") or ""),
            source=str(data.get("source") or ""),
            color_lines=tuple(
                EdgeColorLine(
                    float(line["at"]),
                    str(line["color"]),
                    thickness=(float(line["thickness"]) if line.get("thickness") is not None else None),
                    dashed=bool(line.get("dashed", False)),
                )
                for line in (data.get("colorLines") or [])
                if isinstance(line, dict) and "at" in line and "color" in line
            ),
        )


@dataclass
class Carton:
    """A stock's 135 carton face, as the album picker draws it.

    The colors are the carton's own printing, so they are data and not theme tokens.
    A stock that names none takes the ones its film type prints.
    """

    face: str = ""
    band: str = ""
    brand: str = ""
    model: str = ""

    @classmethod
    def from_dict(cls, data: Any) -> Optional["Carton"]:
        if not isinstance(data, dict):
            return None
        return cls(
            face=str(data.get("face") or ""),
            band=str(data.get("band") or ""),
            brand=str(data.get("brand") or ""),
            model=str(data.get("model") or ""),
        )

    def to_dict(self) -> dict[str, str]:
        return {"face": self.face, "band": self.band, "brand": self.brand, "model": self.model}


@dataclass
class FilmStock:
    id: str = field(default_factory=_new_id)
    manufacturer: str = ""
    stock_name: str = ""
    display_name: str = ""
    iso: int = 100
    format: FilmFormat = FilmFormat.FORMAT_35MM
    color_type: FilmColorType = FilmColorType.COLOR_NEGATIVE
    notes: str = ""
    edge: Optional[FilmEdge] = None
    carton: Optional[Carton] = None
    is_bundled: bool = False

    @property
    def resolved_display_name(self) -> str:
        if self.display_name.strip():
            return self.display_name.strip()
        if self.manufacturer.strip():
            return f"{self.manufacturer} {self.stock_name}".strip()
        return self.stock_name.strip()

    @property
    def full_film_label(self) -> str:
        if self.manufacturer.strip():
            return f"{self.manufacturer} {self.stock_name}".strip()
        return self.stock_name.strip()

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "displayName": self.display_name,
            "manufacturer": self.manufacturer,
            "stockName": self.stock_name,
            "iso": self.iso,
            "format": self.format.to_storage(),
            "colorType": self.color_type.to_storage(),
            "notes": self.notes or None,
            **({"edge": self.edge.to_dict()} if self.edge else {}),
            **({"carton": self.carton.to_dict()} if self.carton else {}),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "FilmStock":
        fmt_raw = data.get("format", "35mm")
        if isinstance(fmt_raw, FilmFormat):
            fmt = fmt_raw
        else:
            fmt = FilmFormat.from_storage(str(fmt_raw))

        ct_raw = data.get("colorType", data.get("color_type", "ColorNegative"))
        if isinstance(ct_raw, FilmColorType):
            ct = ct_raw
        else:
            ct = FilmColorType.from_storage(str(ct_raw))

        return cls(
            id=str(data.get("id") or _new_id()),
            manufacturer=str(data.get("manufacturer") or ""),
            stock_name=str(data.get("stockName") or data.get("stock_name") or ""),
            display_name=str(data.get("displayName") or data.get("display_name") or ""),
            iso=int(data.get("iso") or 100),
            format=fmt,
            color_type=ct,
            notes=str(data.get("notes") or ""),
            edge=FilmEdge.from_dict(data.get("edge")),
            carton=Carton.from_dict(data.get("carton")),
        )


@dataclass
class DevelopmentProcess:
    """A development recipe: what the film was souped in, and by how much."""

    id: str = field(default_factory=_new_id)
    display_name: str = ""
    developer: str = ""
    dilution: str = ""
    push_pull: int = 0
    time_seconds: Optional[int] = None
    temperature_c: Optional[float] = None
    notes: str = ""
    is_bundled: bool = False

    @property
    def resolved_display_name(self) -> str:
        if self.display_name.strip():
            return self.display_name.strip()
        if self.developer.strip():
            return " ".join(p for p in (self.developer.strip(), self.dilution.strip()) if p)
        return tr("Unnamed process")

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "displayName": self.display_name,
            "developer": self.developer,
            "dilution": self.dilution,
            "pushPull": self.push_pull,
            "timeSeconds": self.time_seconds,
            "temperatureC": self.temperature_c,
            "notes": self.notes or None,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "DevelopmentProcess":
        return cls(
            id=str(data.get("id") or _new_id()),
            display_name=str(data.get("displayName") or data.get("display_name") or ""),
            developer=str(data.get("developer") or ""),
            dilution=str(data.get("dilution") or ""),
            push_pull=int(data.get("pushPull") or data.get("push_pull") or 0),
            time_seconds=_opt_int(data.get("timeSeconds", data.get("time_seconds"))),
            temperature_c=_opt_float(data.get("temperatureC", data.get("temperature_c"))),
            notes=str(data.get("notes") or ""),
        )


@dataclass
class ScanSetup:
    """A digitizing setup, named so the same rig is written the same way every time."""

    id: str = field(default_factory=_new_id)
    display_name: str = ""
    scanning: str = ""
    notes: str = ""
    is_bundled: bool = False

    @property
    def resolved_display_name(self) -> str:
        if self.display_name.strip():
            return self.display_name.strip()
        if self.scanning.strip():
            return self.scanning.strip()
        return tr("Unnamed scan setup")

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "displayName": self.display_name,
            "scanning": self.scanning,
            "notes": self.notes or None,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ScanSetup":
        return cls(
            id=str(data.get("id") or _new_id()),
            display_name=str(data.get("displayName") or data.get("display_name") or ""),
            scanning=str(data.get("scanning") or ""),
            notes=str(data.get("notes") or ""),
        )


@dataclass
class GearLibrary:
    """In-memory snapshot of all library collections."""

    cameras: list[Camera] = field(default_factory=list)
    lenses: list[Lens] = field(default_factory=list)
    film_stocks: list[FilmStock] = field(default_factory=list)
    processes: list[DevelopmentProcess] = field(default_factory=list)
    scan_setups: list[ScanSetup] = field(default_factory=list)

    def get_camera(self, camera_id: str) -> Optional[Camera]:
        return next((c for c in self.cameras if c.id == camera_id), None)

    def get_lens(self, lens_id: str) -> Optional[Lens]:
        return next((lens for lens in self.lenses if lens.id == lens_id), None)

    def get_film_stock(self, film_stock_id: str) -> Optional[FilmStock]:
        return next((f for f in self.film_stocks if f.id == film_stock_id), None)

    def get_process(self, process_id: str) -> Optional[DevelopmentProcess]:
        return next((p for p in self.processes if p.id == process_id), None)

    def get_scan_setup(self, scan_setup_id: str) -> Optional[ScanSetup]:
        return next((s for s in self.scan_setups if s.id == scan_setup_id), None)
