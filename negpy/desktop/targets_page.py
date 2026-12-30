"""The targets page while it is open: the Auto Density and Auto Grade targets as its sliders have them, and photos of
the open roll that print again at each change."""

from dataclasses import dataclass, field
from typing import Collection, Dict, FrozenSet, List, Optional

from PyQt6.QtCore import QObject, QSizeF, pyqtSignal
from PyQt6.QtGui import QImage

from negpy.desktop.workers.target_samples import SampleFrame, TargetSamples
from negpy.domain.models import WorkspaceConfig
from negpy.features.exposure.models import DEFAULT_TARGETS, EXPOSURE_CONSTANTS, TUNABLE_TARGETS, apply_targets
from negpy.services.assets.half_frame import asset_slice

Targets = Dict[str, float]

#: Each photo more makes all of them smaller and a drag slower.
MOST_PHOTOS = 8
#: Photos taken off the page that can come back with their print. Each keeps about 25 MB.
_MOST_ASIDE = 4


def _same(a: Targets, b: Targets) -> bool:
    return all(abs(a[key] - b[key]) < 1e-6 for key in TUNABLE_TARGETS)


@dataclass
class SamplePhoto:
    name: str  # Bright, Normal, Flat or Dark; "" for one the user chose
    file_name: str
    file_hash: str = ""
    auto: bool = True  # the targets can move it
    key: int = 0  # its number in `TargetSamples`
    levels: List[QImage] = field(default_factory=list)  # the picture and its halves; the thumbnail until the first print
    request: int = 0  # of the print it shows
    before: Optional[QImage] = None  # its print when the slider in use was still
    unchanged: bool = False  # the slider in use leaves it as it was
    shape: QSizeF = field(default_factory=QSizeF)  # of its place while it has no picture
    config: Optional[WorkspaceConfig] = None  # the edits it prints with
    cut: Optional[tuple] = None  # the part of the scan it is
    follows: FrozenSet[str] = frozenset()  # the hashes of the photos before it when it was taken off

    def prints(self, frame: SampleFrame) -> bool:
        """Whether its print is still that of this frame."""
        return self.config == frame.config and self.cut == asset_slice(frame.info)


class TargetsPage(QObject):
    photo_changed = pyqtSignal(int)
    arranged = pyqtSignal()  # a photo came, went or moved
    unreadable = pyqtSignal(str)  # the file name of one that could not be read or printed
    moved = pyqtSignal()  # a target or `without_auto`
    committed = pyqtSignal()  # a slider was let go
    replaced = pyqtSignal()  # targets that no slider of the page moved
    settling = pyqtSignal()  # before other values come, or it closes and keeps these: what a slider still holds is due

    def __init__(self, samples: TargetSamples, display: tuple) -> None:
        super().__init__()
        self.opened_at: Targets = {key: float(EXPOSURE_CONSTANTS[key]) for key in TUNABLE_TARGETS}
        self.values = dict(self.opened_at)
        self.without_auto = False
        self.display = display
        self._opened_with = list(samples.frames)
        self._names = {frame.info["hash"]: frame.name for frame in samples.frames}
        self.photos = [self._photo(frame, key) for key, frame in enumerate(samples.frames)]
        self._aside: Dict[str, SamplePhoto] = {}  # those taken off last, by hash, the oldest first
        self._samples = samples
        self._request = 0  # the newest one
        self._closed = False
        self._in_use = ""  # the target that moved last
        self._still_value = 0.0  # its value before that
        self._committed = dict(self.values)
        self._undo: List[Targets] = []
        self._redo: List[Targets] = []
        samples.printed.connect(self._on_printed)
        samples.failed.connect(self._on_failed)
        self._print()

    def _photo(self, frame: SampleFrame, key: int) -> SamplePhoto:
        file_hash = frame.info["hash"]
        stand_in = [] if frame.stand_in.isNull() else [frame.stand_in]
        # One that comes back has the name it had.
        name, file_name = self._names.get(file_hash, frame.name), str(frame.info.get("name") or "")
        config, cut = frame.config, asset_slice(frame.info)
        return SamplePhoto(name, file_name, file_hash, frame.auto, key, stand_in, shape=frame.shape, config=config, cut=cut)

    @property
    def moves_photos(self) -> bool:
        return any(photo.auto for photo in self.photos)

    @property
    def full(self) -> bool:
        return len(self.photos) >= MOST_PHOTOS

    def index_of(self, file_hash: str) -> int:
        """-1 for a frame that is not on the page."""
        return next((i for i, photo in enumerate(self.photos) if photo.file_hash == file_hash), -1)

    def add(self, frame: SampleFrame, at: int) -> None:
        """Show this frame before the photo at `at`."""
        self.photos.insert(at, self._bring(frame))
        self._compare_afresh()
        self.arranged.emit()

    def place_for(self, file_hash: str) -> int:
        """Where a photo goes that nobody gave a place: back to its old one, or to the end."""
        photo = self._aside.get(file_hash)
        return len(self.photos) if photo is None else self._old_place(photo)

    def _old_place(self, photo: SamplePhoto) -> int:
        return max((i + 1 for i, other in enumerate(self.photos) if other.file_hash in photo.follows), default=0)

    def _bring(self, frame: SampleFrame) -> SamplePhoto:
        photo = self._aside.pop(frame.info["hash"], None)
        if photo is not None and photo.prints(frame):
            self._samples.wake(photo.key)
            return photo
        if photo is not None:
            self._samples.drop(photo.key)
        return self._photo(frame, self._samples.add(frame))

    def _put_aside(self, i: int) -> None:
        photo = self.photos[i]
        before = {other.file_hash for other in self.photos[:i]}
        before.update(file_hash for file_hash, other in self._aside.items() if self._old_place(other) <= i)
        photo.follows = frozenset(before)
        del self.photos[i]
        self._aside[photo.file_hash] = photo
        self._samples.rest(photo.key)
        if len(self._aside) > _MOST_ASIDE:
            self._samples.drop(self._aside.pop(next(iter(self._aside))).key)

    def shift(self, i: int, at: int) -> None:
        """Move the photo at `i` so that it is the one at `at`."""
        if i != at:
            self.photos.insert(at, self.photos.pop(i))
            self.arranged.emit()

    def remove(self, i: int) -> None:
        """The last one stays."""
        if len(self.photos) > 1:
            self._put_aside(i)
            self.arranged.emit()

    @property
    def rearranged(self) -> bool:
        """The photos are not those it opened with, or not in their order."""
        opened_with = [frame.info["hash"] for frame in self._opened_with]  # none if no file could be read
        return bool(opened_with) and [photo.file_hash for photo in self.photos] != opened_with

    def reset_layout(self) -> None:
        if not self.rearranged:
            return
        there = {photo.file_hash: photo for photo in self.photos}
        opened_with = [there.pop(frame.info["hash"], None) or self._bring(frame) for frame in self._opened_with]
        for i in reversed(range(len(self.photos))):
            if self.photos[i].file_hash in there:
                self._put_aside(i)
        self.photos = opened_with
        self._compare_afresh()
        self.arranged.emit()

    @property
    def hashes(self) -> List[str]:
        """Every photo that is on the page or that Reset Layout brings back."""
        return list(dict.fromkeys([photo.file_hash for photo in self.photos] + [frame.info["hash"] for frame in self._opened_with]))

    def drop_gone(self, there: Collection[str], instead: Optional[SampleFrame]) -> None:
        """Take off the photos whose frames left the roll. `instead` comes when none is left."""
        self._opened_with = [frame for frame in self._opened_with if frame.info["hash"] in there]
        if not self._opened_with and instead is not None:
            self._opened_with = [instead]
        for photo in [photo for file_hash, photo in self._aside.items() if file_hash not in there]:
            self._samples.drop(self._aside.pop(photo.file_hash).key)
        gone = [photo for photo in self.photos if photo.file_hash not in there]
        if not gone:
            return
        self.photos = [photo for photo in self.photos if photo.file_hash in there]
        for photo in gone:
            self._samples.drop(photo.key)
        if not self.photos and instead is not None:
            self.photos = [self._bring(instead)]
        self._compare_afresh()
        self.arranged.emit()

    def follow(self, frame: SampleFrame) -> None:
        """This photo may have other edits than before, or another cut. Its picture stays until the new print."""
        file_hash = frame.info["hash"]
        self._opened_with = [frame if old.info["hash"] == file_hash else old for old in self._opened_with]
        i = self.index_of(file_hash)
        if i < 0 or self.photos[i].prints(frame):
            return
        photo = self.photos[i]
        self._samples.drop(photo.key)
        photo.key, photo.config, photo.auto = self._samples.add(frame), frame.config, frame.auto
        photo.request, photo.shape, photo.cut = 0, frame.shape, asset_slice(frame.info)
        self._compare_afresh()
        self.arranged.emit()

    def _compare_afresh(self) -> None:
        """A photo that was not there has nothing to compare with, so the next move is the first one for all."""
        self._in_use = ""
        self._clear_notes()

    @property
    def changed(self) -> bool:
        return not _same(self.values, self.opened_at)

    @property
    def at_defaults(self) -> bool:
        return _same(self.values, DEFAULT_TARGETS)

    def move(self, key: str, value: float) -> None:
        """A slider has moved."""
        if value == self.values[key]:
            return
        if key != self._in_use:
            self._in_use, self._still_value = key, self.values[key]
            for photo in self.photos:
                # A photo that still waits for its print has nothing to compare with.
                settled = photo.request == self._request and not self.without_auto
                photo.before = photo.levels[0] if settled else None
        self._set({**self.values, key: value})

    def commit(self) -> None:
        """The slider was let go: one step for `undo`."""
        if self.held:
            self._step(self.values)
            self.committed.emit()

    def _step(self, values: Targets) -> None:
        self._undo.append(self._committed)
        self._redo.clear()
        self._committed = dict(values)

    @property
    def held(self) -> bool:
        """A slider has moved and was not let go."""
        return self.values != self._committed

    @property
    def can_undo(self) -> bool:
        return bool(self._undo) or self.held

    @property
    def can_redo(self) -> bool:
        return bool(self._redo) and not self.held

    def undo(self) -> None:
        self.settling.emit()
        self.commit()
        if self._undo:
            self._redo.append(self._committed)
            self._replace(self._undo.pop())

    def redo(self) -> None:
        self.settling.emit()
        self.commit()
        if self._redo:
            self._undo.append(self._committed)
            self._replace(self._redo.pop())

    def restore_defaults(self) -> None:
        self.settling.emit()
        self.commit()
        if not self.at_defaults:
            self._step(DEFAULT_TARGETS)
        self._replace(dict(DEFAULT_TARGETS))

    def _replace(self, values: Targets) -> None:
        self._in_use = ""
        self._committed = dict(values)
        self._set(values)
        self.replaced.emit()

    def _set(self, values: Targets) -> None:
        if self._closed:
            return
        self.values = values
        apply_targets(values)
        self.without_auto = False  # it would hide what the target does
        self._print()
        self.moved.emit()

    def set_without_auto(self, on: bool) -> None:
        if on != self.without_auto:
            self.without_auto = on
            self._print()
            self.moved.emit()

    def set_display(self, display: tuple) -> None:
        if display != self.display:
            self.display = display
            self._in_use = ""  # the prints to compare with are in the old colors
            self._print()

    def close(self, keep: bool) -> None:
        """Stop the prints. Without *keep* the targets go back to those it opened with."""
        if keep:
            self.settling.emit()
        self._closed = True  # a number box still sends its value when its card goes
        self._samples.stop()
        if not keep and self.changed:
            apply_targets(self.opened_at)

    def _print(self) -> None:
        if self._closed:
            return
        self._request = self._samples.request(not self.without_auto, self.display)
        if self.without_auto or not self._moved():
            self._clear_notes()

    def _clear_notes(self) -> None:
        for i, photo in enumerate(self.photos):
            if photo.unchanged:
                photo.unchanged = False
                self.photo_changed.emit(i)

    def _moved(self) -> bool:
        return bool(self._in_use) and self.values[self._in_use] != self._still_value

    def _at_key(self, key: int) -> int:
        return next((i for i, photo in enumerate(self.photos) if photo.key == key), -1)

    def _on_printed(self, key: int, request: int, levels: list) -> None:
        i = self._at_key(key)
        photo = self.photos[i] if i >= 0 else next((photo for photo in self._aside.values() if photo.key == key), None)
        if photo is None:
            return
        photo.request, photo.levels = request, levels
        if i < 0:
            return  # it was under way when the photo was taken off
        if request == self._request:
            photo.unchanged = self._moved() and not self.without_auto and photo.before is not None and levels[0] == photo.before
        self.photo_changed.emit(i)

    def _on_failed(self, key: int) -> None:
        self._aside = {file_hash: photo for file_hash, photo in self._aside.items() if photo.key != key}
        i = self._at_key(key)
        if i >= 0:
            gone = self.photos.pop(i)
            self._opened_with = [frame for frame in self._opened_with if frame.info["hash"] != gone.file_hash]
            self.unreadable.emit(gone.file_name)
            self.arranged.emit()
