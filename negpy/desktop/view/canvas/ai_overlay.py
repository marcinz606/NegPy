"""The AI analysis drawn on the canvas: the outline of every subject, with its name.

The outlines come from the segmentation in the AI Recognition card. They are drawn
over the picture in the canvas' own coordinate space, so they follow the frame when
the crop or the zoom changes.
"""

from typing import Callable, Optional, Sequence

from PyQt6.QtCore import QPointF, QRectF, Qt
from PyQt6.QtGui import QColor, QPainter, QPainterPath, QPen

from negpy.desktop.view.styles.theme import THEME
from negpy.desktop.view.styles.templates import with_alpha

# The width of the outline of the subject, and of the other detections, in screen
# pixels. The subject is the thicker one: the marks differ by weight, so they
# read apart without relying on hue.
_SUBJECT_WIDTH = 2.5
_OTHER_WIDTH = 1.0

# The colour of the outlines. A mark on the photo is `mark_photo` white.
_SUBJECT_COLOR = THEME.mark_photo
_OTHER_COLOR = THEME.text_hint

# The dark edge under the subject's outline, so it reads on a bright picture too.
_SUBJECT_EDGE = THEME.mark_shadow

# The width of a face's box in screen pixels, and its colour. A face is a box where a
# subject is an outline, so the two marks read apart by shape as well as by weight.
_FACE_WIDTH = 1.5
_FACE_COLOR = THEME.mark_photo


def _path_of(points: Sequence[QPointF]) -> Optional[QPainterPath]:
    """The outline of one ring as a path, or None when it has too few points."""
    if len(points) < 3:
        return None
    path = QPainterPath()
    path.moveTo(points[0])
    for point in points[1:]:
        path.lineTo(point)
    path.closeSubpath()
    return path


def draw_subjects(
    painter: QPainter,
    objects: Sequence,
    to_screen: Callable[[float, float], QPointF],
) -> None:
    """Draws the outline of every detection over the picture.

    `to_screen` maps a normalized point to a screen point. The outlines arrive in
    the analyzed picture's pixels, so each one is normalized by the size of the
    picture it was found in.
    """
    for obj in objects:
        width, height = obj.frame_size
        if width <= 0 or height <= 0:
            continue
        outer = obj.outer
        if outer is None or len(outer) < 3:
            continue
        path = _path_of([to_screen(float(x) / width, float(y) / height) for x, y in outer])
        if path is None:
            continue
        # The holes are cut out of the outline, so a ring reads as a ring.
        for hole in obj.holes:
            if hole is None or len(hole) < 3:
                continue
            hole_path = _path_of([to_screen(float(x) / width, float(y) / height) for x, y in hole])
            if hole_path is not None:
                path.setFillRule(Qt.FillRule.OddEvenFill)
                path.addPath(hole_path)
        is_subject = obj.is_subject
        if is_subject:
            # The dark edge first, the white line over it.
            painter.setPen(QPen(QColor(with_alpha(_SUBJECT_EDGE, 170)), _SUBJECT_WIDTH + 1.5))
            painter.drawPath(path)
            painter.setPen(QPen(QColor(_SUBJECT_COLOR), _SUBJECT_WIDTH))
        else:
            painter.setPen(QPen(QColor(_OTHER_COLOR), _OTHER_WIDTH))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawPath(path)
        _draw_label(painter, obj, path, to_screen)


def draw_faces(
    painter: QPainter,
    faces: Sequence,
    to_screen: Callable[[float, float], QPointF],
) -> None:
    """Draws a box around every face the analysis found, with how sure it is.

    The boxes arrive in the analyzed picture's pixels, so each one is normalized by
    the size of the picture it was found in.
    """
    for face in faces:
        width, height = face.frame_size
        if width <= 0 or height <= 0:
            continue
        left, top, box_width, box_height = face.bounds
        top_left = to_screen(left / width, top / height)
        bottom_right = to_screen((left + box_width) / width, (top + box_height) / height)
        box = QRectF(top_left, bottom_right).normalized()
        if box.isEmpty():
            continue
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.setPen(QPen(QColor(with_alpha(_SUBJECT_EDGE, 170)), _FACE_WIDTH + 1.5))
        painter.drawRect(box)
        painter.setPen(QPen(QColor(_FACE_COLOR), _FACE_WIDTH))
        painter.drawRect(box)
        _draw_text(painter, box.topLeft(), f"{face.confidence:.0%}")


def _draw_label(
    painter: QPainter,
    obj,
    path: QPainterPath,
    to_screen: Callable[[float, float], QPointF],
) -> None:
    """The class name and the confidence, next to the outline."""
    from negpy.services.ai.subject import display_label

    width, height = obj.frame_size
    if width <= 0 or height <= 0:
        return
    anchor = to_screen(float(obj.bounds[0]) / width, float(obj.bounds[1]) / height)
    _draw_text(painter, anchor, f"{display_label(obj.class_name)} {obj.confidence:.0%}")


def _draw_text(painter: QPainter, anchor: QPointF, text: str) -> None:
    """The text on a dark plate, so it reads on a bright picture too."""
    # A plate under the text, so the name reads on a bright picture too.
    painter.setPen(Qt.PenStyle.NoPen)
    painter.setBrush(QColor(with_alpha(_SUBJECT_EDGE, 170)))
    metrics = painter.fontMetrics()
    box = metrics.boundingRect(text).adjusted(-3, -1, 3, 1)
    painter.fillRect(
        QRectF(anchor.x() + box.x(), anchor.y() - 4.0 + box.y(), box.width(), box.height()),
        QColor(with_alpha(_SUBJECT_EDGE, 170)),
    )
    # The text is drawn with the pen's colour, so the plate's brush must not fill it.
    painter.setBrush(Qt.BrushStyle.NoBrush)
    painter.setPen(QPen(QColor(THEME.mark_photo), 1.0))
    painter.drawText(QPointF(anchor.x(), anchor.y() - 4.0), text)
