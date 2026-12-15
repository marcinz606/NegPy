"""The AI Recognition card: the switch that recognizes the frame on the canvas, the eye
that shows or hides the outlines, what was found, and the region the meters read.
"""

from PyQt6.QtWidgets import QHBoxLayout

from negpy.kernel.system.i18n import tr

from negpy.desktop.view.sidebar.base import BaseSidebar
from negpy.desktop.view.styles.templates import ICON_BUTTON_WIDTH, hint_label, set_hint_kind, wrap_tooltip
from negpy.desktop.view.widgets.fold import group_fold
from negpy.desktop.view.widgets.sliders import CompactSlider, SliderGroup

# Why the analysis could not run, as the panel says it.
_REASONS = {
    "runtime_missing": tr("The ONNX Runtime library is missing."),
    "model_missing": tr("The recognition model is missing."),
    "no_colors": tr("The frame has no color channels to analyze."),
}


def _turn_label(quarter_turns: int) -> str:
    """Which way to turn, in the nearest direction.

    A turn of three quarters is 270° clockwise, which is 90° anticlockwise:
    saying "270°" makes the user do three times the work.
    """
    turns = quarter_turns % 4
    if turns == 0:
        return tr("no turn")
    if turns == 1:
        return tr("90° clockwise")
    if turns == 2:
        return tr("180°")
    return tr("90° anticlockwise")


class AiSidebar(BaseSidebar):
    """Recognizes frames, and shows what it found."""

    def block_signals(self, blocked: bool) -> None:
        """Hold the panel's own signals, so reading the settings back is not an edit."""
        for widget in (
            self.recognize_action,
            self.outline_action,
            self.metering_action,
            self.expand_slider,
            self.face_action,
            self.face_slider,
            self.upright_action,
        ):
            widget.blockSignals(blocked)

    def _init_ui(self) -> None:
        self.recognize_action = self._labeled_toggle(
            "fa5s.robot",
            tr("AI Recognition"),
            False,
            tr("Recognize this frame, on its own or with the album."),
        )
        self.outline_action = self._small_toggle(
            "fa5s.eye",
            "",
            True,
            tr("Show or hide the outlines the analysis found."),
        )
        self.outline_action.setFixedWidth(ICON_BUTTON_WIDTH)
        row = QHBoxLayout()
        row.addWidget(self.outline_action)
        self.upright_action = self._labeled_action(
            "fa5s.sitemap",
            tr("Auto Upright"),
            tr("Turn this frame the way the AI found it. Click again to turn it back."),
        )
        row.addWidget(self.upright_action)
        row.addStretch(1)
        self.metering_action = self._labeled_toggle(
            "fa5s.magic",
            tr("AI Metering Region"),
            False,
            tr("Measure the area around the subject the AI found, instead of the whole picture."),
        )
        self.expand_slider = CompactSlider(
            tr("Metering Region Spread"),
            0.0,
            50.0,
            3.0,
            value=3.0,
            step=1.0,
            precision=0,
            unit="%",
        )
        self.expand_slider.setToolTip(wrap_tooltip(tr("How far the metering region reaches out from the subject")))
        # The spread folds under the switch that owns it.
        self.expand_row, self.expand_fold = group_fold("ai_metering_expand", tr("Metering Region Spread"), self.expand_slider)
        self.face_action = self._labeled_toggle(
            "fa5s.user",
            tr("Face Priority"),
            False,
            tr("Let the faces the AI found weigh in on the reading, beside the region the meters read."),
        )
        self.face_slider = CompactSlider(
            tr("Face Weight"),
            0.0,
            100.0,
            50.0,
            value=50.0,
            step=1.0,
            precision=0,
            unit="%",
        )
        self.face_slider.setToolTip(wrap_tooltip(tr("How much of the reading the faces hold")))
        self.face_hint = hint_label("")
        self.metering_hint = hint_label("")
        self.subject_label = hint_label("")
        self.face_label = hint_label("")
        self.scene_label = hint_label("")
        self.status_label = hint_label("")
        self.layout.addWidget(self.recognize_action)
        self.layout.addLayout(row)
        self.layout.addWidget(self.metering_action)
        # The hint and the spread belong to the switch above them, so a rail ties the
        # three together and the user reads them as one answer.
        self.layout.addWidget(SliderGroup(self.metering_hint, self.expand_row, self.expand_fold))
        self.layout.addWidget(self.face_action)
        # The weight and the hint belong to the switch above them, so a rail ties them to it.
        self.layout.addWidget(SliderGroup(self.face_hint, self.face_slider))
        self.layout.addWidget(self.subject_label)
        self.layout.addWidget(self.face_label)
        self.layout.addWidget(self.scene_label)
        self.layout.addWidget(self.status_label)

    def _connect_signals(self) -> None:
        # The answer lands off the GUI thread, so the card reads it when the controller says it is there.
        self.controller.ai_panel_sync_requested.connect(self.sync_ui)
        self.recognize_action.toggled.connect(self._on_recognize_toggled)
        self.outline_action.toggled.connect(self._on_outline_toggled)
        self.upright_action.clicked.connect(self._on_upright_clicked)
        self.metering_action.toggled.connect(self._on_metering_toggled)
        self.expand_slider.valueChanged.connect(lambda v: self._on_expand_changed(v, persist=False))
        self.expand_slider.valueCommitted.connect(lambda v: self._on_expand_changed(v, persist=True))
        self.face_action.toggled.connect(self._on_face_toggled)
        self.face_slider.valueChanged.connect(lambda v: self._on_face_weight_changed(v, persist=False))
        self.face_slider.valueCommitted.connect(lambda v: self._on_face_weight_changed(v, persist=True))

    def _on_recognize_toggled(self, checked: bool) -> None:
        """This frame is recognized on its own, or it follows the album again."""
        self.controller.set_frame_ai_recognition(checked)

    def _on_outline_toggled(self, checked: bool) -> None:
        self.state.ai_outlines_visible = checked
        self.controller.image_updated.emit()

    def _on_upright_clicked(self) -> None:
        """Turn the frame the way the AI found it, or put it back where it was."""
        self.controller.auto_upright_frame()

    def _on_metering_toggled(self, checked: bool) -> None:
        """The metering region reads the subject instead of the whole picture."""
        self.controller.set_roll_default(
            "ai",
            persist=True,
            readback_metrics=True,
            ai_metering_region=bool(checked),
        )
        self.controller.refresh_ai_metering_mask()
        self.sync_ui()

    def _on_expand_changed(self, value: float, persist: bool) -> None:
        """The region grows past the subject by this share of the picture's short edge."""
        self.controller.set_roll_default(
            "ai",
            persist=persist,
            readback_metrics=persist,
            ai_metering_expand=float(value),
        )
        self.controller.refresh_ai_metering_mask()
        self.sync_ui()

    def _on_face_toggled(self, checked: bool) -> None:
        """The faces weigh in on the reading beside the region the meters read."""
        self.controller.set_roll_default(
            "ai",
            persist=True,
            readback_metrics=True,
            ai_face_priority=bool(checked),
        )
        self.controller.refresh_ai_metering_mask()
        self.sync_ui()

    def _on_face_weight_changed(self, value: float, persist: bool) -> None:
        """The faces hold this share of the reading; the region keeps the rest."""
        self.controller.set_roll_default(
            "ai",
            persist=persist,
            readback_metrics=persist,
            ai_face_weight=float(value),
        )
        self.controller.refresh_ai_metering_mask()
        self.sync_ui()

    def sync_ui(self) -> None:
        analysis = self.state.ai_analysis
        # The panel reads the settings, so setting them back must not read as an edit.
        self.block_signals(True)
        try:
            self.recognize_action.setChecked(self.controller.frame_ai_recognition())
            self.outline_action.setChecked(self.state.ai_outlines_visible)
            proc = self.state.config.process
            self.metering_action.setChecked(proc.ai_metering_region)
            self.expand_slider.setValue(proc.ai_metering_expand)
            self.expand_slider.setEnabled(proc.ai_metering_region)
            self.face_action.setChecked(proc.ai_face_priority)
            self.face_slider.setValue(proc.ai_face_weight)
            self.face_slider.setEnabled(proc.ai_face_priority)
            self._sync_metering_hint(proc, analysis)
            self._sync_face_hint(proc, analysis)
            self.recognize_action.setEnabled(not self.state.ai_analysis_running)
            self.recognize_action.setText(tr("Recognizing…") if self.state.ai_analysis_running else tr("AI Recognition"))
            self._sync_upright(analysis)
        finally:
            self.block_signals(False)
        if analysis is None:
            self.subject_label.setText("")
            self.face_label.setText("")
            self.scene_label.setText("")
            self.status_label.setText("")
            return
        if analysis.reason:
            self.subject_label.setText("")
            self.face_label.setText("")
            self.scene_label.setText("")
            self.status_label.setText(_REASONS.get(analysis.reason, analysis.reason))
            return
        from negpy.services.ai.analysis import subject_label as label_of

        self.subject_label.setText(tr("Subject: {value}", value=label_of(analysis.subject)))
        self.face_label.setText(self._face_text(analysis.faces))
        scenes = [label.label for label in analysis.scene.labels if label.is_known]
        if scenes:
            self.scene_label.setText(tr("Scene: {value}", value=", ".join(scenes)))
            self.status_label.setText("")
        else:
            self.scene_label.setText(tr("Scene: unknown"))
            self.status_label.setText(self._scene_problem())

    def _sync_upright(self, analysis) -> None:
        """What the Auto Upright button can do right now, as the panel says it."""
        from negpy.features.geometry.auto_upright import can_revert
        from negpy.services.ai.orientation import MINIMUM_CONFIDENCE

        geometry = self.state.config.geometry
        orientation = getattr(analysis, "orientation", None) if analysis is not None else None
        if orientation is None:
            self.upright_action.setEnabled(False)
            self.upright_action.setToolTip(wrap_tooltip(tr("This frame has no AI direction yet.")))
            return
        if not orientation.is_reliable:
            self.upright_action.setEnabled(False)
            self.upright_action.setToolTip(
                wrap_tooltip(
                    tr(
                        "The AI is not sure which way is up (confidence {value}%, needs {needed}%).",
                        value=int(round(orientation.confidence * 100)),
                        needed=int(MINIMUM_CONFIDENCE * 100),
                    )
                )
            )
            return
        self.upright_action.setEnabled(True)
        if can_revert(geometry):
            self.upright_action.setToolTip(wrap_tooltip(tr("The frame is back where it was. Click to turn it upright again.")))
            return
        if orientation.quarter_turns % 4 == 0:
            self.upright_action.setToolTip(wrap_tooltip(tr("The direction the AI found is already the way up.")))
            return
        self.upright_action.setToolTip(
            wrap_tooltip(
                tr(
                    "The AI found: {direction} to stand upright (confidence {value}%).",
                    direction=_turn_label(orientation.quarter_turns),
                    value=int(round(orientation.confidence * 100)),
                )
            )
        )

    def _face_text(self, faces: list) -> str:
        """The faces of the frame, with how sure the model is and the way each one points."""
        if not faces:
            return tr("Face: none found")
        parts = [f"{face.confidence:.0%}{self._facing_text(face.facing)}" for face in faces]
        return tr("Face: {value}", value=", ".join(parts))

    def _facing_text(self, facing: str) -> str:
        """Which way a face points, as the panel shows it. Empty when the model cannot tell."""
        if facing == "front":
            return f" · {tr('Facing front')}"
        if facing == "profile_left":
            return f" · {tr('Facing left')}"
        if facing == "profile_right":
            return f" · {tr('Facing right')}"
        return ""

    def _scene_problem(self) -> str:
        """Why the scene is unknown, or an empty string when it is known."""
        from negpy.services.assets.semantic_model import clip_model_ready

        if not clip_model_ready():
            return tr("Download the CLIP model in Preferences to recognize the scene.")
        return ""

    def _sync_metering_hint(self, proc, analysis) -> None:
        """What the metering region does right now, as the panel says it."""
        if not proc.ai_metering_region:
            self.metering_hint.setText(tr("Off: the whole picture is measured."))
            set_hint_kind(self.metering_hint, "muted")
            return
        if self.state.ai_metering_mask is None:
            self.metering_hint.setText(tr("Not found: the whole picture is measured."))
            set_hint_kind(self.metering_hint, "warning")
            return
        self.metering_hint.setText(tr("The area around the subject is measured."))
        set_hint_kind(self.metering_hint, "success")

    def _sync_face_hint(self, proc, analysis) -> None:
        """What the faces do to the reading right now, as the panel says it."""
        if not proc.ai_face_priority:
            self.face_hint.setText(tr("Off: the region alone is measured."))
            set_hint_kind(self.face_hint, "muted")
            return
        if analysis is None or analysis.reason or not analysis.faces:
            self.face_hint.setText(tr("No face found: the region alone is measured."))
            set_hint_kind(self.face_hint, "warning")
            return
        self.face_hint.setText(tr("The faces hold {value}% of the reading.", value=int(round(proc.ai_face_weight))))
        set_hint_kind(self.face_hint, "success")
