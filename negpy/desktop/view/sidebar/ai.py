"""The AI Recognition card: the switch that recognizes every frame, the button that
recognizes one frame, the eye that shows or hides the outlines, and what was found.
"""

from PyQt6.QtWidgets import QHBoxLayout

from negpy.kernel.system.i18n import tr

from negpy.desktop.view.sidebar.base import BaseSidebar
from negpy.desktop.view.styles.templates import ICON_BUTTON_WIDTH, hint_label

# Why the analysis could not run, as the panel says it.
_REASONS = {
    "runtime_missing": tr("The ONNX Runtime library is missing."),
    "model_missing": tr("The recognition model is missing."),
    "no_colors": tr("The frame has no color channels to analyze."),
}


class AiSidebar(BaseSidebar):
    """Recognizes frames, and shows what it found."""

    def _init_ui(self) -> None:
        self.enabled_action = self._labeled_toggle(
            "fa5s.robot",
            tr("Auto AI Recognition"),
            False,
            tr("Recognize every frame of the loaded roll in the background."),
        )
        self.analyze_action = self._labeled_action(
            "fa5s.search",
            tr("Manual AI Recognition"),
            tr("Recognize the frame on the canvas now."),
        )
        self.outline_action = self._small_toggle(
            "fa5s.eye",
            "",
            True,
            tr("Show or hide the outlines the analysis found."),
        )
        self.outline_action.setFixedWidth(ICON_BUTTON_WIDTH)
        row = QHBoxLayout()
        row.addWidget(self.analyze_action)
        row.addWidget(self.outline_action)
        self.subject_label = hint_label("")
        self.face_label = hint_label("")
        self.scene_label = hint_label("")
        self.status_label = hint_label("")
        self.layout.addWidget(self.enabled_action)
        self.layout.addLayout(row)
        self.layout.addWidget(self.subject_label)
        self.layout.addWidget(self.face_label)
        self.layout.addWidget(self.scene_label)
        self.layout.addWidget(self.status_label)

    def _connect_signals(self) -> None:
        self.enabled_action.toggled.connect(self._on_enabled_toggled)
        self.analyze_action.clicked.connect(self.controller.analyze_frame)
        self.outline_action.toggled.connect(self._on_outline_toggled)

    def _on_enabled_toggled(self, checked: bool) -> None:
        self.controller.set_ai_recognition(checked)

    def _on_outline_toggled(self, checked: bool) -> None:
        self.state.ai_outlines_visible = checked
        self.controller.image_updated.emit()

    def sync_ui(self) -> None:
        analysis = self.state.ai_analysis
        self.enabled_action.setChecked(self.state.ai_recognition_enabled)
        self.outline_action.setChecked(self.state.ai_outlines_visible)
        self.analyze_action.setEnabled(not self.state.ai_analysis_running)
        self.analyze_action.setText(tr("Recognizing…") if self.state.ai_analysis_running else tr("Manual AI Recognition"))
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
