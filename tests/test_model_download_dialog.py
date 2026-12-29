from unittest.mock import MagicMock

import pytest

from negpy.desktop.view.widgets import model_download_dialog as dialog_module
from negpy.desktop.view.widgets.model_download_dialog import ClipDownloadDialog, OrientDownloadDialog, WhiteDownloadDialog


def test_the_download_progress_reads_in_megabytes(qapp):
    dlg = ClipDownloadDialog()

    dlg._on_progress(1_048_576, 150 * 1_048_576)

    assert dlg.bar.maximum() == 150 * 1_048_576
    assert "1 MB of 150 MB" in dlg.status.text()


def test_clicking_download_starts_a_worker_and_disables_the_button(qapp, monkeypatch):
    started = []
    monkeypatch.setattr(dialog_module.ModelDownloadWorker, "start", lambda self: started.append(self))

    dlg = ClipDownloadDialog()
    dlg.download_button.click()

    assert started
    assert not dlg.download_button.isEnabled()
    assert not dlg.bar.isHidden()


def test_a_completed_download_accepts_the_dialog(qapp):
    dlg = ClipDownloadDialog()
    accepted = []
    dlg.accept = lambda: accepted.append(True)

    dlg._on_ready()

    assert accepted == [True]


def test_a_failed_download_reports_the_message_and_re_enables_the_button(qapp):
    dlg = ClipDownloadDialog()
    dlg.download_button.setEnabled(False)
    dlg.bar.setVisible(True)

    dlg._on_failed("Download failed: connection reset")

    assert dlg.status.text() == "Download failed: connection reset"
    assert dlg.download_button.isEnabled()
    assert dlg.bar.isHidden()


def test_cancel_stops_a_running_worker_before_rejecting(qapp):
    dlg = ClipDownloadDialog()
    dlg._worker = MagicMock()
    dlg._worker.isRunning.return_value = True

    dlg.reject()

    dlg._worker.cancel.assert_called_once_with()


def test_reject_with_no_worker_started_does_not_raise(qapp):
    dlg = ClipDownloadDialog()
    dlg.reject()  # no worker yet -- Cancel before Download is clicked


@pytest.mark.parametrize(
    "asked, used, fetched, size", [(None, "full", "full", "43 MB"), (None, "lite", "lite", "10 MB"), ("lite", "full", "lite", "10 MB")]
)
def test_auto_orient_downloads_the_model_in_use_or_the_one_asked_for(qapp, monkeypatch, asked, used, fetched, size):
    started, downloaded = [], []
    monkeypatch.setattr(dialog_module.ModelDownloadWorker, "start", lambda self: started.append(self))
    monkeypatch.setattr(dialog_module, "download_orient_model", lambda model, **_kw: downloaded.append(model))
    monkeypatch.setattr(dialog_module.APP_CONFIG, "orient_model", used)

    dlg = OrientDownloadDialog(model=asked)
    assert size in dlg.subtitle.text()
    dlg.download_button.click()
    started[0].run()

    assert downloaded == [fetched]


def test_the_white_model_shows_its_license_before_the_download(qapp, monkeypatch):
    started = []
    monkeypatch.setattr(dialog_module.ModelDownloadWorker, "start", lambda self: started.append(self))

    dlg = WhiteDownloadDialog()

    assert "DINOv3 License" in dlg.license.toPlainText()
    assert not started
    dlg.download_button.click()
    assert started[0]._download is dialog_module.white_model.download_white_model
