from dataclasses import replace

from negpy.domain.models import WorkspaceConfig
from negpy.features.process.models import ProcessMode
from negpy.infrastructure.storage.repository import StorageRepository

FLOORS, CEILS = (-1.9, -2.0, -2.1), (-1.0, -1.0, -1.0)


def test_only_color_negatives_the_plain_meter_measured_count(tmp_path):
    repo = StorageRepository(str(tmp_path / "edits.db"), str(tmp_path / "settings.db"))
    repo.initialize()
    base = WorkspaceConfig()
    measured = replace(base.process, local_floors=FLOORS, local_ceils=CEILS)
    for name, process in {
        "counts": measured,
        "never measured": base.process,
        "crosstalk": replace(measured, crosstalk_strength=0.5),
        "learned": replace(measured, auto_wb=True),
        "b&w": replace(measured, process_mode=ProcessMode.BW),
        "slide": replace(measured, process_mode=ProcessMode.E6),
    }.items():
        repo.save_file_settings(name, replace(base, process=process))

    assert repo.measured_color_bounds() == [(FLOORS, CEILS)]
