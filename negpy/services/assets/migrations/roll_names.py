"""One-time rename of folder rolls NegPy named from a nested import source. Each takes the
name the outermost source whose walk reaches its folder gives it, so one disk tree is one
Library tree; a name the user typed stays, and the Library's collapsed rows follow. Best-effort
and idempotent: guarded by a done flag, and it never raises into app startup.
"""

from negpy.kernel.system.logging import get_logger
from negpy.services.assets import rolls

logger = get_logger(__name__)

_DONE_FLAG = "roll_names_outermost_v1"


def migrate_roll_names(repo) -> None:
    if repo.get_global_setting(_DONE_FLAG):
        return
    try:
        renamed = rolls.rename_auto_named_rolls(repo)
        if renamed:
            logger.info("Renamed %d folder rolls after their outermost import source", renamed)
        repo.save_global_setting(_DONE_FLAG, True)
    except Exception:
        logger.exception("Roll name migration failed; it runs again at the next start")
