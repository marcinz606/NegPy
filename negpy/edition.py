"""Edition switches for the B&W fork of NegPy.

This fork is a soft fork: the color negative and slide code from upstream NegPy stays in
the tree so upstream fixes keep merging cleanly, but the app is locked to B&W Negative and
the color-only controls are hidden. Every switch the fork adds lives here, so a merge
conflict with upstream stays small and the fork's changes are easy to find.

Read the switch through bw_only() at call time, never at import, so the test suite can
turn it off and keep checking the upstream color code the fork still carries.
"""

# Lock every frame, roll default, preset and saved edit to B&W Negative.
BW_ONLY = True


def bw_only() -> bool:
    return BW_ONLY


# The fork's name, and the folder its databases, presets and cache live in. A separate
# folder keeps the B&W lock from rewriting edits that an upstream NegPy install saved.
APP_NAME = "NegPy Silver Edition"
UPSTREAM_APP_NAME = "NegPy"

# Where the About box links and the updater looks for releases.
GITHUB_REPO = "nsolarz/negpy-silver-edition"
UPSTREAM_GITHUB_REPO = "marcinz606/NegPy"


def app_name() -> str:
    return APP_NAME if bw_only() else UPSTREAM_APP_NAME


def user_dir_name() -> str:
    return APP_NAME if bw_only() else UPSTREAM_APP_NAME


def github_repo() -> str:
    return GITHUB_REPO if bw_only() else UPSTREAM_GITHUB_REPO
