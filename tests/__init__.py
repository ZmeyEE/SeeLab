import os

# The tests check Chinese messages, but the program now starts in English when nothing is set: pin the language (test_i18n changes it on purpose).
os.environ.setdefault("SEELAB_LANG", "zh")

# Modules that open a MainWindow without isolating the data folder used to write into the real settings.json (language, last folder, panel layout).
# Give every test run its own data folder by default; modules that need a special one still call _env.isolate_home themselves.
import tempfile  # noqa: E402

from . import _env  # noqa: E402

_env.isolate_home(tempfile.mkdtemp(prefix="seelab_tests_home_"))
