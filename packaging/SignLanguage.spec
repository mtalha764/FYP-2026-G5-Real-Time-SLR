# PyInstaller recipe: turns the app into SignLanguage.exe (a folder with everything inside).
# Run from the project folder with:  pyinstaller packaging\SignLanguage.spec --noconfirm
import os
from PyInstaller.utils.hooks import collect_data_files, collect_dynamic_libs, collect_submodules

ROOT = os.path.abspath(os.path.join(SPECPATH, ".."))

datas = collect_data_files("mediapipe")
binaries = collect_dynamic_libs("mediapipe")   # libmediapipe.dll: the hand tracker itself
datas.append((os.path.join(ROOT, "assets"), "assets"))
for name in ("hand_landmarker.task", "general_model.joblib"):   # shipped models, if present
    path = os.path.join(ROOT, "models", name)
    if os.path.exists(path):
        datas.append((path, "models"))

hiddenimports = (collect_submodules("pyttsx3") + collect_submodules("mediapipe.tasks.python")
                 + ["mediapipe.tasks.c"]
                 + ["sklearn.neural_network", "sklearn.preprocessing", "sklearn.pipeline",
                    "sklearn.utils._typedefs", "sklearn.utils._heap", "sklearn.utils._sorting",
                    "sklearn.utils._vector_sentinel"]
                 + collect_submodules("sqlalchemy.dialects.sqlite") + ["sqlalchemy.sql.default_comparator"])

a = Analysis(
    [os.path.join(ROOT, "gui_app.py")],
    pathex=[ROOT],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    excludes=["tkinter", "PyQt5", "PyQt6", "IPython", "jupyter"],
    noarchive=False,
)
pyz = PYZ(a.pure)
exe = EXE(
    pyz, a.scripts, [],
    exclude_binaries=True,
    name="SignLanguage",
    console=False,                       # no black command window
    icon=os.path.join(ROOT, "assets", "app.ico"),
)
coll = COLLECT(exe, a.binaries, a.datas, name="SignLanguage")
