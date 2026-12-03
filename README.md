# FYP-2026-G5-Muhammad-Talha
## Real-Time Sign Language Recognition

Developed by Muhammad Talha.

A desktop app that recognises sign language hand signs from an ordinary webcam, turns them into text
and reads them aloud. You can also teach it your own hand and your own word signs, such as HELLO.
Clinics, special-needs schools and families can sign in, keep a profile for each patient (child or
adult) and follow their progress in a dashboard.

MediaPipe finds 21 points on your hand; a classifier turns the hand shape into a letter or word; a
smoother waits until you hold the sign steady before typing it.

## Download
**[⬇ Download for Windows](https://github.com/mtalha764/FYP-2026-G5-Real-Time-SLR/releases/latest/download/SignLanguage_Setup.exe)**. Run it, then open "Sign Language Recognition" from the desktop or Start menu.
If Windows says "Windows protected your PC", click **More info → Run anyway**. Needs Windows 10/11 (64-bit) and a webcam; works offline.

## Quick start (developers)
**Windows:** double-click `run_gui.bat` (the first run installs everything, about 2–5 minutes).
To try it without a webcam, double-click `run_demo.bat`.

**Any system:**
```bash
python -m venv .venv
.venv\Scripts\activate          # Windows   (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt
python gui_app.py               # webcam 0
python gui_app.py --demo        # simulated hand, no camera needed
python gui_app.py --source 1    # another camera, or --source myvideo.mp4
```
On first start the app downloads MediaPipe's hand model (about 8 MB) into `models/`.
Works on Windows, Linux and Apple-silicon Macs with Python 3.10 or newer.

## Install as a normal Windows program
End users don't need Python: give them **`SignLanguage_Setup.exe`**. They run it, then open
**Sign Language Recognition** from the desktop or Start menu. The camera starts by itself.

**Building the installer (developers, on Windows):**
1. Optional: install [Inno Setup 6](https://jrsoftware.org/isdl.php) to get a one-file installer.
2. Double-click `build_windows.bat`. It installs the packages, bundles the hand model so the app
   works offline, builds `dist\SignLanguage\SignLanguage.exe`, and, if Inno Setup is installed,
   `dist\SignLanguage_Setup.exe`.

When installed, the program keeps the user's samples, trained model and settings in
`%LOCALAPPDATA%\SignLanguageRecognition`, and saved sentences, screenshots and videos in
`Documents\Sign Language Recognition`.

## Accounts, patients and the dashboard
1. **First start:** the app asks you to create the **Admin** account. Save the recovery code it shows.
2. **Other people** press *Create an account* on the sign-in screen (Therapist/Doctor/Teacher or
   Parent/Guardian). The Admin verifies them in the **Users** tab before they can sign in.
3. **Patients don't log in.** Staff add them in **Dashboard → New patient** (consent is required; a
   child also needs a parent or guardian). A guardian account can be linked to a child.
4. Choose a patient in the toolbar and press **Start session**. Everything they sign in the Recognize
   tab and every Practice answer is saved to their history. Children get *child mode*: bigger letters,
   easy signs, stars, and a break reminder after 15 minutes.
5. The **Dashboard** shows an overview, the patient list, and for each patient: accuracy over time,
   a letter-by-letter chart, session history, notes, a **PDF report** and data export (CSV/JSON).

| Role | Can do |
|---|---|
| Admin | Everything, plus verify accounts, change roles, unlock, give temporary passwords, delete patients, audit log |
| Therapist / Doctor / Teacher | Add and edit patients, run sessions, notes, reports, export, train signs |
| Guardian | Run sessions and see progress for their own linked child only |

**Security:** passwords are stored only as salted scrypt hashes; 5 wrong passwords lock the account
for 5 minutes; a recovery code (shown once) resets a forgotten password offline; "Keep me signed in"
stores only a hashed token; the app signs out after 10 minutes without mouse, keyboard or hand
activity; every sign-in, change, export and deletion goes into the **Audit log**. No video or
pictures are ever stored, only sign names, scores, times and notes.

**Database:** SQLite, one file (`data/clinic.db`, or `%LOCALAPPDATA%\SignLanguageRecognition\data\clinic.db`
when installed), through SQLAlchemy. To use PostgreSQL instead, install a driver
(`pip install "psycopg[binary]"`) and set `SIGNLANG_DATABASE_URL=postgresql+psycopg://user:password@host/signlang`.
**Backups:** the app makes an automatic backup every day (the newest 7 are kept in `data/backups`).
The Admin can also use **Users → Back up database** (e.g. to a USB drive) and **Restore from backup**;
a restore first saves the current data, so it can be undone.

## Standard model (so users don't have to train)
1. Several people record signs in the **Train** tab (tick **Training tools** in the toolbar).
2. Each person renames their `data/samples.csv` after themselves and puts it in a `signers/` folder.
3. Run `python build_standard_model.py`. It saves `models/general_model.joblib` and prints how
   accurate the model is for people it has never seen.
4. Rebuild the installer: the standard model is included and selected automatically.

## Features
| Area | What it does |
|---|---|
| Toolbar | Camera / video file / demo, Start–Stop, Pause, Screenshot, Record video, Mirror, Swap L/R, show Points / Skeleton |
| **Recognize** tab | Current sign with confidence and "hold steady" bars, editable sentence, Space / Delete / Clear / Copy / Save .txt / Speak, hold-time and confidence sliders, automatic space when the hand leaves the camera, automatic speech of each finished word, choice of recogniser |
| **Practice** tab | Letter game: sign the letter shown, get a score and streak |
| **Train** tab | Record samples of *your* hand, add your own word signs, and train a neural network in seconds |
| **ASL Chart** tab | Alphabet reference image (`assets/asl_alphabet.png`) |

Shortcuts: F5 start/stop · Ctrl+P pause · Ctrl+S screenshot · Ctrl+R record · Ctrl+Q quit.
Files are saved to `output/screenshots`, `output/recordings` and `output/sentences`.

## How recognition works
1. **Hand tracking:** MediaPipe Hand Landmarker gives 21 points per hand in every frame.
2. **Shape measurement:** the app measures how far each finger is folded (from its joint angles),
   where the thumb is (out, beside the index finger, or across the palm), whether thumb and index
   touch, and the gap between index and middle fingertips.
3. **Built-in letters:** each supported letter is described as a template of those measurements;
   the closest template wins. Supported without training: A B C D E F I K L O R S U V W X Y.
4. **Your trained model:** for better accuracy, record your own samples. A 93-value feature
   vector (palm-relative positions, joint angles, fingertip distances, palm direction) feeds a
   scikit-learn neural network (MLP).
5. **Smoothing:** each sign's score fades over time and grows when it is seen; a sign is typed
   only after it has led for the chosen number of frames.

## Train your own signs
1. Start the camera and open **Train**.
2. Pick a letter, or type a new sign name (e.g. `HELLO`) and press **Add sign**.
3. Press **Record samples** and hold the sign while moving it slightly (closer, further, small tilts).
   150 samples take about 5 seconds.
4. Repeat for every sign (at least 20 samples each, at least 2 signs), then press **Train model**.
5. The app switches to your model automatically; the status bar shows its test accuracy.

Samples are kept in `data/samples.csv`, so you can add more signs later and retrain.
J, Z and other signs that need movement can't be recognised from a single frame.

## Files
```
gui_app.py         Desktop GUI (PySide6): tabs, video and training threads, demo mode, speech, sessions
dashboard.py       Sign-in screens, patient dashboard, charts, PDF reports, Users and Audit log pages
database.py        SQLite/SQLAlchemy tables, sign-up/login, validation, patients, sessions, statistics
sign_engine.py     Hand tracking, shape measurement, letter templates, trainable model, smoothing, sentence builder
run_gui.bat / run_demo.bat / run_gui.sh   One-click setup and start (developers)
build_windows.bat  Builds SignLanguage.exe and the installer
build_standard_model.py   Trains the standard model from many signers' recordings
packaging/         PyInstaller recipe and Inno Setup installer script
requirements.txt   Python packages
assets/            Reference chart
models/ data/ output/   Created automatically
```

## Built with
[MediaPipe](https://developers.google.com/mediapipe) (hand landmarks), OpenCV, scikit-learn,
PySide6 (Qt), SQLAlchemy and pyttsx3.

## License
MIT License, copyright Muhammad Talha (see `LICENSE`). The ASL chart image is from the Gérard Aflague
Collection and is not covered by this licence; replace it with an image you have rights to before
publishing the project publicly.
