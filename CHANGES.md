# SignLangAI: two-hand recognition (FYP committee enhancement)

The app now tracks **both hands**. One model recognises one-hand letters (A–Z) and two-hand word
signs (for example BOOK, MORE, HELP) together.

## How it works

1. MediaPipe now looks for up to 2 hands (`num_hands=2`).
2. The hands are put in order by where they are in the picture (left one first). MediaPipe's
   Left/Right label flickers, so it isn't used for this.
3. Each frame gives the model 194 numbers (feature version 3):

| Part | Numbers | What it describes |
|---|---|---|
| Hand A (the left one in the picture) | 93 | The same hand shape features as before |
| Hand B | 93 | The same features, or all zeros if only one hand is up |
| Hand present flags | 2 | Whether hand A and hand B are in view |
| Relation between the hands | 6 | Palm-centre offset (x, y, z), palm distance, closest fingertip touch, palm size ratio |

The relation values are divided by palm size, so they don't change with distance from the camera.
Mirror augmentation swaps the two hands, so a sign is still recognised when the other person
leads with the other hand.

## What changed in each file

- **sign_engine.py**
  - `HandTracker` now tracks 2 hands.
  - New helpers: `order_hands`, `pack_hands`, `pack_observations`, `pack_mediapipe_result`,
    `split_hands`, `hand_count`, `hand_relation`, `extract_two_hand_features` and
    `parse_sample_row`.
  - `SampleStore` saves one-hand rows (64 columns) or two-hand rows (127 columns) in the same
    file. Old files still load. The new `hand_counts()` reports how many samples of each sign
    use one or two hands.
  - `CustomClassifier` trains on the 194 features and reports `two_hand_signs`. Old models
    (version 2) still load and still recognise letters using the first hand. They are marked
    "train again for two-hand signs".
  - The rule templates (used when there is no model) read the first hand.
  - `synthesize_two_hands` makes simulated two-hand poses for tests and demos.
- **gui_app.py**
  - Draws both skeletons: the first hand in orange, the second in blue. One box goes around
    everything that is signing, labelled "Both hands".
  - The hand status shows "Left + Right".
  - Recording locks to the number of hands seen when recording starts. Frames with a different
    number of hands are skipped.
  - The Train table shows "(both hands)" next to two-hand signs. The training result lists
    the two-hand signs it learned.
  - The Train tab help explains how to record two-hand signs.
- **live_test.py** feeds both hands to the model and draws both.
- **import_dataset.py** reads both hands from images. It accepts CSV rows with one hand
  (64 columns) or two hands (127 columns).
- **check_model.py** tests images with one or both hands.
- **tests/test_two_hands.py** is new: 25 checks that run without a camera.

## How to use it

1. Install the requirements as before (nothing new is needed).
2. Open the app, start the camera, and go to the **Train** tab.
3. Add a sign such as `BOOK`, then press **Record samples** with **both hands** in view.
   Record letters with one hand only.
4. Press **Train model**. Models trained before this change still work, but recognise only
   one hand until you train again.
5. If you use the bundled standard model, run `python build_standard_model.py` again so it
   learns the two-hand signs.
6. Check everything with `python tests/test_two_hands.py`.

## Test results (simulated hands)

| Check | Result |
|---|---|
| Old 64-column sample file loads; mixed one- and two-hand file | Pass |
| 6 letters and 3 two-hand words, on new samples | 95–100% each |
| Letter B and two-hand BOOK (same hand shape) | Told apart, 100% |
| Mirrored two-hand signs | 100% |
| Old version 2 model | Loads and still recognises letters; marked to train again |
| Live video code with 0, 1 and 2 hands, hands given in either order | Pass |
| Full window run offscreen: Train table, training, result text | Pass |

These are simulated poses. Real accuracy depends on the samples recorded with the camera.

---

# SignLangAI: Urdu support

The app can now run in Urdu, type Urdu, speak Urdu, and learn signs with Urdu names.

## What's new

| Feature | Where | How it works |
|---|---|---|
| **Urdu interface** | 🌐 menu at the end of the top toolbar: English / اردو | Every menu, button, label and message is shown in Urdu, laid out right to left. The app restarts to switch. |
| **Urdu output text** | Recognize tab → **Output text: اردو** | Recognised signs type Urdu words in Urdu script, right to left, in a Nastaliq font if one is installed. PSL letters (ALIF, BAY …) join into words: ا + ب → اب. |
| **Your own Urdu meanings** | Train tab → **Urdu meaning** box → 💾 Save Urdu | Give any sign the Urdu text it should type. The table has a new **Urdu** column. |
| **Built-in Urdu word list** | `urdu.py` | About 200 entries: common words (HELLO → السلام علیکم, THANK YOU → شکریہ), romanised Urdu (SHUKRIYA, PANI, GHAR …) and the full Urdu alphabet. |
| **Urdu speech** | 🔊 Speak, and auto-speak | Uses an installed Windows Urdu voice if there is one. Otherwise it uses Microsoft's online Urdu neural voice (`pip install edge-tts`, needs internet). If neither is available, the status bar says what to install. |
| **Urdu sign names** | Train tab → new sign name | Names can be written in Urdu script, e.g. شکریہ or ب. The PSL dataset converter keeps Urdu-named signs too. |

## Files

- **New:** `urdu.py` (translations, Urdu words, Urdu speech) and `tests/test_urdu.py` (28 checks).
- **Changed:**
  - `sign_engine.py`: Urdu sign names, and Urdu mode in `SentenceBuilder`.
  - `gui_app.py`: language menus, Urdu meaning box, right-to-left Urdu text box, Urdu speech.
  - `download_psl_dataset.py`: keeps Urdu-named signs.
- **Settings and data:** settings are saved in `data/settings.json` (`language`, `output_language`, `urdu_voice`). Your Urdu meanings are saved in `data/meanings_ur.json`.

## Notes

- English mode is unchanged. All earlier tests still pass.
- The PDF progress report stays in English (it is a clinical document).
- Text the app builds at run time that has no translation yet stays in English. Add it to `UI` or `PATTERNS` in `urdu.py`.

---

# SignLangAI: PSL Chart tab

A new **PSL Chart** tab (next to **ASL Chart**) shows every Pakistan Sign Language sign the app knows.

- **Drawn from real data.** Each tile shows the most typical recorded hand shape for that sign: the recording closest to the average shape. The recordings come from the imported PSL dataset or from your own Train-tab recordings. No copyrighted chart is copied.
- **Urdu labels.** Each tile has the sign's Urdu letter or word, its name, and its sample count. The Urdu alphabet comes first, in Urdu order and laid out right to left, followed by PSL words. Two-hand signs are drawn with both hands (orange and blue, marked ✋✋).
- **Which signs appear.** Signs named `PSL ...` or written in Urdu are included. ASL letters are not.
- **Buttons:**
  - 🔄 Rebuild from samples: redraws the chart after new imports or recordings.
  - 🖼 Use my own chart image...: shows a chart picture you are allowed to use instead.
  - ↩ Use generated chart: goes back to the drawn chart.
  - 💾 Save chart as PNG...: saves the chart for your report or booklet.
- **Files:** new `psl_chart.py` and `tests/test_psl_chart.py`. `gui_app.py` adds the tab, and `urdu.py` adds the translations.

---

# Fixes: Urdu mode

- **Fixed: switching from Urdu back to English.** In Urdu mode every Yes/No question showed only an OK button, so "Restart now?" could never be answered Yes. The same bug also blocked the delete confirmations. Questions now show ہاں / نہیں (Yes / No) again.
- **Changing the interface language also changes the typed text** to the same language. Output text can still be changed separately.
- **New: Sign language: ASL + PSL / ASL / PSL** in the Recognize tab.
  - **PSL** recognises only PSL signs and switches the typed text to Urdu.
  - **ASL** recognises only ASL signs.
  - If the model has no signs for the choice (for example, PSL before the PSL dataset is imported and trained), the app says so instead of showing an ASL letter.
- **The big display shows the Urdu letter for PSL signs**, e.g. PSL BAY shows ب.
- `tests/test_urdu.py` now has 37 checks, including the Yes/No and ASL/PSL fixes.

---

# Import datasets inside the app

**Train tab → ⬇ Import dataset (PSL / ASL from Hugging Face)...** downloads a dataset and adds it to training, with no terminal needed.

## Datasets

- **Pakistan Sign Language (PSL):** `Bakhtyar12/Pakistani-Sign-Language`, MIT licence. One- and two-hand signs.
- **ASL fingerspelling letters:** `sid220/asl-now-fingerspelling`, MIT licence.
- **A dataset folder already on this PC:** detects PSL clips (.npy) or ASL samples (.json).

## How it works

- **Downloads keep going after limits.** If a download stops, the next run continues where it left off. If Hugging Face limits downloads (error 429), the app waits and retries by itself.
- **Hugging Face sign-in is optional.** Use 🔑 Sign in to Hugging Face... to get faster downloads with fewer limits. The token is saved by Hugging Face's own tools on this PC, not by SignLangAI.
- **Imports are kept separate.** Each dataset is saved in its own file (`data/imported/psl.csv`).
  - Your own recordings in `samples.csv` are never changed.
  - Importing the same dataset again replaces only its file.
  - **Already imported → 🗑 Remove** takes a dataset out again.
  - Training, the counts table and the PSL Chart read your recordings and imports together.
- **Sample cap.** "Most per sign" (default 300) stops one dataset from taking over.
- **Trains automatically** afterwards, if ticked, and the PSL Chart redraws itself.

## Fixed

Sign names in Urdu (e.g. `PSL گھر`) could crash saving on Windows, because the samples file wasn't opened as UTF-8. It now is.

## Files

- **New:** `dataset_import.py` and `tests/test_dataset_import.py` (16 checks).
- **Changed:**
  - `sign_engine.py`: SampleStore with imported files and UTF-8.
  - `download_psl_dataset.py` and `download_hf_dataset.py`: can be used from the app.
  - `gui_app.py`: the new button.
  - `urdu.py`: translations.
  - `import_dataset.py`: UTF-8.
  - `requirements.txt`: adds `huggingface_hub`.

---

# UI fixes

- **The Recognize, Practice and Train tabs scroll** instead of squeezing. On smaller or scaled screens (for example Windows at 125%), Settings no longer overlaps; a scroll bar appears.
- **PSL Chart buttons** are now a 2×2 grid with short labels that fit in English and Urdu: 🔄 Rebuild, 🖼 My image..., 💾 Save PNG..., ↩ Drawn chart. Hover over a button for the full description.
- **Train tab:** the import button is now **⬇ Import Data**, and its tooltip says what it does. In Urdu, "Record samples" also fits now.
- **The empty PSL Chart message** points to Import Data instead of the command-line scripts.
- **New automatic UI check** (`tests/test_ui_layout.py`): fails if any button text is cut off or any control is squashed on a 1280×680 window. A full check in English and Urdu at 125% scaling found 0 problems.
