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
