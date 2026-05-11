# Animatronic Cat Integration

This project now supports an animatronic cat controlled by an Arduino Uno over USB serial. The chatbot model, category detection, response selection, TTS, temporary-response audio analysis, eye animation timing, and mouth timing all stay in Python on the laptop. The Arduino only receives target angles and drives servos.

## Current Chatbot Flow

The existing model flow is preserved:

1. `HybridChatbotModel.predict()` classifies the input category.
2. The response selector chooses the final `response_id` and response text.
3. The command script prints the same category, confidence, response id, response, and confidence.
4. Animatronic scripts pass the final response and category to `AnimatronicCatController`.

`main.py` is intentionally clean. It only dispatches to scripts:

- `python main.py train`
- `python main.py evaluate`
- `python main.py predict --text "hello there"`
- `python main.py chat`
- `python main.py animatronic-predict --text "hello there"`
- `python main.py animatronic-chat`
- `python main.py animatronic-demo`
- `python main.py serial-ports`
- `python chat_cat.py`

## Files Added

- `src/animatronics/servo_interface.py`: shared servo names, calibration, clamping, and backend interface.
- `src/animatronics/mock_servo_controller.py`: mock backend that prints servo commands without hardware.
- `src/animatronics/arduino_serial_controller.py`: USB serial backend for the Arduino Uno.
- `src/animatronics/eye_animations.py`: category-to-eye-animation library with per-category rotation.
- `src/animatronics/mouth_sync.py`: audio amplitude to mouth angle conversion with smoothing, deadband, rate limiting, and max step protection.
- `src/animatronics/live_tts_adapter.py`: pyttsx3 temporary-response audio generation, analysis, playback, optional live audio monitoring, and simulated demo audio.
- `src/animatronics/orchestrator.py`: runs one authored eye animation and mouth sync separately while speech is active.
- `src/animatronics/controller.py`: high-level animatronic wrapper used by command scripts.
- `src/chatbot_runtime.py`: shared model, evaluation, prediction, and existing TTS helpers.
- `scripts/*.py`: command scripts that `main.py` dispatches to.
- `demo_animatronic.py`: mock-only full orchestration demo.
- `arduino/animatronic_cat_controller/animatronic_cat_controller.ino`: Arduino Uno servo receiver sketch.

## Config Values

Animatronic settings live in `config.py`:

- `ANIMATRONICS_MOCK`: `True` uses the mock backend, `False` targets Arduino by default.
- `ANIMATRONICS_SERIAL_PORT`: Arduino port, for example `COM3`.
- `ANIMATRONICS_BAUD_RATE`: defaults to `115200`.
- `ANIMATRONICS_PRINT_COMMANDS`: prints mock or serial commands for debugging.
- `SERVO_CALIBRATION`: per-servo `min`, `max`, `neutral`, and `invert`.
- `MOUTH_SYNC`: smoothing, update interval, amplitude floor/ceiling, deadband, and max step settings.
- `LIVE_TTS`: pyttsx3 voice settings, temporary audio analysis settings, and optional live audio input/loopback device settings.

Tune servo limits with the mechanism disconnected first. Python clamps angles before sending them, and the Arduino sketch clamps them again.

For the current mouth linkage, `70` is closed and `0` is open. The mouth sync code maps louder audio downward toward `0` and silence back upward toward the neutral closed angle.

## Mock Mode

Mock mode does not need an Arduino, does not need stored audio, and does not create audio files.

Run a direct demo:

```bash
python main.py animatronic-demo --category greeting --text "Hello there. You may approach."
```

Run the real chatbot model with simulated in-memory speech amplitude:

```bash
python main.py animatronic-predict --text "hello there" --simulate-tts
```

Example log shape:

```text
Prediction
----------
Input text: hello there
Category: greeting
Response ID: 2
Response: Hello there. You may approach, but only because I am feeling generous.
[animatronics] category=greeting
[animatronics] eye_animation=friendly_blink_glance
[mouth-sync] amp=0.1280 normalized=0.685 smooth=0.322 angle=29.0
[mock-servo] MOUTH:29
```

## Real Arduino Mode

1. Install dependencies:

```bash
pip install -r requirements.txt
```

2. Open `arduino/animatronic_cat_controller/animatronic_cat_controller.ino` in the Arduino IDE.
3. Confirm the servo pins match your wiring:
   - eye horizontal: pin 3
   - left eyelid: pin 5
   - right eyelid: pin 6
   - mouth: pin 9
4. Upload the sketch to the Arduino Uno.
5. Set `ANIMATRONICS_SERIAL_PORT` in `config.py`, for example `COM3`.
6. Confirm Python can see the Arduino:

```bash
python main.py serial-ports
```

7. Run:

```bash
python main.py animatronic-predict --text "hello there" --arduino
python main.py animatronic-chat --arduino
```

You can override the configured port without editing `config.py`:

```bash
python main.py animatronic-predict --text "hello there" --arduino --port COM4
```

If Windows reports `Access is denied`, close Arduino IDE Serial Monitor, Arduino IDE Serial Plotter, and any other program using that COM port. If it still stays locked, unplug/replug the Arduino and retry `python main.py serial-ports`.

For everyday interactive hardware chat, use:

```bash
python main.py animatronic-chat
```

That starts `animatronic-chat --arduino` with the project defaults. After it starts, just type your message at `You:` and press Enter. Type `quit` to stop.

## Temporary Response Audio Mouth Sync

The default real mouth sync path now generates a fresh temporary WAV for each response. That response-specific file is analyzed, played once, and deleted immediately. It is not stored as a reusable asset and is never used for future responses.

Default flow:

1. pyttsx3 generates the selected response into a temporary WAV.
2. Python reads that exact WAV and computes RMS amplitude frames.
3. A mouth schedule starts from those frames.
4. Audio playback and the mouth schedule start together by default.
5. The temporary WAV is deleted in a `finally` block after playback finishes or fails.

This means each chatbot response independently generates its own speech audio. No clips are prepared ahead of time, and no previous response audio is reused.

For each analyzed audio frame:

1. RMS amplitude is computed from the temporary response audio.
2. Amplitude is normalized between `amplitude_floor` and `amplitude_ceiling`.
3. Attack/release smoothing reduces jitter.
4. Deadband avoids tiny servo movements.
5. Update interval limits command rate.
6. Max angle step prevents sudden MG90S jumps.
7. Final angle is clamped to configured mouth limits.

Silence naturally trends back toward the neutral/closed mouth angle through the release smoothing.

If the mouth visibly lags the speech, tune these first in `config.py`:

- Increase `LIVE_TTS["speech_start_delay_seconds"]` to give the servo more lead time. Start around `0.10` to `0.20`.
- Lower `LIVE_TTS["block_size"]` for finer amplitude frames.
- Lower `MOUTH_SYNC["update_interval_seconds"]` to allow more frequent mouth updates.
- Raise `MOUTH_SYNC["attack_factor"]` so the mouth opens faster on syllable peaks.
- Raise `MOUTH_SYNC["max_angle_step"]` if the servo is still physically safe but too slow.

You can override the speech delay from the command line:

```bash
python main.py animatronic-predict --text "hello there" --arduino --speech-delay 0.15
```

If the mouth comes in too early, leave `--speech-delay` off and add a small mouth delay:

```bash
python main.py animatronic-predict --text "hello there" --arduino --mouth-delay 0.08
```

Use only one direction at a time while tuning: `--speech-delay` makes mouth motion earlier relative to audio, while `--mouth-delay` makes mouth motion later relative to audio.

The current default mouth delay is `0.0` second in `LIVE_TTS["mouth_start_delay_seconds"]`, matching the latest hardware tuning.

## Eye Animation Rotation

`src/animatronics/eye_animations.py` contains two editable animations for each current category:

- `affection`: `soft_loving_look`, `playful_affection_wink`
- `confusion`: `uneven_confused_look`, `double_check_look`
- `demo`: `presenter_sweep`, `focused_demonstration`
- `excitement`: `big_bright_sweep`, `excited_quick_glances`
- `farewell`: `gentle_goodbye_blink`, `small_parting_glance`
- `greeting`: `friendly_hello`, `playful_greeting_wink`
- `other`: `neutral_idle_blink`, `mild_attention_shift`
- `question`: `curious_side_look`, `ask_and_wait`
- `reactions`: `quick_reactive_widen`, `skeptical_side_eye`
- `sharing`: `calm_storytelling_look`, `reflective_sharing_glance`

`EyeAnimationLibrary` remembers the next animation index per category during runtime, so repeated responses in the same category rotate through the available animations. The structure supports adding more than two animations later.

Paired eyelid actions use the `both_lids()` helper so both lids receive the same visual pose in the same animation frame with the same timing. Left and right servo degree values differ only where the mirrored mechanics require different raw angles for the same visible eyelid pose. Asymmetrical lid movement is used only in animations that explicitly call for a wink, side-eye, squeeze, or uneven squint.

Eye animations play once per response. They are not looped and they are not stretched at runtime. The authored sequences are intentionally a few seconds long based on generated response lengths observed during testing, and the next chatbot response does not begin until the selected eye animation has finished. If the spoken audio ends first, the mouth closes while the eye animation completes its natural ending.

Current expression-style audit:

- `both_eye_squint`: 2 animations
- `one_eye_squint`: 3 animations
- `wink`: 2 animations
- synchronized blink: 20 animations

One-eye squint is intentionally uncommon and limited to `confusion.uneven_confused_look`, `question.curious_side_look`, and `reactions.skeptical_side_eye`. Winks are only used in `affection.playful_affection_wink` and `greeting.playful_greeting_wink`.

Every authored animation currently includes at least one synchronized blink. Blink timing varies by animation, with the first blink currently appearing between about `0.56s` and `1.40s` into the sequence.

## Serial Protocol

Baud rate: `115200`

Python sends one human-readable command per line:

```text
EYE_H:90
LID_L:120
LID_R:60
MOUTH:40
```

Valid names:

- `EYE_H`
- `LID_L`
- `LID_R`
- `MOUTH`

The Arduino ignores malformed lines and lines longer than 32 characters. It clamps every received angle before writing to a servo.

## Assumptions To Tune On Hardware

- Exact servo pins in the Arduino sketch.
- Mechanical safe angles in `SERVO_CALIBRATION` and the matching Arduino constants.
- Servo inversion flags if a linkage moves backward.
- Mouth amplitude floor/ceiling after testing generated response audio.
- Servo lead or lag timing in `LIVE_TTS["speech_start_delay_seconds"]` and `LIVE_TTS["mouth_start_delay_seconds"]`.
