# HCI Multi-Modal Human Detection System

[Launch the synthetic gesture demo](https://bsse23-060.github.io/Multi-Modal-Human-Detection-System/)

The hosted game reproduces the desktop hand-gesture label table using five manually selected finger states or a pasted frame of precomputed hand landmarks. It does not access cameras, upload media, detect people, or run computer vision models. The desktop project is academic coursework, not a validated medical or safety tool. Only use local media with consent from participants. Face/emotion labels are model estimates and must not be treated as ground truth.

This project is an interactive Python application for Human Computer Interaction Assignment 4. It uses computer vision and machine learning libraries to detect facial, eye, lip, and hand activity from a webcam, video file, or image file.

Main script:

```text
hci_detection_SaramKhan.py
```

## Project Features

- Lips Detection
  - Smile detection
  - Mouth Aspect Ratio (MAR)
  - Lip-sync / mouth movement counter

- Eyes Detection
  - Blink counter
  - Eye Aspect Ratio (EAR)
  - Drowsiness alert

- Face Detection
  - Emotion recognition
  - Head pose estimation
  - Emotion history tracking

- Hand Detection
  - Finger counter
  - Gesture recognition
  - Gesture game

## Project Structure

```text
HCI A4/
|-- hci_detection_SaramKhan.py
|-- requirements.txt
|-- README.md
`-- .venv/
```

## Requirements

- Python 3.11
- Webcam for live camera mode
- Terminal or PowerShell
- GUI support for OpenCV display windows

Python packages are listed in:

```text
requirements.txt
```

## How To Run On Terminal

Open PowerShell or terminal in the project folder:

```powershell
cd Multi-Modal-Human-Detection-System
```

Create a virtual environment:

```powershell
py -3.11 -m venv .venv
```

Install the required packages:

```powershell
.\.venv\Scripts\python.exe -m pip install --upgrade pip setuptools wheel
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Run the project:

```powershell
.\.venv\Scripts\python.exe .\hci_detection_SaramKhan.py
```

## Application Menu

After running the script, the terminal will show this menu:

```text
1. Lips Detection
2. Eyes Detection
3. Face Detection
4. Hand Detection
0. Exit
```

Choose a detection module by entering a number from `1` to `4`.

Then select the input source:

```text
1. Live Webcam Feed
2. Video File Upload
3. Image Upload
```

For video or image input, paste the full file path when the program asks for it.

## Controls

- Press `ESC` inside the OpenCV window to return to the main menu.
- Press `SPACE` to pause or resume video playback.
- Enter `0` in the main menu to exit the program.

## Run Without Activating The Virtual Environment

If PowerShell blocks virtual environment activation, you can still run the project directly with:

```powershell
.\.venv\Scripts\python.exe .\hci_detection_SaramKhan.py
```

This is the recommended Windows command for this project.

## Troubleshooting

If `python` does not work on Windows, use:

```powershell
py -3.11 --version
```

If the webcam does not open:

- Check that the webcam is connected.
- Close other apps that may be using the camera.
- Check Windows camera permissions.

If TensorFlow prints warnings during startup, they are usually informational and do not stop the program from running.

## Notes

- The first run may take longer because TensorFlow and DeepFace can initialize model files.
- The application opens OpenCV windows separately from the terminal.
- Keep the terminal open while using the detection modules.


Videos now stop at end of file; ESC exits and SPACE pauses only video. The desktop requires its original Python 3.11/GUI/model dependencies and is not deployed on the web.

### Quality note (December 2026)

The matching game includes all eight recognized gesture labels and avoids consecutive duplicate targets; restart clears the synthetic state. Unit checks cover the complete lookup and target selection. Actual camera accuracy and hardware-dependent inference remain local validation tasks, not claims about this browser demo.

Optional mobile-browser regression: install Playwright with python -m pip install playwright and python -m playwright install chromium, then run python tests/browser_smoke.py.

The hosted rule-table explorer accepts up to 100 five-bit patterns in Thumb, Index, Middle, Ring, Pinky order. It distinguishes explicitly labelled from unlabelled states and can evaluate all 32 possible combinations (8 have named labels). Invalid input leaves the previous valid results intact. The added test checks the original desktop finger-state formula using synthetic landmark geometry for both handedness labels and all 32 states; this is not evidence of webcam or model accuracy. The desktop assignment source is unchanged.

### Inspect precomputed hand landmarks

Open the [live demo](https://bsse23-060.github.io/Multi-Modal-Human-Detection-System/), choose **Try a synthetic peace sign**, or paste a single 21-point hand in MediaPipe order (JSON objects with normalized numeric `x` and `y`). Select the reported handedness, then **Inspect frame** to see the five finger states, count and label. Depth is ignored. Inputs are processed only in memory in the browser. This compares coordinates, not images; rotation, cropping/out-of-range points and incorrect handedness limit its usefulness. No camera accuracy is claimed.
