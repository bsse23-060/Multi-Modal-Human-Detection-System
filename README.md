# HCI Multi-Modal Human Detection System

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
cd "C:\Users\MUTASIM BILLAH\Desktop\HCI lectures\HCI A4"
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
