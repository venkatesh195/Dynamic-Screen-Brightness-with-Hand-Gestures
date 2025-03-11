import cv2
import mediapipe as mp
from math import hypot
import numpy as np
import wmi

# Initialize video capture
cap = cv2.VideoCapture(0)

# Initialize MediaPipe hands
mpHands = mp.solutions.hands
hands = mpHands.Hands()
mpDraw = mp.solutions.drawing_utils

# Initialize WMI for brightness control (Windows-specific)
wmi_interface = wmi.WMI(namespace='wmi')
methods = wmi_interface.WmiMonitorBrightnessMethods()[0]
brightness_methods = wmi_interface.WmiMonitorBrightness()[0]

def set_brightness(level):
    """Set the screen brightness level (0-100) on Windows."""
    if 0 <= level <= 100:
        # Call the WMI method to set brightness
        methods.WmiSetBrightness(Brightness=level, Timeout=0)
        print(f"Brightness set to: {level}%")
    else:
        print("Brightness level must be between 0 and 100.")

while True:
    # Read frame from webcam
    success, img = cap.read()
    if not success:
        print("Failed to capture video feed.")
        break

    # Convert BGR to RGB for MediaPipe
    imgRGB = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    # Process the frame to detect hands
    results = hands.process(imgRGB)

    # List to store landmark coordinates
    lmList = []
    if results.multi_hand_landmarks:
        for handLandmark in results.multi_hand_landmarks:
            # Extract landmark coordinates
            for id, lm in enumerate(handLandmark.landmark):
                h, w, _ = img.shape
                cx, cy = int(lm.x * w), int(lm.y * h)
                lmList.append([id, cx, cy])

            # Draw landmarks and connections
            mpDraw.draw_landmarks(img, handLandmark, mpHands.HAND_CONNECTIONS)

    # Process brightness control if landmarks are detected
    if lmList:
        # Use landmarks 4 (thumb tip) and 8 (index finger tip) for distance
        x1, y1 = lmList[4][1], lmList[4][2]  # Thumb tip
        x2, y2 = lmList[8][1], lmList[8][2]  # Index finger tip

        # Draw circles at the tips
        cv2.circle(img, (x1, y1), 4, (255, 0, 0), cv2.FILLED)
        cv2.circle(img, (x2, y2), 4, (255, 0, 0), cv2.FILLED)

        # Draw line between the tips
        cv2.line(img, (x1, y1), (x2, y2), (255, 0, 0), 3)

        # Calculate distance between thumb and index finger
        length = hypot(x2 - x1, y2 - y1)

        # Map distance to brightness (0-100 scale)
        bright = np.interp(length, [15, 220], [0, 100])
        bright = max(0, min(100, bright))  # Ensure brightness is within 0-100

        # Set the brightness level
        set_brightness(int(bright))

    # Display the image
    cv2.imshow("Hand Tracking Brightness Control", img)

    # Exit loop if 'q' is pressed
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Release resources
cap.release()
cv2.destroyAllWindows()