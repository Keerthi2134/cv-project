import cv2
import numpy as np

# Load Haar Cascade for face detection (Application Unit)
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

cap = cv2.VideoCapture(0)
prev_gray = None

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Resize for processing speed
    frame = cv2.resize(frame, (640, 480))
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # --- Unit 1: Image Processing Foundations ---
    blurred = cv2.GaussianBlur(gray, (5,5), 0)
    _, thresh = cv2.threshold(blurred, 128, 255, cv2.THRESH_BINARY)
    edges = cv2.Canny(blurred, 100, 200)

    # --- Unit 2: Shapes and Regions (Contours) ---
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    shape_img = frame.copy()
    cv2.drawContours(shape_img, contours, -1, (0,255,0), 2)

    # --- Unit 3: Hough Transform (Lines) ---
    hough_img = frame.copy()
    hough_edges = cv2.Canny(gray, 50, 150)
    lines = cv2.HoughLinesP(hough_edges, 1, np.pi/180, 80, minLineLength=30, maxLineGap=10)
    if lines is not None:
        for line in lines:
            x1, y1, x2, y2 = line[0]
            cv2.line(hough_img, (x1, y1), (x2, y2), (255, 0, 0), 3)

    # --- Unit 4: Vision and Motion (Optical Flow) ---
    motion_img = frame.copy()
    if prev_gray is not None:
        p0 = cv2.goodFeaturesToTrack(prev_gray, maxCorners=100, qualityLevel=0.3, minDistance=7, blockSize=7)
        if p0 is not None:
            p1, st, err = cv2.calcOpticalFlowPyrLK(prev_gray, gray, p0, None)
            if p1 is not None:
                for i, (new, old) in enumerate(zip(p1, p0)):
                    a, b = new.ravel()
                    c, d = old.ravel()
                    cv2.line(motion_img, (int(a), int(b)), (int(c), int(d)), (0,255,255), 2)
                    cv2.circle(motion_img, (int(a), int(b)), 4, (0,0,255), -1)
    prev_gray = gray.copy()

    # --- Unit 5: Applications (Face Detection) ---
    app_img = frame.copy()
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(40, 40))
    for (x, y, w, h) in faces:
        cv2.rectangle(app_img, (x, y), (x+w, y+h), (0, 255, 0), 2)

    # --- Display Windows ---
    cv2.imshow('Image Processing (Edges)', edges)
    cv2.imshow('Shapes & Regions (Contours)', shape_img)
    cv2.imshow('Hough Transform (Lines)', hough_img)
    cv2.imshow('Vision & Motion (Optical Flow)', motion_img)
    cv2.imshow('Applications (Face Detection)', app_img)

    # End program on 'q' key
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
