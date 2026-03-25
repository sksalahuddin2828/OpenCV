# First draw a shape over the object with the mouse and press enter to start the trucking, press C to cancel.

import cv2

# Try different tracker creation methods for compatibility with different OpenCV versions
def create_tracker():
    # Try legacy API first (OpenCV 4.5.1+)
    try:
        tracker = cv2.TrackerKCF_create()
        return tracker
    except AttributeError:
        pass

    # Try legacy multi-tracking API
    try:
        tracker = cv2.legacy.TrackerKCF_create()
        return tracker
    except AttributeError:
        pass

    # Try new API (OpenCV 4.5.2+)
    try:
        tracker = cv2.TrackerKCF().create()
        return tracker
    except AttributeError:
        pass

    raise RuntimeError("Failed to create tracker. OpenCV version may not support KCF tracker.")

tracker = create_tracker()

cap = cv2.VideoCapture(0)

# Tracker initialization
success, frame = cap.read()
if not success:
    print("Failed to read video")
    cap.release()
    exit()

bbox = cv2.selectROI("Tracking", frame, False)
if bbox == (0, 0, 0, 0):
    print("No ROI selected. Exiting.")
    cap.release()
    cv2.destroyAllWindows()
    exit()

tracker.init(frame, bbox)

def drawBox(img, bbox):
    x, y, w, h = int(bbox[0]), int(bbox[1]), int(bbox[2]), int(bbox[3])
    cv2.rectangle(img, (x, y), ((x + w), (y + h)), (255, 0, 255), 3, 3)
    cv2.putText(img, "Tracking", (100, 75), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

try:
    while True:
        timer = cv2.getTickCount()
        success, img = cap.read()
        if not success:
            print("Failed to read video")
            break

        success, bbox = tracker.update(img)

        if success:
            drawBox(img, bbox)
        else:
            cv2.putText(img, "Lost", (100, 75), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

        cv2.rectangle(img, (15, 15), (200, 90), (255, 0, 255), 2)
        cv2.putText(img, "fps:", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 255), 2)
        cv2.putText(img, "Status:", (20, 75), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 255), 2)

        fps = cv2.getTickFrequency() / (cv2.getTickCount() - timer)

        if fps > 60:
            myColor = (20, 230, 20)
        elif fps > 20:
            myColor = (230, 20, 20)
        else:
            myColor = (20, 20, 230)

        cv2.putText(img,str(int(fps)), (75, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.7, myColor, 2)

        cv2.imshow("Tracking", img)

        if cv2.waitKey(1) & 0xff == ord('q'):
           break
finally:
    cap.release()
    cv2.destroyAllWindows()


#----------------------------------------------------------------------------------------------------------

# import cv2
# print(cv2.__version__)

# tracker = cv2.TrackerBoosting_create()
# tracker = cv2.TrackerMIL_create()
# tracker = cv2.TrackerKCF_create()
# tracker = cv2.TrackerTLD_create()
# tracker = cv2.TrackerMedianFlow_create()
# tracker = cv2.TrackerCSRT_create()
# tracker = cv2.TrackerMOSSE_create()
