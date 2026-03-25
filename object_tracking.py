# First draw a shape over the object with the mouse and press enter to start the trucking, press C to cancel. 

import cv2

def create_tracker():
    tracker_apis = [
        lambda: cv2.TrackerKCF_create(),
        lambda: cv2.legacy.TrackerKCF_create(),
        lambda: cv2.TrackerKCF(),
    ]
    for api in tracker_apis:
        try:
            return api()
        except AttributeError:
            continue
    raise ImportError(
        "跟踪器模块不可用。请安装 opencv-contrib-python:\n"
        "pip install opencv-contrib-python"
    )

tracker = create_tracker()

cap = cv2.VideoCapture(0)

# Tracker initialization
success, frame = cap.read()
bbox = cv2.selectROI("Tracking", frame, False)
tracker.init(frame, bbox)

def drawBox(img, bbox):
    x, y, w, h = int(bbox[0]), int(bbox[1]), int(bbox[2]), int(bbox[3])
    cv2.rectangle(img, (x, y), ((x + w), (y + h)), (255, 0, 255), 3, 3)
    cv2.putText(img, "Tracking", (100, 75), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

while True:
    timer = cv2.getTickCount()
    success, img = cap.read()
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
