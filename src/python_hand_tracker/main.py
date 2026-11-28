import cv2

videoCap = cv2.VideoCapture(0)
success, img = videoCap.read()
if success:
    cv2.imshow("CamOutput", img)
    cv2.waitKey(1)