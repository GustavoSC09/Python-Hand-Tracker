import cv2
import mediapipe as mp

handSolution = mp.solutions.hands
hands = handSolution.Hands()

videoCap = cv2.VideoCapture(0)
success, img = videoCap.read()
if success:
    recHands = hands.process(img)
    if recHands.multi_hand_landmarks:
        for hand in recHands.multi_hand_landmarks:
            for datapoint_id, point in enumerate(hand.landmarks):
                h, w, c = img.shape
                x, y = img.shape
                cv2.circle(img, (x, y), 10, (255, 0, 255),cv2.FILLED)
    cv2.imshow("CamOutput", img)
    cv2.waitKey(1)