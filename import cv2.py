import cv2
cap = cv2.VideoCapture('/Volumes/T7/LAO/meas_07_Apr_trans/fast/capture020_stab_fast.mp4')
print("Frame count:", int(cap.get(cv2.CAP_PROP_FRAME_COUNT)))
ret, frame = cap.read()
print("First frame read OK:", ret, frame.shape if ret else "FAILED")
cap.release()