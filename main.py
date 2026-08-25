import cv2 as cv
import numpy as np
import matplotlib.pyplot as plt
from util import get_parking_spots_bboxes,empty_or_not


def calc_diff(im1,im2):
    return np.abs(np.mean(im1)-np.mean(im2))

mask="./mask_1920_1080.png"
video_path="./data/parking_1920_1080.mp4"
cap=cv.VideoCapture(video_path)
mask=cv.imread(mask,0)

connected_components=cv.connectedComponentsWithStats(mask,4,cv.CV_32S)

spots=get_parking_spots_bboxes(connected_components)
spots_status=[None for j in spots]
diffs=[None for j in spots]

previous_frame=None

frame_num=0
# print(spots[0])
ret=True
step=30
while ret:
    ret,frame=cap.read()
    
    if frame_num%step==0 and previous_frame is not None:
        for spot_idx,spot in enumerate(spots):
            x1,y1,w,h=spot

            spot_crop=frame[y1:y1+h,x1:x1+w,:]
            diffs[spot_idx]=calc_diff(spot_crop,previous_frame[y1:y1+h,x1:x1+w,:])

        # print([diffs[j] for j in np.argsort(diffs)][::-1])
        # plt.figure()
        # plt.hist([diffs[j]/np.amax(diffs) for j in np.argsort(diffs)][::-1])
        # if frame_num==300:
        #     plt.show()

    if frame_num%step==0:
        if previous_frame is None:
            arr_=range(len(spots))
        else:
            arr_=[j for j in np.argsort(diffs) if diffs[j]/np.amax(diffs)>0.4]
        for spot_idx in arr_:
            spot=spots[spot_idx]
            x1,y1,w,h=spot

            spot_crop=frame[y1:y1+h,x1:x1+w,:]
            spot_status=empty_or_not(spot_crop)
            spots_status[spot_idx]=spot_status
    
    if frame_num%step==0:
        previous_frame=frame.copy()
    
    for spot_idx,spot in enumerate(spots):
        spot_status=spots_status[spot_idx]
        x1,y1,w,h=spots[spot_idx]
        
        if spot_status:
            frame=cv.rectangle(frame,(x1,y1),(x1+w,y1+h),(255,0,0),2)
        else:
            frame=cv.rectangle(frame,(x1,y1),(x1+w,y1+h),(0,0,255),2)
    
    cv.putText(frame,'Available Spots: {}/{}'.format(str(sum(spots_status)),str(len(spots_status))),(100,60),cv.FONT_HERSHEY_SIMPLEX,1,(255,255,255),2)
    if not ret:
        break
    cv.namedWindow("Frame",cv.WINDOW_NORMAL)
    cv.imshow("Frame",frame)
    if cv.waitKey(30) & 0xFF==ord('q'):
        break

    frame_num+=1

cap.release()
cv.destroyAllWindows()