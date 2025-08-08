import cv2


#image 

img=cv2.imread("waste management.jpeg",0)
cv2.imshow('logo',img)
cv2.waitKey(0)
cv2.destroyAllWindows()



filename="video.mp4"
cap=cv2.VideoCapture(filename)
while(1):
    ret,frame=cap.read()
    cv2.imshow('frame',frame)
    k=cv2.waitKey(1)
    if k==27:
        break
cap.release()
cv2.destroyAllWindows()


#web cam
cap=cv2.VideoCapture(0)
while(1):
    ret,frame=cap.read()
    cv2.imshow('frame',frame)
    k=cv2.waitKey(1)
    if k==27:
        break
cap.release()
cv2.destroyAllWindows()

'''
#ip web cam
sr="http://10.144.164.34:8080/videofeed"
cap=cv2.VideoCapture(sr)
while(1):
    ret,frame=cap.read()
    cv2.imshow('frame',frame)
    k=cv2.waitKey(1)
    if k==27:
        break
cap.release()
cv2.destroyAllWindows()

'''