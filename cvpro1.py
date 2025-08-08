import cv2


img = cv2.imread("1.jpeg")
#gray=cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
#cv2.line(gray,(50,50),(300, 300),(0,0,0),2)
#cv2.line(gray,(50,50),(50,300),(689,0,0),2)
cv2.rectangle(img,(50,50),(350, 350),(0, 0 ,255),1)
#cv2.circle(img, (50,50),1,(0,0,255),1)
cv2.putText(img,'MYLogo',(30,300),cv2.FONT_HERSHEY_COMPLEX_SMALL,1,(0, 0, 255, 1))
cv2.imshow('logo',img)
cv2.waitKey(0)
cv2.destroyAllWindows()