import cv2

#load the pre trained hear cascadeclassfire for face detection
face_cascade=cv2.CascadeClassifier(cv2.data.haarcascades+'haarcascade_frontalface_default.xml')
cap=cv2.VideoCapture(0)

if not cap.isOpened():
    print("Error:Could not open camera")
    exit()

while True:
    #capture frame-by-frame
    ret,frame=cap.read()
    #if the frame is read correctly,ret will be true
    if not ret:
        print("Error:Failed to capture picture")
        break
    #convert frame to grayscale (Face detection works better on grayscale)
    gray=cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY)

    #detect faces in the grayscale image
    faces=face_cascade.detectMultiScale(gray,scaleFactor=1.1,minNeighbors=5,minSize=(30,30))

    #draw rectangles around the faces
    for(x,y,w,h)in faces:
        cv2.rectangle(frame,(x,y),(x+w,y+h),(255,0,0),2) #blue rectangle with thickness 2

        #display the resulting frame
        cv2.imshow('Face Detection-Press q to Quit',frame)

        #break the loop when the'q' key is pressed
        if cv2.waitKey(1) & 0xFF==ord('q'):
            break
            #releases the capture and close any open window
cap.release()
cv2.destroyAllWindows()
