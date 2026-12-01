#https://www.geeksforgeeks.org/python/extract-images-from-video-in-python/
#using this geeks for geeks code to get more frames out of the video
# Importing all necessary libraries
import cv2
import os
# Read the video from specified path
folder="/home/knockedupmelon/Documents/Backup/Bærbar/reblade-data/BladeVideos/data"
video="/home/knockedupmelon/Documents/Backup/Bærbar/reblade-data/BladeVideos/BladeVideo0.mp4"

cam = cv2.VideoCapture(video)


try:
    os.makedirs(folder, exist_ok=True)

except OSError:
    print ('Error: Creating directory of data')

# frame
currentframe = 0

while(True):
    
    # reading from frame
    ret,frame = cam.read()

    if ret:
        if (currentframe%28==0 or (currentframe+13)%28==0 or (currentframe-13)%28==0):
            # if video is still left continue creating images
            name = os.path.join(folder, f'{currentframe}.jpg')
            print ('Creating...' + name)

        # writing the extracted images
        cv2.imwrite(name, frame)

        # increasing counter so that it will
        # show how many frames are created
        currentframe += 1
    else:
        break


# Release all space and windows once done
cam.release()
cv2.destroyAllWindows()