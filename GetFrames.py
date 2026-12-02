#https://www.geeksforgeeks.org/python/extract-images-from-video-in-python/
#using this geeks for geeks code to get more frames out of the video
# Importing all necessary libraries
import cv2
import os
# GetFrames.py, lines 7-8
folder="/home/geo/Documents/reblade-data/BladeVideos/data"
video="/home/geo/Documents/reblade-data/BladeVideos/BladeVideo0.mp4"

# WindturbineSet/split_dataset.py, lines 32 and 38
TABLE_PATH = "/home/geo/Documents/GitHub/ResNet/WindturbineSet/frame_predictions.csv"
IMAGES_DIR = "/home/geo/Documents/reblade-data/BladeVideos/data/"

# WindturbineSet/predict_video_frames.py, line 28
FRAMES_DIR = "/home/geo/Documents/reblade-data/BladeVideos/data"

# Read the video from specified path
<<<<<<< Updated upstream
folder="C:\\Users\\miaol\\Documents\\reblade-data\\BladeVideos\\data2"
video="C:\\Users\\miaol\\Documents\\reblade-data\\BladeVideos\\BladeVideo2.mp4"
=======
#folder="/home/knockedupmelon/Documents/Backup/Bærbar/reblade-data/BladeVideos/data"
#video="/home/knockedupmelon/Documents/Backup/Bærbar/reblade-data/BladeVideos/BladeVideo0.mp4"
>>>>>>> Stashed changes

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
        #if (currentframe%28==0 or (currentframe+13)%28==0 or (currentframe-13)%28==0):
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