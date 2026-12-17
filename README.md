# ResNet (P3 project)

This is the resNet form our P3 project. We are a group on Robotics at Aalborg University.

The ResNet looks at images of wind turbine blades and gives each image a rating from 0 til 4 for leading edge erosion. Where 0 is no damage and 4 is the deep damage through multiple laminate layers in the blade structure.


## What is in here?

- NicheTraining is the folder we use. It has the scripts, the trained models (in Models folder) and our own test images.
- results.xlsx has the test results.
- The rest is from the start of the project, where we learned how to use the libraries, so they are not relevant.

## How to run it

You need Python with PyTorch and torchvision. You also need these:
  `pip install numpy matplotlib pillow pandas openpyxl opencv-python tqdm`

And cuda compatible GPU and software for training a model

The scripts are in the NicheTraining folder:
- `Split_Dataset.py` splits the mean and std of the training images
- `NicheTraining.py` trains a model
- `Predict.py` tests a model
- `InferenceTestOurImages.py` tests a model on our own images
- `EvaluateModels.py` tests the eight models from the report

You run a script like this:
  `python Predict.py`

The paths and settings are at the top of each script. Some of the paths point to our computes, as they ran on sensitive data, so you have to change them first.

## Images
The blade images we trained on are confidential, so they are not in here.
