# License-Plate-Detection-using-OpenCV-and-Haar-Cascade-Classifier

## AIM

To detect vehicle license plates in an input image using OpenCV's pre-trained Haar Cascade classifier (haarcascade_russian_plate_number.xml) and apply Gaussian blurring to the detected region in Python.

## EQUIPMENT / SOFTWARE REQUIRED

• Hardware: Computer / Laptop.
• Software: Python 3.x (v3.11.17), Jupyter Notebook / JupyterLab.
• Libraries: opencv-python (cv2) and matplotlib.
• Pre-trained Classifier & Input Dataset: haarcascade_russian_plate_number.xml and sample vehicle image (carp.jpg).

## PROCEDURE

1. Import the required Python libraries (cv2 and matplotlib.pyplot).
2. Load the pre-trained Haar Cascade XML classifier (haarcascade_russian_plate_number.xml) from OpenCV's built-in data folder (cv2.data.haarcascades) using cv2.CascadeClassifier().
3. Load the input vehicle image (carp.jpg) using cv2.imread() and verify that both the image and cascade classifier loaded properly.
4. Convert the BGR input image to grayscale using cv2.cvtColor().
5. Detect license plate regions in the grayscale image using plate_cascade.detectMultiScale() with scaleFactor=1.1 and minNeighbors=4.
6. Create a copy of the original image and iterate through the detected bounding box coordinates (x, y, w, h).
7. Extract each license plate Region of Interest (ROI) and apply a 51x51 Gaussian blur (cv2.GaussianBlur()) to anonymize the plate text.
8. Print the total number of detected license plates to the console.
9. Convert the output image from BGR to RGB and display it using Matplotlib.

## PROGRAM
```
python
import cv2
import matplotlib.pyplot as plt

# 1. Load the Haar Cascade XML directly from OpenCV's built-in data folder
xml_path = cv2.data.haarcascades + "haarcascade_russian_plate_number.xml"
plate_cascade = cv2.CascadeClassifier(xml_path)

# 2. Load your local car image
img = cv2.imread("carp.jpg")

print("Image loaded:", img is not None)
print("Cascade loaded:", not plate_cascade.empty())

# 3. Detect and blur the license plate
if img is not None and not plate_cascade.empty():
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    plates = plate_cascade.detectMultiScale(
        gray, scaleFactor=1.1, minNeighbors=4
    ) 
    
    result = img.copy()
    for (x, y, w, h) in plates:
        roi = result[y:y+h, x:x+w]
        result[y:y+h, x:x+w] = cv2.GaussianBlur(roi, (51, 51), 0)
        
    print("Total number plates detected:", len(plates))
    
    plt.figure(figsize=(10, 6))
    plt.imshow(cv2.cvtColor(result, cv2.COLOR_BGR2RGB))
    plt.title("Number Plate Detection and Blurring")
    plt.axis("off")
    plt.show()
else:
    print("Error: Make sure 'carp.jpg' is saved in the current working directory.")
```

## OUTPUT

<img width="923" height="700" alt="image" src="https://github.com/user-attachments/assets/5d775357-1d2d-46ea-a998-2297ae308c61" />


## RESULT

Thus, license plate detection and blurring using OpenCV and a pre-trained Haar Cascade classifier was successfully implemented in Python, accurately locating the vehicle number plate and anonymizing it with a Gaussian blur.
