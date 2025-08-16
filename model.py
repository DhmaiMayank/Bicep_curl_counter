import os
import cv2
import numpy as np
from PIL import Image
from sklearn.svm import LinearSVC

class Model:
    def __init__(self):
        self.model = LinearSVC(max_iter=10000)

    def train_model(self, counters):
        img_list = []
        class_list = []

        for i in range(1, counters[0]):
            fname = f"1/frame{i}.jpg"
            if os.path.exists(fname):
                img = cv2.imread(fname, 0)
                img = img.reshape(-1)
                img_list.append(img)
                class_list.append(1)

        for i in range(1, counters[1]):
            fname = f"2/frame{i}.jpg"
            if os.path.exists(fname):
                img = cv2.imread(fname, 0)
                img = img.reshape(-1)
                img_list.append(img)
                class_list.append(2)

        img_list = np.array(img_list)
        class_list = np.array(class_list)
        self.model.fit(img_list, class_list)

    def predict(self, frame):
        # Save temp image for processing
        cv2.imwrite("temp.jpg", cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY))
        img = Image.open("temp.jpg")
        img = img.resize((150, 150), Image.LANCZOS)
        img.save("temp.jpg")
        img_cv = cv2.imread("temp.jpg", 0)
        img_cv = img_cv.reshape(1, -1)
        os.remove("temp.jpg")
        return int(self.model.predict(img_cv)[0])
