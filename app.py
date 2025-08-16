import tkinter as tk
import os
from PIL import Image, ImageTk
import cv2
from camera import Camera
from model import Model
from draw_arm_lines import draw_arm_lines

class App:
    def __init__(self):
        self.window = tk.Tk()
        self.window.title("NeuralNine Biceps Rep Counter (Enhanced)")

        self.counters = [1, 1]   # [counter for class 1, class 2]
        self.rep_counter = 0
        self.extended = False
        self.contracted = False
        self.last_prediction = 0
        self.counting_enabled = False

        self.camera = Camera()
        self.model = Model()
        self.delay = 30

        self.init_gui()
        self.update()
        self.window.mainloop()

    def init_gui(self):
        self.canvas = tk.Canvas(self.window, width=320, height=240)
        self.canvas.pack()

        self.rep_label = tk.Label(self.window, text=f"Reps: {self.rep_counter}", font=("Arial", 18))
        self.rep_label.pack()

        frame = tk.Frame(self.window)
        frame.pack(pady=10)

        self.btn_save_class1 = tk.Button(frame, text="Save Extended (1)", command=lambda: self.save_for_class(1))
        self.btn_save_class1.grid(row=0, column=0, padx=5)

        self.btn_save_class2 = tk.Button(frame, text="Save Contracted (2)", command=lambda: self.save_for_class(2))
        self.btn_save_class2.grid(row=0, column=1, padx=5)

        self.btn_train = tk.Button(frame, text="Train Model", command=self.train_model)
        self.btn_train.grid(row=0, column=2, padx=5)

        self.btn_toggle = tk.Button(frame, text="Start Counting", command=self.toggle_counting)
        self.btn_toggle.grid(row=0, column=3, padx=5)

    def save_for_class(self, class_num):
        frame = self.camera.get_frame()
        if frame is None:
            return
        dirname = str(class_num)
        if not os.path.exists(dirname):
            os.makedirs(dirname)
        filename = f"{dirname}/frame{self.counters[class_num-1]}.jpg"
        # Convert to grayscale, resize, and save
        gray = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)
        img = Image.fromarray(gray)
        img = img.resize((150, 150), Image.LANCZOS)
        img.save(filename)
        self.counters[class_num-1] += 1
        print(f"Saved {filename}")

    def train_model(self):
        self.model.train_model(self.counters)
        print("Model trained.")

    def toggle_counting(self):
        self.counting_enabled = not self.counting_enabled
        self.btn_toggle.config(text="Stop Counting" if self.counting_enabled else "Start Counting")
        self.rep_counter = 0
        self.rep_label['text'] = f"Reps: {self.rep_counter}"
        self.extended = False
        self.contracted = False

    def update(self):
        frame = self.camera.get_frame()
        if frame is not None:
            # Draw lines on arms (hands/wrists detected)
            frame = draw_arm_lines(frame)
            img = Image.fromarray(frame)
            img = img.resize((320, 240), Image.LANCZOS)
            self.photo = ImageTk.PhotoImage(image=img)
            self.canvas.create_image(0, 0, image=self.photo, anchor=tk.NW)

            if self.counting_enabled:
                pred = self.model.predict(frame)
                if pred == 1:  # extended
                    if not self.extended:
                        if self.contracted:
                            self.rep_counter += 1
                            self.rep_label['text'] = f"Reps: {self.rep_counter}"
                        self.extended = True
                        self.contracted = False
                elif pred == 2:  # contracted
                    if not self.contracted:
                        self.extended = False
                        self.contracted = True
        self.window.after(self.delay, self.update)
