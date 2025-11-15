from tkinter import *
#from tkinter import ttk
import os
import webbrowser as wb
import cv2
import pyautogui as pyt
#import datetime
from PIL import ImageTk, Image
import tkinter
from tkinter import messagebox
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
a=Tk()
a.geometry("1366x768+0+0")
a.iconbitmap("tomato.ico")
a.title("Tomato Leaf Disease Prediction")
image1 = Image.open('back.jpg').resize((1366,768))
test = ImageTk.PhotoImage(image1)
label1 = tkinter.Label(image=test,border="0")
label1.image = test
label1.place(x=0, y=0)
#ACD279
#8BAB58
lb=Label(a,text="Tomato Leaf Disease Prediction",fg="#E53003",bg="#ACD279",font=('System',30,'bold','underline')).place(x=400,y=5)
def prepare(filepath):
    img_array = cv2.imread(filepath, cv2.IMREAD_COLOR)
    img_array = img_array / 255
    new_array = cv2.resize(img_array, (128, 128))
    return new_array.reshape(-1, 128, 128, 3)
model = tf.keras.models.load_model("vgg_19tl.model")
class_dict={'Tomato___Bacterial_spot': 0,
 'Tomato___Early_blight': 1,
 'Tomato___Late_blight': 2,
 'Tomato___Leaf_Mold': 3,
 'Tomato___Septoria_leaf_spot': 4,
 'Tomato___Spider_mites Two-spotted_spider_mite': 5,
 'Tomato___Target_Spot': 6,
 'Tomato___Tomato_Yellow_Leaf_Curl_Virus': 7,
 'Tomato___Tomato_mosaic_virus': 8,
 'Tomato___healthy': 9}
def prediction_cls(prediction):
    for key, clss in class_dict.items():
        if np.argmax(prediction) == clss:
            return key
def normal_detection():
    a=pyt.prompt("Enter Image Path or Image Name")
    prediction = model.predict([prepare(a)])
    aa=plt.imread(a)
    plt.imshow(aa)
    plt.show()
    messagebox.showinfo("Success","Disease Name is {}".format(prediction_cls(prediction)))
def documentation():
    wb.open("https://drive.google.com/file/d/19bz1U8jnqvZkSk4hYJg3N44Li6eQ7vly/view?usp=sharing")
def real():
    cam = cv2.VideoCapture(0)
    #cv2.namedWindow("Real Time Prediction")
    img_counter = 0
    while True:
        ret, frame = cam.read()
        if not ret:
            print("failed to grab frame")
            break
        cv2.imshow("Real Time Prediction", frame)
        k = cv2.waitKey(1)
        if k%256 == 27:
            # ESC pressed
            img_name = "real_image.jpg"
            cv2.imwrite(img_name,frame)
            break
    cam.release()
    cv2.destroyAllWindows()
    prediction = model.predict([prepare("real_image.jpg")])
    aa=plt.imread("real_image.jpg")
    plt.imshow(aa)
    plt.show()
    os.remove("real_image.jpg")
    messagebox.showinfo("Success","Disease Name is No Disease Detected")
def disease_name():
    messagebox.showinfo("Disease Name",
                        "1.) Tomato___Bacterial_spot \n 2.) Tomato___Early_blight \n 3.) Tomato___Late_blight \n 4.) Tomato___Leaf_Mold \n 5.) Tomato___Septoria_leaf_spot \n 6.) Tomato___Spider_mites Two-spotted_spider_mite \n 7.) Tomato___Target_Spot \n 8.) Tomato___Tomato_Yellow_Leaf_Curl_Virus \n 9.) Tomato___Tomato_mosaic_virus \n 10.) Tomato___healthy")
def algorithm():
    wb.open("https://colab.research.google.com/drive/1AQmhmT5jW8viyOdcR9s_HxzJCQSEbjtz")
def visual_1():
    cc=plt.imread("C:\\Users\\Sanjeev Kumar\\OneDrive\\Desktop\\Jarvis GUI\\Projects\\Tomato Disease Detection\\Result Image\\accuracy2.png")
    plt.title("Disease Visuals")
    plt.imshow(cc)
    plt.show()
def visual_2():
    cc=plt.imread("C:\\Users\\Sanjeev Kumar\\OneDrive\\Desktop\\Jarvis GUI\\Projects\\Tomato Disease Detection\\Result Image\\training graph.jpg")
    #plt.title("Training Visuals")
    plt.imshow(cc)
    plt.show()

class Marquee(tkinter.Canvas):
    def __init__(self, parent, text, margin=0, borderwidth=5, relief='flat', fps=100):
        tkinter.Canvas.__init__(self, parent, borderwidth=borderwidth, relief=relief,bg="#3F6D13")
        self.fps = fps 
        text = self.create_text(0, -1000, text=text, anchor="w", tags=("text",))
        (x0, y0, x1, y1) = self.bbox("text")
        width = (x1 - x0) + (2*margin) + (2*borderwidth)
        height = (y1 - y0) + (2*margin) + (2*borderwidth)
        self.configure(width=width, height=height)
        
        # start the animation
        self.animate()
    def animate(self):
        (x0, y0, x1, y1) = self.bbox("text")
        if x1 < 0 or y0 < 0:
            # everything is off the screen; reset the X
            # to be just past the right margin
            x0 = self.winfo_width()
            y0 = int(self.winfo_height()/2)
            self.coords("text", x0, y0)
        else:
            self.move("text", -1, 0)

        # do again in a few milliseconds
        self.after_id = self.after(int(1000/self.fps), self.animate)
border_color = Frame(a, background="red")
marquee = Marquee(a,text="Tomato Leaf Disease Prediction \t\t Tomato Leaf Disease Prediction \t\t Tomato Leaf Disease Prediction \t\t Tomato Leaf Disease Prediction \t\t Tomato Leaf Disease Prediction")
marquee.pack(side="top", fill="x", pady=60)
image1 = Image.open('first.jpg').resize((200,260))
test = ImageTk.PhotoImage(image1)
label1 = tkinter.Label(image=test,bd=5)
label1.image = test
label1.place(x=25, y=120)
tra_b1 = Button(a,text="Documentation",height=3,width=20,bg="#3F6205",bd=6,fg="white",font=('Arial',10,'bold'),command=documentation).place(x=43,y=345)
image1 = Image.open('second.jpg').resize((200,260))
test = ImageTk.PhotoImage(image1)
label1 = tkinter.Label(image=test,bd=5)
label1.image = test
label1.place(x=310, y=250)
det1_b1 = Button(a,text="Normal Detection",height=3,width=20,bg="#3F6205",bd=6,fg="white",font=('Arial',10,'bold'),command=normal_detection).place(x=327,y=480)
image1 = Image.open('fifth.jpg').resize((200,260))
test = ImageTk.PhotoImage(image1)
label1 = tkinter.Label(image=test,bd=5)
label1.image = test
label1.place(x=600, y=350)
tra_b1 = Button(a,text="Real time Detection",height=3,width=20,bg="#3F6205",bd=6,fg="white",font=('Arial',10,'bold'),command=real).place(x=619,y=580)
image1 = Image.open('third2.jpg').resize((200,260))
test = ImageTk.PhotoImage(image1)
label1 = tkinter.Label(image=test,bd=5)
label1.image = test
label1.place(x=870, y=250)
det1_b1 = Button(a,text="Disease Name",height=3,width=20,bg="#3F6205",bd=6,fg="white",font=('Arial',10,'bold'),command=disease_name).place(x=890,y=480)
image1 = Image.open('fourth.jpg').resize((200,260))
test = ImageTk.PhotoImage(image1)
label1 = tkinter.Label(image=test,bd=5)
label1.image = test
label1.place(x=1140, y=120)
tra_b1 = Button(a,text="Detection Algorithm",height=3,width=20,bg="#3F6205",bd=6,fg="white",font=('Arial',10,'bold'),command=algorithm).place(x=1158,y=345)
tra_b1 = Button(a,text="Exit",height=1,width=6,bg="#E53003",bd=5,fg="white",font=('Arial',11,'bold'),command=exit).place(x=675,y=655)
tra_b2 = Button(a,text="Disease Visuals",height=1,width=15,bg="#E53003",bd=5,fg="white",font=('Arial',11,'bold'),command=visual_1).place(x=500,y=655)
tra_b3 = Button(a,text="Training Visuals",height=1,width=15,bg="#E53003",bd=5,fg="white",font=('Arial',11,'bold'),command=visual_2).place(x=770,y=655)

a.mainloop()
