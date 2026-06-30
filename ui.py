import sys
from tkinter import *
import tkinter.messagebox
from main import check_model_exists,  start_training
import camera
from PIL import Image, ImageTk

class GUI:
    def __init__(self):
        #create main window
        self.window = Tk()
        self.window.title("Fatigue Detection System")

        self.detector = None
        self.is_detecting = False
        
        #top frame: title and gif
        self.tFrame = Frame(self.window)
        self.tFrame.pack()
        #assign all 33 frames of gif "eye.gif" to list self.frames
        self.frames = [PhotoImage(file="eye.gif", format="gif -index %i" %(i)) for i in range(33)]
        self.gifLeft = Label(self.tFrame)
        self.title = Label(self.tFrame, text="FATIGUE\nDETECTION\nSYSTEM", font = ('Hershey Simplex', 24, 'bold'))
        self.gifRight = Label(self.tFrame)
        self.gifLeft.pack(side=LEFT)
        self.title.pack(side=LEFT, fill=X)
        self.gifRight.pack(side=RIGHT)
        self.window.after(0, self.update, 0) #after 0 ms, call self.update(0)

        #bottom frame: text and buttons
        self.bFrame = Frame(self.window)
        self.bFrame.pack()
        Label(self.bFrame, text="Tip: Press Q to close detection!").pack(side=TOP)
        self.bStart = Button(self.bFrame, text="Start Detection", command=lambda:self.startProcess(check_model_exists()))
        self.bStart.pack(side=LEFT)
        self.bStop = Button(self.bFrame, text="Stop Detection", command=self.stopProcess)
        self.bStop.pack(side=LEFT)
        self.bStop.config(state=DISABLED)
        
        Button(self.bFrame, text="Train Model", command=self.trainProcess).pack(side=LEFT)
        Button(self.bFrame, text="Exit", command=self.exitProcess).pack(side=RIGHT)

        self.cFrame = Frame(self.window)
        self.cFrame.pack()
        self.video_label = Label(self.cFrame)
        self.video_label.pack()



        self.window.mainloop()

    def update(self, i):
        frame = self.frames[i] #assign the i-th frame of gif to variable frame
        i += 1 #increment i by 1
        if i == 33: #if i reaches 33 (frame count), reset it to 0 to loop the gif
            i = 0
        self.gifLeft.configure(image=frame) #update left gif with current frame
        self.gifRight.configure(image=frame) #update right gif with current frame
        self.window.after(100, self.update, i) #after 100 ms, call self.update(i)

    def startProcess(self, model_path):
        if not model_path:
            tkinter.messagebox.showwarning("Warning", "No model found.\nPlease train the model first!")
            return
        if not self.is_detecting:
            self.detector = camera.FatigueDetector(model_path)
            self.is_detecting = True

            self.bStart.config(state=DISABLED)
            self.bStop.config(state=NORMAL)
            
            self.update_video()

    def update_video(self):
        if self.is_detecting and self.detector:
            imgtk = self.detector.process_frame()
            if imgtk:
                #from https://www.geeksforgeeks.org/python/how-to-show-webcam-in-tkinter-window-python/
                self.video_label.imgtk = imgtk 
                self.video_label.configure(image=imgtk)

            self.window.after(15, self.update_video)

    def stopProcess(self):
        self.is_detecting = False
        self.bStart.config(state=NORMAL)
        self.bStop.config(state=DISABLED)
        
        if self.detector:
            self.detector.release()
            self.detector = None
            
        self.video_label.configure(image='')

    def trainProcess(self):
        confirm = tkinter.messagebox.askyesno("Hold On!","Are you sure you want to start training?\nThis will take a considerable amount of time.")
        if confirm:
            start_training()
            model_path = check_model_exists()
            if model_path:
                tkinter.messagebox.showinfo("Model training complete!", f"Model training complete: {model_path}")
        else:
            tkinter.messagebox.showerror("Sorry :-(","Training cancelled.")

    def exitProcess(self):
        tkinter.messagebox.showinfo("Success","Thank you for using the Fatigue Detection System. Goodbye!")
        sys.exit(0)
