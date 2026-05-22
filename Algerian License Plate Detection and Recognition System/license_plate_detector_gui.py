import os
import sys
#import yaml
import glob
import shutil
from pathlib import Path
import random
import cv2
import numpy as np
from IPython.display import display, Image
import matplotlib.pyplot as plt
from ultralytics import YOLO
from paddleocr import PaddleOCR
import cv2
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from PIL import Image, ImageTk
import threading





def preprocess_license_plate(image):
    """Preprocess the image to enhance license plate numbers"""
    # Convert to grayscale
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    # Apply adaptive thresholding
    thresh = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                  cv2.THRESH_BINARY_INV, 11, 2)

    # Optional: noise removal
    kernel = np.ones((1, 1), np.uint8)
    opening = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel)

    return opening





def detect_license_plates(model_path, image_path, conf_threshold=0.25,max_length=11):
    """Detect license plates in an image using a trained YOLOv8 model"""
    # Load the trained model
    model = YOLO(model_path)

    # Run inference
    results = model.predict(image_path, conf=conf_threshold)

    detected_plates = []
    # Process results
    for result in results:
        boxes = result.boxes

        # Create a copy of the image for drawing
        img = cv2.imread(image_path)
        img_height, img_width = img.shape[:2]

        for box in boxes:
            # Get normalized coordinates
            x1, y1, x2, y2 = box.xyxy[0].tolist()
            conf = box.conf[0].item()
            cls = int(box.cls[0].item())

            # Convert to pixel coordinates
            x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
            print('fist box',box)
            # Draw bounding box
            cv2.rectangle(img, (x1, y1), (x2, y2), (255, 0, 0), 5)


            # Initialize PaddleOCR with a custom character dictionary (only digits)
            ocr = PaddleOCR(
               use_angle_cls=True,
               lang='en',
               rec_char_dict_path=None,  # We'll override this with our custom dict
               rec_char_type='digit',    # Only recognize digits
               det_db_thresh=0.3,        # Detection confidence threshold
               det_db_box_thresh=0.5     # Text box threshold
             )



            # Extract the license plate region
            plate_img = img[y1:y2, x1:x2]
            plate_img = preprocess_license_plate(plate_img)


            # Perform OCR
            results = ocr.ocr(plate_img, cls=True)

            numbers_only=""

               # Draw the bounding box
            for line in results[0]:

               text = line[1][0]
               filtered_text = ''.join(filter(str.isdigit, text))
               remaining_space = max_length - len(numbers_only)

               if remaining_space > 0:
                # Add either all filtered digits or just enough to reach max_length
                numbers_only += filtered_text[:remaining_space]

               # numbers_only += filtered_text
               detected_plates.append(numbers_only)
               print(text)
               confidence = line[1][1]

               x, y = x1, y1 - 10
               display_text = f"{numbers_only} ({confidence:.2f})"

               cv2.putText(img, display_text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (0, 255, 255), 2)


    output_path = "output_" + os.path.basename(image_path)
    cv2.imwrite(output_path,img)

    print(f"Detection complete. Output saved as {output_path}")
    return img,detected_plates








def process_video(model_path, video_path, conf_threshold=0.25):
    """Process a video to detect license plates in each frame"""
    # Load the model
    model = YOLO(model_path)

    # Open the video
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"Error: Could not open video {video_path}")
        return

    # Get video properties
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)

    # Create output video writer
    output_path = "output_" + os.path.basename(video_path)
    out = cv2.VideoWriter(output_path, cv2.VideoWriter_fourcc(*'mp4v'), fps, (width, height))

    max_length=11
    detected_plates = []
    frame_count = 0
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        frame_count += 1

        # Process every 2nd frame for speed (adjust as needed)
        if frame_count % 2 != 0:
            out.write(frame)
            continue

        # Run detection
        results = model.predict(frame, conf=conf_threshold)

        # Process and annotate frame
        for result in results:
            boxes = result.boxes
            annotated_frame = frame.copy()

            for box in boxes:
                # Get coordinates
                x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                conf = box.conf[0].item()

                # Draw bounding box
                cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), (255,0 , 0), 2)

                # Extract the license plate region
                plate_img = annotated_frame[y1:y2, x1:x2]
                plate_img = preprocess_license_plate(plate_img)

                # Initialize PaddleOCR with a custom character dictionary (only digits)
                ocr = PaddleOCR(
                   use_angle_cls=True,
                   lang='en',
                   rec_char_dict_path=None,  # We'll override this with our custom dict
                   rec_char_type='digit',    # Only recognize digits
                   det_db_thresh=0.3,        # Detection confidence threshold
                   det_db_box_thresh=0.5     # Text box threshold
                )

                # Perform OCR
                results = ocr.ocr(plate_img, cls=True)

                numbers_only = ""

                # Check if results contain any detections
                if results and results[0]:  # First check if results exists and then if results[0] exists
                    # Draw the bounding box
                    for line in results[0]:
                        text = line[1][0]
                        filtered_text = ''.join(filter(str.isdigit, text))
                        remaining_space = max_length - len(numbers_only)

                        if remaining_space > 0:
                            # Add either all filtered digits or just enough to reach max_length
                            numbers_only += filtered_text[:remaining_space]

                    if numbers_only:  # Only append if we found digits
                        detected_plates.append(numbers_only)

                    # Display text on image only if we detected some numbers
                    if numbers_only:
                        x, y = x1, y1 - 10
                        # Use the confidence of the last line if available
                        if results[0] and len(results[0]) > 0:
                            confidence = results[0][-1][1][1]
                            display_text = f"{numbers_only} ({confidence:.2f})"
                        else:
                            display_text = f"{numbers_only}"
                        cv2.putText(annotated_frame, display_text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (255, 0, 0), 2)

        out.write(annotated_frame)
            # Show the frame in real-time if enabled

        # cv2.imshow('License Plate Detection', annotated_frame)
        #     # Slow down display for viewing (adjust the wait time as needed)
        #     # A smaller value = faster playback, larger value = slower playback
        #     # 1 = approximately real-time at original FPS
        # key = cv2.waitKey(1) & 0xFF
        # if key == ord('q'):  # Press 'q' to quit
        #         break

    # Release resources
    cap.release()
    out.release()

    print(f"Video processing complete. Output saved as {output_path}")
    return annotated_frame,detected_plates





# GUI PART
class LicensePlateDetectorApp:
    def __init__(self, root):
        self.root = root
        self.root.title("License Plate Detector")
        self.root.geometry("600x700")
        self.root.configure(bg="gray")

        # Variables
        self.file_path = None
        self.is_video = False
        self.preview_image = None
        self.result_image = None

        # Create main frame with scrolling
        self.create_scrollable_interface()

    def create_scrollable_interface(self):
        # Create a main frame for the scrollable content
        self.main_frame = tk.Frame(self.root)
        self.main_frame.pack(fill=tk.BOTH, expand=True)

        # Add a canvas to contain the scrollable content
        self.canvas = tk.Canvas(self.main_frame, bg="#f0f0f0")
        self.canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        # Add scrollbar to the canvas
        self.scrollbar = ttk.Scrollbar(self.main_frame, orient=tk.VERTICAL, command=self.canvas.yview)
        self.scrollbar.pack(side=tk.RIGHT, fill=tk.Y)

        # Configure the canvas to use the scrollbar
        self.canvas.configure(yscrollcommand=self.scrollbar.set)
        self.canvas.bind('<Configure>', lambda e: self.canvas.configure(scrollregion=self.canvas.bbox("all")))

        # Create a frame inside the canvas for all widgets
        self.scrollable_frame = tk.Frame(self.canvas, bg="#f0f0f0")
        self.canvas.create_window((0, 0), window=self.scrollable_frame, anchor="nw")

        # Add mousewheel scrolling
        self.canvas.bind_all("<MouseWheel>", self._on_mousewheel)

        # Create all widgets inside the scrollable frame
        self.create_widgets()

    def _on_mousewheel(self, event):
        """Handle mousewheel scrolling"""
        self.canvas.yview_scroll(int(-1 * (event.delta / 120)), "units")

    def create_widgets(self):
        # Top frame for file selection
        top_frame = tk.Frame(self.scrollable_frame, bg="#f0f0f0", pady=10)
        top_frame.pack(fill=tk.X)

        # Title label
        title_label = tk.Label(top_frame, text="License Plate Detection & OCR",
                               font=("Arial", 18, "bold"), bg="#f0f0f0")
        title_label.pack(pady=10)

        # File selection frame
        file_frame = tk.Frame(self.scrollable_frame, bg="#f0f0f0", pady=5)
        file_frame.pack(fill=tk.X, padx=20)

        # File path display
        self.file_label = tk.Label(file_frame, text="No file selected",
                                   bg="white", width=50, anchor="w", padx=10)
        self.file_label.pack(side=tk.LEFT, pady=10)

        # Upload buttons frame
        upload_frame = tk.Frame(self.scrollable_frame, bg="#f0f0f0")
        upload_frame.pack(fill=tk.X, padx=20, pady=5)

        # Upload image button
        upload_img_btn = tk.Button(upload_frame, text="Upload Image",
                                   command=self.upload_image,
                                   bg="#4CAF50", fg="white", width=15, height=2)
        upload_img_btn.pack(side=tk.LEFT, padx=5)

        # Upload video button
        upload_vid_btn = tk.Button(upload_frame, text="Upload Video",
                                   command=self.upload_video,
                                   bg="#2196F3", fg="white", width=15, height=2)
        upload_vid_btn.pack(side=tk.LEFT, padx=5)

        # Preview frame
        preview_frame = tk.Frame(self.scrollable_frame, bg="#f0f0f0", pady=10)
        preview_frame.pack(fill=tk.X)

        preview_label = tk.Label(preview_frame, text="Preview:",
                                 font=("Arial", 12), bg="#f0f0f0", anchor="w")
        preview_label.pack(pady=(10, 5), padx=20, anchor="w")

        # Preview canvas
        self.preview_canvas = tk.Canvas(preview_frame, width=400, height=200, bg="white", bd=2, relief=tk.GROOVE)
        self.preview_canvas.pack(pady=5)

        # Detection button frame
        detect_frame = tk.Frame(self.scrollable_frame, bg="#f0f0f0", pady=10)
        detect_frame.pack(fill=tk.X)

        # Detection button
        self.detect_btn = tk.Button(detect_frame, text="Run Detection & OCR",
                                    command=self.run_detection,
                                    bg="#FF5722", fg="white", width=20, height=2,
                                    font=("Arial", 12, "bold"), state=tk.DISABLED)
        self.detect_btn.pack(pady=10)

        # Results frame
        results_frame = tk.Frame(self.scrollable_frame, bg="#f0f0f0", pady=10)
        results_frame.pack(fill=tk.X)

        results_label = tk.Label(results_frame, text="Results:",
                                 font=("Arial", 12), bg="#f0f0f0", anchor="w")
        results_label.pack(pady=(10, 5), padx=20, anchor="w")

        # Results display
        self.results_canvas = tk.Canvas(results_frame, width=600, height=250, bg="white", bd=2, relief=tk.GROOVE)
        self.results_canvas.pack(pady=5)

        # Text results frame
        text_frame = tk.Frame(self.scrollable_frame, bg="#f0f0f0", pady=5)
        text_frame.pack(fill=tk.X, padx=20)

        # Text results label
        text_label = tk.Label(text_frame, text="Detected License Plates:",
                              font=("Arial", 12), bg="#f0f0f0", anchor="w")
        text_label.pack(pady=(5, 0), anchor="w")

        # Text results display
        self.results_text = tk.Text(text_frame, width=70, height=5, wrap=tk.WORD, bg="white")
        self.results_text.pack(pady=5, fill=tk.X)

        # Add extra padding at the bottom to ensure all content can be scrolled to
        bottom_padding = tk.Frame(self.scrollable_frame, height=20, bg="#f0f0f0")
        bottom_padding.pack(fill=tk.X)

        # Status bar
        self.status_var = tk.StringVar()
        self.status_var.set("Ready")
        status_bar = tk.Label(self.root, textvariable=self.status_var,
                              bd=1, relief=tk.SUNKEN, anchor=tk.W)
        status_bar.pack(side=tk.BOTTOM, fill=tk.X)

    def upload_image(self):
        file_path = filedialog.askopenfilename(
            filetypes=[("Image files", "*.jpg *.jpeg *.png *.bmp")])

        if file_path:
            self.file_path = file_path
            self.is_video = False
            self.file_label.config(text=os.path.basename(file_path))
            self.detect_btn.config(state=tk.NORMAL)
            self.status_var.set(f"Image loaded: {os.path.basename(file_path)}")
            self.display_preview()

    def upload_video(self):
        file_path = filedialog.askopenfilename(
            filetypes=[("Video files", "*.mp4 *.avi *.mov *.mkv")])

        if file_path:
            self.file_path = file_path
            self.is_video = True
            self.file_label.config(text=os.path.basename(file_path))
            self.detect_btn.config(state=tk.NORMAL)
            self.status_var.set(f"Video loaded: {os.path.basename(file_path)}")
            self.display_preview()

    def display_preview(self):
        if not self.file_path:
            return

        try:
            if self.is_video:
                # Extract first frame from video for preview
                cap = cv2.VideoCapture(self.file_path)
                ret, frame = cap.read()
                cap.release()

                if ret:
                    # Convert BGR to RGB
                    frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    # Resize for preview
                    frame = self.resize_for_preview(frame)
                    # Convert to PhotoImage
                    img = Image.fromarray(frame)
                    self.preview_image = ImageTk.PhotoImage(img)
                    # Display on canvas
                    self.preview_canvas.config(width=img.width, height=img.height)
                    self.preview_canvas.create_image(0, 0, anchor=tk.NW, image=self.preview_image)
            else:
                # Load and display image preview
                img = Image.open(self.file_path)
                img = self.resize_for_preview(img)
                self.preview_image = ImageTk.PhotoImage(img)
                self.preview_canvas.config(width=img.width, height=img.height)
                self.preview_canvas.create_image(0, 0, anchor=tk.NW, image=self.preview_image)

            # Update canvas scroll region after adding content
            self.canvas.update_idletasks()
            self.canvas.configure(scrollregion=self.canvas.bbox("all"))

        except Exception as e:
            messagebox.showerror("Preview Error", f"Error displaying preview: {str(e)}")

    def resize_for_preview(self, img):
        """Resize image or frame for preview canvas"""
        max_width, max_height = 500, 300

        if isinstance(img, np.ndarray):  # For video frames (numpy arrays)
            h, w = img.shape[:2]
            if w > max_width or h > max_height:
                # Calculate the ratio of the width and height to the max size
                ratio = min(max_width / w, max_height / h)
                new_size = (int(w * ratio), int(h * ratio))
                img = cv2.resize(img, new_size)
            return img
        else:  # For PIL Images
            w, h = img.size
            if w > max_width or h > max_height:
                # Calculate the ratio of the width and height to the max size
                ratio = min(max_width / w, max_height / h)
                new_size = (int(w * ratio), int(h * ratio))
                img = img.resize(new_size, Image.LANCZOS)
            return img

    def run_detection(self):
        """This method would normally call your detection and OCR function"""
        if not self.file_path:
            messagebox.showwarning("Warning", "Please select a file first")
            return

        # Disable button to prevent multiple clicks
        self.detect_btn.config(state=tk.DISABLED)
        self.status_var.set("Processing... Please wait")

        # Run detection in a separate thread to prevent GUI freezing
        threading.Thread(target=self._process_detection, daemon=True).start()

    def _process_detection(self):
        # In a real application, you would call your detection function here
        # For demonstration, we'll show a placeholder result
        try:
            # Simulate processing time
            import time
            time.sleep(2)

            # This is where you would normally call your detection function:
            model_path = r"\Algerian License Plate Detection and Recognition System\runs\train\algerian_lp_detector2\weights\best.pt"
            # image_path = r"C:\Users\LaCasa\Downloads\archive\Matricules_small\dataset\a (7).jpg"
            # video_path =r"C:\Users\LaCasa\Downloads\vid.mp4"
            image_path= self.file_path
            output_path = "output_" + os.path.basename(image_path)

              # output= detect_license_plates(model_path, image_path, conf_threshold=0.25)

            print(self.file_path)
            # For demonstration, use the original file as the result with some overlay text
            if self.is_video:
                img,detected_plates = process_video(model_path, image_path, conf_threshold=0.25)
                # For a video, we'll just use the first frame
                # cap = cv2.VideoCapture(self.file_path)
                # ret, frame = cap.read()
                # cap.release()

                # if ret:


                    # Display result
                self.display_result(img)

                    # Update text area with fake results
                self.update_text_results(detected_plates)
            else:
                img,detected_plates = detect_license_plates(model_path,image_path, conf_threshold=0.25,max_length=11)
                # # For an image
                # img = cv2.imread(self.file_path)
                img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                # # Draw placeholder detection
                # img = self.draw_placeholder_detection(img)

                # Display result
                self.display_result(img)

                # Update text area with fake results
                self.update_text_results(detected_plates)

            # Ensure scrollbar updates after adding content
            self.root.after(0, lambda: self.canvas.configure(scrollregion=self.canvas.bbox("all")))

            # Scroll to show results
            self.root.after(0, lambda: self.canvas.yview_moveto(0.5))

            # Re-enable the button
            self.root.after(0, lambda: self.detect_btn.config(state=tk.NORMAL))
            self.root.after(0, lambda: self.status_var.set("Detection completed"))

        except Exception as e:
            # Handle errors
            self.root.after(0, lambda: messagebox.showerror("Error", f"Detection failed: {str(e)}"))
            self.root.after(0, lambda: self.detect_btn.config(state=tk.NORMAL))
            self.root.after(0, lambda: self.status_var.set("Error during detection"))


    def display_result(self, img_array):
        """Display results on results canvas"""
        # Convert numpy array to PIL Image
        img = Image.fromarray(img_array)

        # Resize for display
        max_width, max_height = 600, 300
        w, h = img.size
        if w > max_width or h > max_height:
            ratio = min(max_width / w, max_height / h)
            new_size = (int(w * ratio), int(h * ratio))
            img = img.resize(new_size, Image.LANCZOS)

        # Convert to PhotoImage and keep reference
        self.result_image = ImageTk.PhotoImage(img)

        # Update canvas
        self.root.after(0, lambda: self.results_canvas.config(width=img.width, height=img.height))
        self.root.after(0, lambda: self.results_canvas.create_image(0, 0, anchor=tk.NW, image=self.result_image))

        # Update the main canvas scroll region
        self.root.after(0, lambda: self.canvas.configure(scrollregion=self.canvas.bbox("all")))

    def update_text_results(self, license_plates):
        """Update text area with detected license plates"""
        self.root.after(0, lambda: self.results_text.delete(1.0, tk.END))

        if license_plates:
            text = "\n".join([f"• License Plate: {plate}" for plate in license_plates])
            self.root.after(0, lambda: self.results_text.insert(tk.END, text))
        else:
            self.root.after(0, lambda: self.results_text.insert(tk.END, "No license plates detected."))


if __name__ == "__main__":
    root = tk.Tk()
    app = LicensePlateDetectorApp(root)
    root.mainloop()
