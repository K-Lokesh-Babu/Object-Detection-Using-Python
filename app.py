from flask import Flask, render_template, Response, request, redirect, url_for, session, flash
import cv2
import numpy as np
from ultralytics import YOLO

app = Flask(__name__)
app.secret_key = 'your_secret_key'  # Change this to a random secret key

# In-memory user storage (for demonstration purposes)
users = {}

# Initialize YOLO model
model = YOLO("yolo-Weights/yolov8s.pt")

@app.route('/')
def home():
    return render_template('login.html')

@app.route('/signup')
def signup():
    return render_template('signup.html')

@app.route('/index')
def index():
    return render_template('index.html')

def generate_frames():
    cap = cv2.VideoCapture(0)  # Open the webcam
    while True:
        success, frame = cap.read()  # Read a frame from the webcam
        if not success:
            break

        # Perform object detection
        results = model(frame)
        for result in results:
            for box in result.boxes:
                # Draw bounding box
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                conf = box.conf[0]
                label = f"{model.names[int(box.cls[0])]}: {conf:.2f}"
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv2.putText(frame, label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

        # Encode the frame in JPEG format
        ret, buffer = cv2.imencode('.jpg', frame)
        frame = buffer.tobytes()

        # Yield the frame in a format suitable for streaming
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')

@app.route('/video_feed')
def video_feed():
    return Response(generate_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/login', methods=['POST'])
def login():
    username = request.form['username']
    password = request.form['password']
    if username in users and users[username]['password'] == password:
        session['logged_in'] = True
        return redirect(url_for('index'))
    flash('Invalid credentials, please try again.')
    return redirect(url_for('home'))

@app.route('/signup', methods=['POST'])
def signup_post():
    username = request.form['username']
    password = request.form['password']
    if username in users:
        flash('Username already exists. Please choose a different one.')
        return redirect(url_for('signup'))
    users[username] = {'password': password}
    flash('Sign up successful! You can now log in.')
    return redirect(url_for('home'))

if __name__ == '__main__':
    app.run(debug=True)