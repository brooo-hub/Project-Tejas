import cv2, numpy as np, qrcode, socket, base64, threading
from ultralytics import YOLO
from flask import Flask, render_template_string, request, jsonify, Response
from flask_cors import CORS

# --- 1. AI & SETTINGS ---
model = YOLO('yolov8n.pt') 
GOOFY = ["PizzaBoy", "Noodle", "Potato", "Goose", "Titan"]

def get_ip():
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try: s.connect(('8.8.8.8', 1)); return s.getsockname()[0]
    except: return '127.0.0.1'
    finally: s.close()

URL = f"http://{get_ip()}:5000"

# --- 2. PHONE HUD (OPTIMIZED) ---
HTML = """
<!DOCTYPE html><html><head>
<meta name="viewport" content="width=device-width,initial-scale=1,maximum-scale=1">
<style>
    body{margin:0;background:#000;display:flex;justify-content:center;align-items:center;height:100vh;overflow:hidden;}
    img{width:100vw;height:100vh;object-fit:cover;}
    button{position:fixed;bottom:20px;padding:15px;background:#0ff;border:none;font-weight:bold;z-index:10;border-radius:10px;}
</style></head>
<body>
    <button id='b' onclick='g()'>FULLSCREEN HUD</button>
    <img id='i' src='/video_feed'>
<script>
    function g(){
        var e = document.documentElement;
        if(e.requestFullscreen) e.requestFullscreen();
        else if(e.webkitRequestFullscreen) e.webkitRequestFullscreen();
        document.getElementById('b').style.display='none';
    }
</script></body></html>
"""

app = Flask(__name__)
CORS(app)
out_frame = None

@app.route('/')
def index(): return render_template_string(HTML)

@app.route('/video_feed')
def video_feed():
    def gen():
        while True:
            if out_frame is not None:
                # COMPRESSION FOR SPEED: Resizing the phone stream to 480p to kill lag
                small_frame = cv2.resize(out_frame, (640, 480))
                _, e = cv2.imencode('.jpg', small_frame, [cv2.IMWRITE_JPEG_QUALITY, 50])
                yield(b'--frame\r\nContent-Type: image/jpeg\r\n\r\n'+e.tobytes()+b'\r\n')
    return Response(gen(), mimetype='multipart/x-mixed-replace; boundary=frame')

# --- 3. MAIN LOGIC ---
def run_ai():
    global out_frame
    # FORCE CONNECT TO CAM 1
    cap = cv2.VideoCapture(1, cv2.CAP_DSHOW)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    
    qr = cv2.cvtColor(np.array(qrcode.make(URL).convert('RGB')), cv2.COLOR_RGB2BGR)
    qr = cv2.resize(qr, (150, 150))
    
    # Laptop Fullscreen
    cv2.namedWindow("TEJAS", cv2.WND_PROP_FULLSCREEN)
    cv2.setWindowProperty("TEJAS", cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)

    while True:
        ret, frame = cap.read()
        if not ret: continue
        
        # YOLO Processing
        res = model.track(frame, persist=True, conf=0.20, verbose=False)
        if res[0].boxes.id is not None:
            for b, id, cl in zip(res[0].boxes.xyxy.cpu().numpy().astype(int), 
                                 res[0].boxes.id.cpu().numpy().astype(int), 
                                 res[0].boxes.cls.cpu().numpy().astype(int)):
                name = GOOFY[id % 5] if model.names[cl] == "person" else model.names[cl].upper()
                cv2.rectangle(frame, (b[0], b[1]), (b[2], b[3]), (0, 255, 120), 2)
                cv2.putText(frame, name, (b[0], b[1]-10), 1, 1.5, (0, 255, 120), 2)

        # Overlay QR for easy connection
        frame[10:160, frame.shape[1]-160:frame.shape[1]-10] = qr
        
        out_frame = frame.copy()
        cv2.imshow("TEJAS", frame)
        if cv2.waitKey(1) == 27: break

threading.Thread(target=run_ai, daemon=True).start()

if __name__ == "__main__":
    print(f"PHONE ACCESS AT: {URL}")
    app.run(host="0.0.0.0", port=5000, threaded=True)