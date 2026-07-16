import streamlit as st
import cv2
import numpy as np
from ultralytics import YOLO
from PIL import Image
import tempfile
from collections import Counter
import time
import threading
import queue
import os
import subprocess
import platform
import json
from datetime import datetime

# -------------------------------
# CONFIG
# -------------------------------
st.set_page_config(page_title="Universal Dubai ANPR", layout="wide")
st.title("🇦🇪 Universal UAE Number Plate Detection System")

# Model paths
PLATE_DETECTOR_PATH = r"C:\dubai_number_plate_det_py\license_plate_detector.pt"
PLATE_READER_PATH = r"C:\dubai_number_plate_det_py\dubai_number_plate.pt"

@st.cache_resource
def load_models():
    """Load both models with error handling"""
    models = {}
    
    # Load plate detector
    try:
        if os.path.exists(PLATE_DETECTOR_PATH):
            models['detector'] = YOLO(PLATE_DETECTOR_PATH)
            st.sidebar.success("✅ Plate Detector loaded")
        else:
            st.sidebar.error(f"❌ Plate Detector not found at: {PLATE_DETECTOR_PATH}")
            models['detector'] = None
    except Exception as e:
        st.sidebar.error(f"❌ Error loading plate detector: {str(e)}")
        models['detector'] = None
    
    # Load plate reader
    try:
        if os.path.exists(PLATE_READER_PATH):
            models['reader'] = YOLO(PLATE_READER_PATH)
            st.sidebar.success("✅ Plate Reader loaded")
        else:
            st.sidebar.error(f"❌ Plate Reader not found at: {PLATE_READER_PATH}")
            models['reader'] = None
    except Exception as e:
        st.sidebar.error(f"❌ Error loading plate reader: {str(e)}")
        models['reader'] = None
    
    return models

models = load_models()

# Check if models loaded
if models['detector'] is None or models['reader'] is None:
    st.error("⚠️ One or more models failed to load. Please check the model paths.")
    st.stop()

confidence_threshold = st.sidebar.slider("Confidence Threshold", 0.0, 1.0, 0.25)
input_type = st.sidebar.radio("Select Input Type", ["Image", "Video", "RTSP Stream"])

# RTSP Settings for smooth streaming
st.sidebar.subheader("📡 RTSP Streaming Settings")
fps_limit = st.sidebar.slider("Max Display FPS", 5, 30, 15)
processing_fps = st.sidebar.slider("Processing FPS (Lower = Smoother)", 1, 10, 3)
buffer_size = st.sidebar.slider("Buffer Size (frames)", 1, 5, 1)
processing_skip = st.sidebar.slider("Process Every N Frames", 1, 10, 3)

# Advanced streaming settings
st.sidebar.subheader("⚙️ Advanced Streaming")
use_hardware_accel = st.sidebar.checkbox("Use Hardware Acceleration", value=True)
use_tcp = st.sidebar.checkbox("Use TCP Transport (More Stable)", value=True)
show_fps_counter = st.sidebar.checkbox("Show FPS Counter", value=True)

# Advanced detection settings
st.sidebar.subheader("🔧 Detection Settings")
use_morphology = st.sidebar.checkbox("Apply Morphological Operations", value=True)
plate_padding = st.sidebar.slider("Plate Crop Padding", 5, 30, 15)
min_plate_area = st.sidebar.slider("Minimum Plate Area", 500, 5000, 1000)

# Response settings
st.sidebar.subheader("📤 Response Settings")
show_response = st.sidebar.checkbox("Show Detection Response", value=True)
response_format = st.sidebar.selectbox("Response Format", ["JSON", "Plain Text", "Both"])

# -------------------------------
# CLASSIFICATION LOGIC
# -------------------------------
def classify_object(name):
    name_lower = name.lower()

    if name_lower == "null":
        return None

    if any(em in name_lower for em in [
        "dubai", "abudabi", "ajman", "rak", "fujairah",
        "sharka", "am"
    ]):
        return "EMIRATE"

    if name.isdigit():
        return "NUMBER"

    if len(name) == 1 and name.isalpha():
        return "LETTER"

    return None


# -------------------------------
# FORMAT PLATE (Universal UAE)
# -------------------------------
def format_plate(detections):
    """
    Works for:
    - Single line plates
    - Double line plates
    - All Emirates
    """

    emirate = ""
    letters = []
    numbers = []
    conf_scores = []

    # Sort left to right
    detections = sorted(detections, key=lambda x: x[0])

    for x1, name, conf in detections:

        clean_name = name.replace("new_", "").replace("old_", "")
        category = classify_object(clean_name)

        if category == "EMIRATE":
            emirate = clean_name.upper()

        elif category == "LETTER":
            letters.append(clean_name.upper())
            conf_scores.append(conf)

        elif category == "NUMBER":
            numbers.append(clean_name)
            conf_scores.append(conf)

    letter_part = "".join(letters)
    number_part = "".join(numbers)

    # Flexible formatting
    components = []

    if emirate:
        components.append(emirate)

    if letter_part:
        components.append(letter_part)

    if number_part:
        components.append(number_part)

    final_plate = " ".join(components)
    avg_conf = np.mean(conf_scores) if conf_scores else 0

    return final_plate.strip(), avg_conf


# -------------------------------
# EXTRACT DETECTIONS FROM READER
# -------------------------------
def extract_detections_from_reader(results):
    """Extract detections from plate reader model"""
    detections = []

    if results.boxes is None:
        return detections

    for box in results.boxes:
        cls_id = int(box.cls[0])
        conf = float(box.conf[0])
        x1 = float(box.xyxy[0][0])

        if conf < confidence_threshold:
            continue

        class_name = models['reader'].names[cls_id]

        if class_name.lower() == "null":
            continue

        detections.append((x1, class_name, conf))

    return detections


# -------------------------------
# GENERATE RESPONSE
# -------------------------------
def generate_response(plate_text, confidence, detection_method="YOLO", frame_count=0, total_detections=0):
    """Generate formatted response"""
    response = {
        "status": "success" if plate_text else "no_detection",
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "plate": {
            "text": plate_text if plate_text else "No Plate Detected",
            "confidence": round(confidence, 2) if plate_text else 0.0,
            "method": detection_method
        },
        "statistics": {
            "frames_processed": frame_count,
            "total_detections": total_detections
        }
    }
    
    if plate_text:
        # Extract components for better response
        parts = plate_text.split()
        if len(parts) >= 3:
            response["plate"]["emirate"] = parts[0]
            response["plate"]["letters"] = parts[1]
            response["plate"]["numbers"] = parts[2]
        elif len(parts) == 2:
            response["plate"]["letters"] = parts[0]
            response["plate"]["numbers"] = parts[1]
    
    return response


def format_response_text(response):
    """Format response as plain text"""
    if response["status"] == "success":
        text = f"""
╔══════════════════════════════════════════════════════════════════╗
║                    🚗 PLATE DETECTION RESULT                    ║
╠══════════════════════════════════════════════════════════════════╣
║  Plate Number:  {response['plate']['text']}
║  Confidence:    {response['plate']['confidence']:.2f}
║  Method:        {response['plate']['method']}
║  Timestamp:     {response['timestamp']}
║  Frames:        {response['statistics']['frames_processed']}
║  Detections:    {response['statistics']['total_detections']}
╚══════════════════════════════════════════════════════════════════╝
"""
    else:
        text = f"""
╔══════════════════════════════════════════════════════════════════╗
║                    ❌ NO PLATE DETECTED                         ║
╠══════════════════════════════════════════════════════════════════╣
║  Status:        No plate detected in the frame
║  Timestamp:     {response['timestamp']}
║  Frames:        {response['statistics']['frames_processed']}
╚══════════════════════════════════════════════════════════════════╝
"""
    return text


# -------------------------------
# TWO-STAGE PLATE DETECTION
# -------------------------------
def detect_plate_two_stage(image, apply_morphology=True, padding=15, min_area=1000):
    """
    Two-stage detection:
    1. First model detects plate region
    2. Second model reads plate content
    """
    
    # Stage 1: Detect plate region
    detector_results = models['detector'](image, verbose=False)[0]
    
    if detector_results.boxes is None or len(detector_results.boxes) == 0:
        return None, None, None
    
    plate_detections = []
    plate_crops = []
    
    # Process each detected plate
    for box in detector_results.boxes:
        x1, y1, x2, y2 = map(int, box.xyxy[0])
        conf = float(box.conf[0])
        
        # Filter by area
        plate_area = (x2 - x1) * (y2 - y1)
        if plate_area < min_area:
            continue
        
        # Add padding
        x1 = max(0, x1 - padding)
        y1 = max(0, y1 - padding)
        x2 = min(image.shape[1], x2 + padding)
        y2 = min(image.shape[0], y2 + padding)
        
        # Crop plate region
        plate_crop = image[y1:y2, x1:x2]
        if plate_crop.size == 0:
            continue
        
        # Apply morphological operations for better OCR
        if apply_morphology:
            plate_crop = enhance_plate_image(plate_crop)
        
        plate_crops.append((plate_crop, (x1, y1, x2, y2), conf))
        plate_detections.append((x1, y1, x2, y2, conf))
    
    if not plate_crops:
        return None, None, None
    
    # Stage 2: Read each plate region
    all_detections = []
    annotated_image = image.copy()
    
    for plate_crop, bbox, detector_conf in plate_crops:
        # Resize for better reading
        h, w = plate_crop.shape[:2]
        if w > 0 and h > 0:
            # Keep aspect ratio but ensure minimum size
            scale = max(320 / w, 100 / h)
            new_w = int(w * scale)
            new_h = int(h * scale)
            plate_crop_resized = cv2.resize(plate_crop, (new_w, new_h))
        else:
            plate_crop_resized = plate_crop
        
        # Read plate content
        reader_results = models['reader'](plate_crop_resized, verbose=False)[0]
        detections = extract_detections_from_reader(reader_results)
        
        if detections:
            plate_text, avg_conf = format_plate(detections)
            
            if plate_text:
                all_detections.append({
                    'plate_text': plate_text,
                    'confidence': avg_conf,
                    'bbox': bbox,
                    'detector_conf': detector_conf
                })
                
                # Draw bounding box and text on annotated image
                x1, y1, x2, y2 = bbox
                cv2.rectangle(annotated_image, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv2.putText(annotated_image, f"{plate_text} ({avg_conf:.2f})", 
                           (x1, y1-10), cv2.FONT_HERSHEY_SIMPLEX, 
                           0.6, (0, 255, 0), 2)
    
    return all_detections, annotated_image, detector_results


def enhance_plate_image(plate_img):
    """Enhance plate image for better detection"""
    try:
        # Convert to grayscale
        if len(plate_img.shape) == 3:
            gray = cv2.cvtColor(plate_img, cv2.COLOR_BGR2GRAY)
        else:
            gray = plate_img
        
        # Apply CLAHE for better contrast
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
        enhanced = clahe.apply(gray)
        
        # Apply sharpening
        kernel = np.array([[-1,-1,-1],
                          [-1, 9,-1],
                          [-1,-1,-1]])
        sharpened = cv2.filter2D(enhanced, -1, kernel)
        
        # Convert back to BGR
        enhanced_bgr = cv2.cvtColor(sharpened, cv2.COLOR_GRAY2BGR)
        
        return enhanced_bgr
    except:
        return plate_img


# -------------------------------
# SUPER SMOOTH RTSP PROCESSOR
# -------------------------------
class SuperSmoothRTSPProcessor:
    def __init__(self, rtsp_url, max_frames=500, display_fps=15, process_fps=3, 
                 buffer_size=1, process_skip=3, use_tcp=True, use_hardware=True):
        self.rtsp_url = rtsp_url
        self.max_frames = max_frames
        self.display_fps = display_fps
        self.process_fps = process_fps
        self.buffer_size = buffer_size
        self.process_skip = process_skip
        self.use_tcp = use_tcp
        self.use_hardware = use_hardware
        
        # Separate queues for smooth streaming
        self.display_queue = queue.Queue(maxsize=buffer_size + 1)
        self.result_queue = queue.Queue(maxsize=5)
        self.running = False
        self.capture_thread = None
        self.process_thread = None
        self.cap = None
        self.cap_lock = threading.Lock()
        
        # Detection history
        self.plate_history = []
        self.frame_count = 0
        self.detected_frames = 0
        self.stable_plate = "No Plate Detected"
        self.detection_rate = 0
        self.consecutive_errors = 0
        self.max_consecutive_errors = 10
        self._first_frame_received = False
        self.reconnect_count = 0
        
        # FPS tracking
        self.display_fps_counter = 0
        self.display_fps_time = time.time()
        self.current_display_fps = 0
        
        # Latest frame for display
        self.latest_frame = None
        self.latest_frame_lock = threading.Lock()
        
        # Processing state
        self.last_process_time = 0
        self.process_interval = 1.0 / process_fps if process_fps > 0 else 0.1
        
        # Store final response
        self.final_response = None
        
    def start(self):
        if self.capture_thread is None or not self.capture_thread.is_alive():
            self.running = True
            self.capture_thread = threading.Thread(target=self._capture_loop, daemon=True)
            self.capture_thread.start()
            
            self.process_thread = threading.Thread(target=self._process_loop, daemon=True)
            self.process_thread.start()
            return True
        return False
    
    def stop(self):
        self.running = False
        with self.cap_lock:
            if self.cap:
                self.cap.release()
                self.cap = None
        if self.capture_thread and self.capture_thread.is_alive():
            self.capture_thread.join(timeout=2)
        if self.process_thread and self.process_thread.is_alive():
            self.process_thread.join(timeout=2)
        return True
    
    def _get_ffmpeg_command(self):
        """Get FFmpeg command for hardware acceleration"""
        system = platform.system()
        
        if self.use_hardware:
            if system == "Windows":
                return "ffmpeg -rtsp_transport tcp -hwaccel cuda -i"
            elif system == "Linux":
                return "ffmpeg -rtsp_transport tcp -hwaccel cuda -i"
            elif system == "Darwin":  # macOS
                return "ffmpeg -rtsp_transport tcp -hwaccel videotoolbox -i"
        
        return "ffmpeg -rtsp_transport tcp -i"
    
    def _connect_rtsp(self):
        """Connect to RTSP stream with optimized settings"""
        with self.cap_lock:
            try:
                if self.cap is not None:
                    self.cap.release()
                
                time.sleep(0.1)
                
                # Set optimized environment variables
                os.environ['OPENCV_FFMPEG_CAPTURE_OPTIONS'] = 'rtsp_transport;tcp|fflags;nobuffer|flags;low_delay'
                
                # Use FFmpeg backend for better RTSP handling
                if self.use_hardware:
                    # Try hardware acceleration
                    self.cap = cv2.VideoCapture(self.rtsp_url, cv2.CAP_FFMPEG)
                else:
                    self.cap = cv2.VideoCapture(self.rtsp_url, cv2.CAP_FFMPEG)
                
                if not self.cap.isOpened():
                    return False
                
                # Critical settings for smooth playback
                self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # Minimal buffer for low latency
                self.cap.set(cv2.CAP_PROP_FPS, self.display_fps)
                
                # Reduce resolution for performance
                self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
                self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
                
                # Additional performance settings
                self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))
                
                # Test read
                ret, test_frame = self.cap.read()
                if ret and test_frame is not None:
                    self._first_frame_received = True
                    self.reconnect_count = 0
                    print(f"✅ RTSP Connected: {self.rtsp_url}")
                    return True
                else:
                    self.cap.release()
                    self.cap = None
                    return False
                    
            except Exception as e:
                print(f"❌ RTSP Connection Error: {e}")
                if self.cap:
                    self.cap.release()
                    self.cap = None
                return False
    
    def _capture_loop(self):
        """Dedicated capture thread - only reads frames"""
        consecutive_failures = 0
        max_consecutive_failures = 5
        last_capture_time = 0
        min_capture_interval = 1.0 / max(self.display_fps, 5)
        
        while self.running and self.frame_count < self.max_frames:
            try:
                current_time = time.time()
                
                # Rate limit capture
                if current_time - last_capture_time < min_capture_interval:
                    time.sleep(0.001)
                    continue
                
                # Connect if needed
                if self.cap is None or not self.cap.isOpened():
                    if not self._connect_rtsp():
                        self.reconnect_count += 1
                        sleep_time = min(2 ** min(self.reconnect_count, 3), 5)
                        time.sleep(sleep_time)
                        continue
                
                # Read frame with timeout
                with self.cap_lock:
                    if self.cap and self.cap.isOpened():
                        ret, frame = self.cap.read()
                    else:
                        ret, frame = False, None
                
                if ret and frame is not None:
                    consecutive_failures = 0
                    self.consecutive_errors = 0
                    last_capture_time = current_time
                    self.frame_count += 1
                    
                    # Resize for consistency
                    if frame.shape[1] > 640:
                        frame = cv2.resize(frame, (640, 480))
                    
                    # Store latest frame
                    with self.latest_frame_lock:
                        self.latest_frame = frame.copy()
                    
                    # Add to display queue (non-blocking)
                    try:
                        if self.display_queue.full():
                            self.display_queue.get_nowait()
                        self.display_queue.put_nowait(frame)
                    except queue.Full:
                        pass
                    
                    # Update FPS counter
                    self.display_fps_counter += 1
                    if current_time - self.display_fps_time >= 1.0:
                        self.current_display_fps = self.display_fps_counter
                        self.display_fps_counter = 0
                        self.display_fps_time = current_time
                    
                else:
                    consecutive_failures += 1
                    if consecutive_failures >= max_consecutive_failures:
                        print("Too many capture failures, reconnecting...")
                        with self.cap_lock:
                            if self.cap:
                                self.cap.release()
                            self.cap = None
                        consecutive_failures = 0
                        time.sleep(0.5)
                
            except Exception as e:
                print(f"Capture error: {e}")
                consecutive_failures += 1
                time.sleep(0.05)
        
        # Cleanup
        with self.cap_lock:
            if self.cap:
                self.cap.release()
                self.cap = None
    
    def _process_loop(self):
        """Dedicated processing thread - handles detection"""
        frames_processed = 0
        processing_start_time = time.time()
        frame_skip_counter = 0
        
        while self.running and frames_processed < self.max_frames:
            try:
                current_time = time.time()
                
                # Rate limit processing
                if current_time - self.last_process_time < self.process_interval:
                    time.sleep(0.001)
                    continue
                
                # Get latest frame for processing
                with self.latest_frame_lock:
                    if self.latest_frame is None:
                        time.sleep(0.01)
                        continue
                    frame_to_process = self.latest_frame.copy()
                
                # Frame skipping
                frame_skip_counter += 1
                if frame_skip_counter % self.process_skip != 0:
                    time.sleep(0.001)
                    continue
                
                self.last_process_time = current_time
                frames_processed += 1
                
                # Two-stage detection
                try:
                    detections, annotated_frame, _ = detect_plate_two_stage(
                        frame_to_process,
                        apply_morphology=use_morphology,
                        padding=plate_padding,
                        min_area=min_plate_area
                    )
                    
                    if detections:
                        for det in detections:
                            plate_text = det['plate_text']
                            avg_conf = det['confidence']
                            
                            self.plate_history.append(plate_text)
                            self.detected_frames += 1
                            
                            # Generate response for this detection
                            response = generate_response(
                                plate_text, 
                                avg_conf, 
                                "YOLO",
                                self.frame_count,
                                self.detected_frames
                            )
                            self.final_response = response
                            
                            # Send results with response
                            try:
                                if self.result_queue.full():
                                    self.result_queue.get_nowait()
                                self.result_queue.put_nowait({
                                    "plate_text": plate_text,
                                    "avg_conf": avg_conf,
                                    "frame_count": self.frame_count,
                                    "detected_frames": self.detected_frames,
                                    "fps": self.current_display_fps,
                                    "response": response
                                })
                            except queue.Full:
                                pass
                        
                        # Update display frame with annotations (if annotated frame exists)
                        if annotated_frame is not None:
                            # Add FPS counter if enabled
                            if show_fps_counter:
                                cv2.putText(annotated_frame, f"FPS: {self.current_display_fps}", 
                                          (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 
                                          0.7, (0, 255, 255), 2)
                            
                            # Try to update display queue with annotated frame
                            try:
                                if self.display_queue.full():
                                    self.display_queue.get_nowait()
                                self.display_queue.put_nowait(annotated_frame)
                            except queue.Full:
                                pass
                                
                except Exception as e:
                    print(f"Processing error: {e}")
                    
            except Exception as e:
                print(f"Process loop error: {e}")
                time.sleep(0.05)
        
        # Final statistics
        if self.plate_history:
            self.stable_plate = Counter(self.plate_history).most_common(1)[0][0]
        self.detection_rate = (self.detected_frames / self.frame_count) * 100 if self.frame_count else 0
        
        # Generate final response
        if self.stable_plate != "No Plate Detected":
            self.final_response = generate_response(
                self.stable_plate,
                self.detection_rate / 100.0,
                "YOLO",
                self.frame_count,
                self.detected_frames
            )
        else:
            self.final_response = generate_response(
                None,
                0.0,
                "YOLO",
                self.frame_count,
                self.detected_frames
            )
        
        self.result_queue.put({"done": True, "final_response": self.final_response})
    
    def get_frame(self):
        """Get latest frame from display queue"""
        try:
            if not self.display_queue.empty():
                return self.display_queue.get_nowait()
        except queue.Empty:
            pass
        
        # Return latest frame if queue empty
        with self.latest_frame_lock:
            return self.latest_frame
    
    def is_alive(self):
        """Check if stream is alive"""
        return self._first_frame_received and self.consecutive_errors < self.max_consecutive_errors


# -------------------------------
# IMAGE MODE
# -------------------------------
if input_type == "Image":

    uploaded_image = st.file_uploader("Upload Image", type=["jpg", "jpeg", "png"])

    if uploaded_image:

        image = Image.open(uploaded_image)
        frame = np.array(image)

        # Two-stage detection
        detections, annotated_frame, detector_results = detect_plate_two_stage(
            frame,
            apply_morphology=use_morphology,
            padding=plate_padding,
            min_area=min_plate_area
        )

        col1, col2 = st.columns(2)

        with col1:
            if annotated_frame is not None:
                st.image(annotated_frame, use_container_width=True)
            else:
                st.image(frame, use_container_width=True)

        with col2:
            st.subheader("📋 Final Plate Output")
            
            if detections:
                for i, det in enumerate(detections, 1):
                    st.write(f"### Plate {i}: {det['plate_text']}")
                    st.write(f"Confidence Score: {det['confidence']:.2f}")
                    st.write(f"Detector Confidence: {det['detector_conf']:.2f}")
                    
                    if det['confidence'] > 0.85:
                        st.success("High Accuracy Detection")
                    elif det['confidence'] > 0.60:
                        st.warning("Moderate Accuracy")
                    else:
                        st.error("Low Accuracy")
                    st.write("---")
                
                # Show response for image
                if show_response:
                    st.subheader("📤 Detection Response")
                    response = generate_response(
                        detections[0]['plate_text'],
                        detections[0]['confidence'],
                        "YOLO",
                        1,
                        len(detections)
                    )
                    
                    if response_format in ["JSON", "Both"]:
                        st.code(json.dumps(response, indent=2), language="json")
                    
                    if response_format in ["Plain Text", "Both"]:
                        st.text(format_response_text(response))
                    
            else:
                st.warning("No plates detected in the image")
                st.info("Try adjusting confidence threshold or check if the plate is clearly visible")
                
                # Show no detection response
                if show_response:
                    st.subheader("📤 Detection Response")
                    response = generate_response(None, 0.0, "YOLO", 1, 0)
                    
                    if response_format in ["JSON", "Both"]:
                        st.code(json.dumps(response, indent=2), language="json")
                    
                    if response_format in ["Plain Text", "Both"]:
                        st.text(format_response_text(response))


# -------------------------------
# VIDEO MODE
# -------------------------------
if input_type == "Video":

    uploaded_video = st.file_uploader("Upload Video", type=["mp4", "avi", "mov"])

    if uploaded_video:

        temp_file = tempfile.NamedTemporaryFile(delete=False)
        temp_file.write(uploaded_video.read())

        cap = cv2.VideoCapture(temp_file.name)
        stframe = st.empty()

        plate_history = []
        frame_count = 0
        detected_frames = 0

        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            # Two-stage detection
            detections, annotated_frame, _ = detect_plate_two_stage(
                frame,
                apply_morphology=use_morphology,
                padding=plate_padding,
                min_area=min_plate_area
            )

            if detections:
                for det in detections:
                    plate_history.append(det['plate_text'])
                    detected_frames += 1

            if annotated_frame is not None:
                stframe.image(annotated_frame, channels="BGR", use_container_width=True)
            else:
                stframe.image(frame, channels="BGR", use_container_width=True)

            frame_count += 1

        cap.release()

        # Stable plate using frequency voting
        if plate_history:
            stable_plate = Counter(plate_history).most_common(1)[0][0]
        else:
            stable_plate = "No Plate Detected"

        detection_rate = (detected_frames / frame_count) * 100 if frame_count else 0

        st.success("✅ Video Processing Completed!")

        col1, col2 = st.columns(2)
        with col1:
            st.subheader("🚗 Stable Plate Result")
            st.write(f"### {stable_plate}")
            
            if stable_plate != "No Plate Detected":
                frequency = plate_history.count(stable_plate) if plate_history else 0
                confidence = (frequency / len(plate_history)) * 100 if plate_history else 0
                st.write(f"Confidence: {confidence:.1f}%")
                
                if confidence > 85:
                    st.success("✅ High Accuracy")
                elif confidence > 60:
                    st.warning("⚠️ Moderate Accuracy")
                else:
                    st.error("❌ Low Accuracy")

        with col2:
            st.subheader("📊 Detection Statistics")
            st.write(f"Total Frames: {frame_count}")
            st.write(f"Frames With Detection: {detected_frames}")
            st.write(f"Detection Rate: {detection_rate:.2f}%")
            st.write(f"Unique Plates Detected: {len(set(plate_history))}")
        
        # Show final response for video
        if show_response:
            st.subheader("📤 Final Detection Response")
            if stable_plate != "No Plate Detected":
                response = generate_response(
                    stable_plate,
                    detection_rate / 100.0,
                    "YOLO",
                    frame_count,
                    detected_frames
                )
            else:
                response = generate_response(
                    None,
                    0.0,
                    "YOLO",
                    frame_count,
                    detected_frames
                )
            
            if response_format in ["JSON", "Both"]:
                st.code(json.dumps(response, indent=2), language="json")
            
            if response_format in ["Plain Text", "Both"]:
                st.text(format_response_text(response))


# -------------------------------
# SUPER SMOOTH RTSP STREAM MODE
# -------------------------------
if input_type == "RTSP Stream":
    
    st.info("🔴 Enter your RTSP stream URL below for super smooth streaming")
    st.success("🎬 Optimized for VLC-like performance with separate capture and processing threads")
    
    # RTSP URL input
    rtsp_url = st.text_input("RTSP Stream URL", placeholder="rtsp://username:password@ip:port/stream")
    
    # Quick test button
    if rtsp_url and st.button("🔌 Test RTSP Connection"):
        with st.spinner("Testing RTSP connection..."):
            test_cap = cv2.VideoCapture(rtsp_url)
            test_cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            if test_cap.isOpened():
                ret, test_frame = test_cap.read()
                if ret and test_frame is not None:
                    st.success("✅ RTSP connection successful!")
                    st.image(test_frame, channels="BGR", use_container_width=True)
                else:
                    st.error("❌ Connected but no frames received")
            else:
                st.error("❌ Failed to connect to RTSP stream")
            test_cap.release()
    
    if rtsp_url:
        
        # Initialize super smooth processor
        processor = SuperSmoothRTSPProcessor(
            rtsp_url,
            max_frames=500,
            display_fps=fps_limit,
            process_fps=processing_fps,
            buffer_size=buffer_size,
            process_skip=processing_skip,
            use_tcp=use_tcp,
            use_hardware=use_hardware_accel
        )
        
        # Control buttons
        col1, col2 = st.columns([1, 1])
        with col1:
            start_btn = st.button("▶️ Start Detection")
        with col2:
            stop_btn = st.button("⏹️ Stop Detection")
        
        if start_btn:
            
            if not processor.start():
                st.error("❌ Failed to start RTSP processing")
            else:
                st.success("✅ Super smooth RTSP detection started!")
                st.info("📊 Capture and processing running in separate threads for smooth playback")
                
                # Create placeholders
                frame_placeholder = st.empty()
                info_placeholder = st.empty()
                stats_placeholder = st.empty()
                status_placeholder = st.empty()
                response_placeholder = st.empty()
                
                # Variables for display
                current_plate = "No Detection"
                current_conf = 0.0
                no_detection_count = 0
                last_frame_time = time.time()
                display_frames = 0
                actual_fps = 0
                last_response = None
                
                while processor.running:
                    try:
                        # Get frame from display queue (fast path)
                        frame = processor.get_frame()
                        
                        if frame is not None:
                            # Display frame
                            frame_placeholder.image(frame, channels="BGR", use_container_width=True)
                            
                            # Calculate actual display FPS
                            display_frames += 1
                            current_time = time.time()
                            if current_time - last_frame_time >= 1.0:
                                actual_fps = display_frames / (current_time - last_frame_time)
                                display_frames = 0
                                last_frame_time = current_time
                        
                        # Get detection results (slow path)
                        if not processor.result_queue.empty():
                            try:
                                result = processor.result_queue.get(timeout=0.01)
                                
                                if "done" in result:
                                    # Store final response
                                    if result.get('final_response'):
                                        last_response = result['final_response']
                                    break
                                
                                if result.get('plate_text'):
                                    current_plate = result['plate_text']
                                    current_conf = result['avg_conf']
                                    no_detection_count = 0
                                    
                                    # Store response
                                    if result.get('response'):
                                        last_response = result['response']
                                else:
                                    no_detection_count += 1
                                
                                # Update info display
                                with info_placeholder.container():
                                    cols = st.columns(4)
                                    with cols[0]:
                                        st.metric("🚗 Current Plate", current_plate)
                                    with cols[1]:
                                        st.metric("🎯 Confidence", f"{current_conf:.2f}")
                                    with cols[2]:
                                        st.metric("📊 Display FPS", f"{actual_fps:.1f}")
                                    with cols[3]:
                                        st.metric("📈 Detections", result.get('detected_frames', 0))
                                
                            except queue.Empty:
                                pass
                        
                        # Update status
                        with stats_placeholder.container():
                            progress = min(processor.frame_count / 500, 1.0)
                            st.progress(progress)
                            st.caption(f"📡 Processing: {processor.frame_count}/500 frames | 🔍 Detections: {processor.detected_frames}")
                        
                        # Show status message if no detection
                        if no_detection_count > 20:
                            with status_placeholder.container():
                                st.warning(f"⚠️ No plate detected for {no_detection_count} frames")
                        
                        # Show live response if enabled
                        if show_response and last_response:
                            with response_placeholder.container():
                                st.subheader("📤 Live Detection Response")
                                
                                if response_format in ["JSON", "Both"]:
                                    st.code(json.dumps(last_response, indent=2), language="json")
                                
                                if response_format in ["Plain Text", "Both"]:
                                    st.text(format_response_text(last_response))
                        
                        # Small sleep for smooth UI
                        time.sleep(0.005)
                        
                    except Exception as e:
                        st.error(f"❌ Error: {str(e)}")
                        processor.stop()
                        break
                
                # Stop processor
                processor.stop()
                
                # Show final results
                st.success("✅ Stream processing completed!")
                
                # Display results
                col1, col2 = st.columns(2)
                with col1:
                    st.subheader("🚗 Final Stable Plate Result")
                    plate_to_show = processor.stable_plate if processor.stable_plate else "No Plate Detected"
                    st.write(f"### {plate_to_show}")
                    
                    if processor.stable_plate != "No Plate Detected":
                        freq = processor.plate_history.count(processor.stable_plate) if processor.plate_history else 0
                        conf = (freq / len(processor.plate_history)) * 100 if processor.plate_history else 0
                        st.write(f"Confidence: {conf:.1f}%")
                
                with col2:
                    st.subheader("📊 Detection Statistics")
                    st.write(f"**Total Frames Processed:** {processor.frame_count}")
                    st.write(f"**Frames With Detection:** {processor.detected_frames}")
                    st.write(f"**Detection Rate:** {processor.detection_rate:.2f}%")
                    st.write(f"**Unique Plates Detected:** {len(set(processor.plate_history))}")
                
                # Show final response
                if show_response:
                    st.subheader("📤 Final Detection Response")
                    
                    # Use stored final response or generate new one
                    if last_response is None:
                        if processor.stable_plate != "No Plate Detected":
                            last_response = generate_response(
                                processor.stable_plate,
                                processor.detection_rate / 100.0,
                                "YOLO",
                                processor.frame_count,
                                processor.detected_frames
                            )
                        else:
                            last_response = generate_response(
                                None,
                                0.0,
                                "YOLO",
                                processor.frame_count,
                                processor.detected_frames
                            )
                    
                    if response_format in ["JSON", "Both"]:
                        st.code(json.dumps(last_response, indent=2), language="json")
                    
                    if response_format in ["Plain Text", "Both"]:
                        st.text(format_response_text(last_response))
                
                # Plate history
                if processor.plate_history:
                    st.subheader("📋 Plate Detection History (Top 10)")
                    plate_counter = Counter(processor.plate_history)
                    top_plates = plate_counter.most_common(10)
                    
                    for plate, count in top_plates:
                        percentage = (count / len(processor.plate_history)) * 100
                        st.write(f"- **{plate}**: {count} times ({percentage:.1f}%)")
                        st.progress(percentage / 100)
                else:
                    st.warning("No plates detected in the stream")



