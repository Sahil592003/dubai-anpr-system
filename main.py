# =========================================================
# STANDARD LIBRARIES
# =========================================================
import asyncio
import base64
import logging
import os
import queue
import random
import re
import tempfile
import threading
import time
from collections import Counter, deque
from datetime import datetime
from queue import Empty, Queue
from typing import Any, Dict, List, Optional

# =========================================================
# THIRD-PARTY LIBRARIES
# =========================================================
import cv2
import numpy as np
from dotenv import load_dotenv
from ultralytics import YOLO

# =========================================================
# FASTAPI
# =========================================================
from fastapi import (
    FastAPI,
    File,
    HTTPException,
    Query,
    UploadFile,
    WebSocket,
    WebSocketDisconnect,
)
from fastapi.middleware.cors import CORSMiddleware

# =========================================================
# PROJECT VERSION
# =========================================================
__version__ = "1.0.0"

# =========================================================
# LOAD ENVIRONMENT VARIABLES
# =========================================================
load_dotenv()

# =========================================================
# LOGGING
# =========================================================
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)

logger = logging.getLogger(__name__)

# =========================================================
# APP CONFIG
# =========================================================
app = FastAPI(
    title="Dubai Number Plate Detection API",
    version=__version__
)

# CORS - Applied directly to app instead of router
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# =========================================================
# MODEL PATHS - Read from .env
# =========================================================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Get model paths from environment variables
PLATE_DETECTOR_PATH = os.getenv("MODEL_PATH", "models/license_plate_detector.pt")
OCR_MODEL_PATH = os.getenv("OCR_MODEL", "models/dubai_number_plate.pt")

# If paths are relative, make them absolute
if not os.path.isabs(PLATE_DETECTOR_PATH):
    PLATE_DETECTOR_PATH = os.path.join(BASE_DIR, PLATE_DETECTOR_PATH)
if not os.path.isabs(OCR_MODEL_PATH):
    OCR_MODEL_PATH = os.path.join(BASE_DIR, OCR_MODEL_PATH)

# =========================================================
# CONFIGURATION - Read from .env
# =========================================================
CONFIDENCE_THRESHOLD = float(os.getenv("CONFIDENCE_THRESHOLD", 0.25))
MIN_CONFIDENCE_FOR_RESPONSE = float(os.getenv("MIN_CONFIDENCE_FOR_RESPONSE", 0.85))

# Quality Settings - Read from environment variables
STREAM_WIDTH = int(os.getenv("STREAM_WIDTH", 1280))
STREAM_HEIGHT = int(os.getenv("STREAM_HEIGHT", 720))
JPEG_QUALITY = int(os.getenv("JPEG_QUALITY", 85))
CAPTURE_FPS = int(os.getenv("CAPTURE_FPS", 30))
STREAM_FPS = int(os.getenv("STREAM_FPS", 30))

# Server settings
HOST = os.getenv("HOST", "0.0.0.0")
PORT = int(os.getenv("PORT", 8000))

# Other configuration
USE_MORPHOLOGY = True
PLATE_PADDING = 15
MIN_PLATE_AREA = 1000
PROCESSING_SKIP = 3
MAX_FRAMES = 500

# -------------------------------
# UAE PLATE VALIDATION UTILITIES
# -------------------------------
def clean_plate_text(text):
    """Clean and normalize plate text"""
    if not text:
        return ""
    # Remove special characters
    text = re.sub(r'[^A-Z0-9]', '', text.upper())
    return text

# List of valid UAE Emirates
VALID_EMIRATES = [
    'DUBAI', 'ABU DHABI', 'SHARJAH', 'AJMAN', 'RAK', 
    'FUJAIRAH', 'UMM AL QUWAIN', 'RAS AL KHAIMAH'
]

# Map of abbreviated emirates
EMIRATE_MAP = {
    'DXB': 'DUBAI',
    'AUH': 'ABU DHABI',
    'SHJ': 'SHARJAH',
    'AJM': 'AJMAN',
    'RKT': 'RAK',
    'FUJ': 'FUJAIRAH',
    'UAQ': 'UMM AL QUWAIN'
}

def is_valid_uae_plate_format(text):
    """
    STRICT Validation: Only returns True if text matches EXACT UAE plate format with Emirate
    Returns: (is_valid, formatted_text, reason)
    """
    if not text:
        return False, "", "Empty text"
    
    # Remove extra spaces and clean
    text = text.strip().upper()
    original_text = text
    
    # Check if text contains an emirate name
    has_emirate = False
    emirate_found = None
    
    # Check for full emirate names
    for emirate in VALID_EMIRATES:
        if emirate in text:
            has_emirate = True
            emirate_found = emirate
            break
    
    # Check for abbreviated emirates
    if not has_emirate:
        for abbr, full in EMIRATE_MAP.items():
            if abbr in text:
                has_emirate = True
                emirate_found = full
                text = text.replace(abbr, full)
                break
    
    # STRICT RULE: Must have an emirate name to be valid
    if not has_emirate:
        return False, original_text, "Missing Emirate name (e.g., DUBAI, ABU DHABI, etc.)"
    
    # After replacing emirate, clean the rest
    # Remove the emirate from text to check remaining parts
    remaining = text.replace(emirate_found, '').strip()
    
    # Extract letters and numbers from remaining
    letters = re.findall(r'[A-Z]', remaining)
    numbers = re.findall(r'\d+', remaining)
    
    # Must have at least one letter and one number (UAE plates have both)
    if not letters:
        return False, original_text, "Missing letter(s) on plate"
    
    if not numbers:
        return False, original_text, "Missing number(s) on plate"
    
    # Combine letters and numbers
    letter_str = ''.join(letters)
    number_str = ''.join(numbers)
    
    # Check letter count (UAE plates typically have 1-3 letters)
    if len(letter_str) > 3:
        return False, original_text, f"Too many letters ({len(letter_str)}). Max 3 allowed"
    
    # Check number count (UAE plates typically have 1-5 numbers)
    if len(number_str) > 5:
        return False, original_text, f"Too many numbers ({len(number_str)}). Max 5 allowed"
    
    # Format the plate properly
    formatted = f"{emirate_found} {letter_str} {number_str}"
    
    return True, formatted, "Valid UAE plate format"


def is_valid_uae_plate_components(emirate, letters, numbers):
    """Validate UAE plate components"""
    # Must have emirate
    if not emirate:
        return False, "Missing Emirate name"
    
    # Must have letters
    if not letters:
        return False, "Missing letter(s)"
    
    # Must have numbers
    if not numbers:
        return False, "Missing number(s)"
    
    # Check if emirate is valid
    emirate_upper = emirate.upper()
    if emirate_upper not in VALID_EMIRATES:
        # Check if it's an abbreviated emirate
        if emirate_upper in EMIRATE_MAP:
            emirate_upper = EMIRATE_MAP[emirate_upper]
        else:
            return False, f"Invalid emirate: {emirate}"
    
    # Build plate string for validation
    letter_str = ''.join(letters)
    number_str = ''.join(numbers)
    plate_text = f"{emirate_upper} {letter_str} {number_str}"
    
    # Validate the complete plate
    is_valid, formatted, reason = is_valid_uae_plate_format(plate_text)
    return is_valid, reason


# =========================================================
# LOAD MODELS
# =========================================================
def load_models():
    """Load both models"""
    models = {}
    
    try:
        if os.path.exists(PLATE_DETECTOR_PATH):
            models['detector'] = YOLO(PLATE_DETECTOR_PATH)
            logger.info(f"✅ Plate Detector loaded from: {PLATE_DETECTOR_PATH}")
        else:
            logger.error(f"❌ Plate Detector not found at: {PLATE_DETECTOR_PATH}")
            models['detector'] = None
    except Exception as e:
        logger.error(f"❌ Error loading plate detector: {str(e)}")
        models['detector'] = None
    
    try:
        if os.path.exists(OCR_MODEL_PATH):
            models['reader'] = YOLO(OCR_MODEL_PATH)
            logger.info(f"✅ OCR Model loaded from: {OCR_MODEL_PATH}")
        else:
            logger.error(f"❌ OCR Model not found at: {OCR_MODEL_PATH}")
            models['reader'] = None
    except Exception as e:
        logger.error(f"❌ Error loading OCR model: {str(e)}")
        models['reader'] = None
    
    return models

models = load_models()

# Check if models loaded
if models['detector'] is None or models['reader'] is None:
    logger.warning("⚠️ One or more models failed to load.")

# -------------------------------
# STARTUP LOGS
# -------------------------------
logger.info("=" * 60)
logger.info("Dubai Number Plate Detection API Started")
logger.info(f"Version             : {__version__}")
logger.info(f"Detector Model      : {PLATE_DETECTOR_PATH}")
logger.info(f"OCR Model           : {OCR_MODEL_PATH}")
logger.info(f"Host                : {HOST}")
logger.info(f"Port                : {PORT}")
logger.info(f"Resolution          : {STREAM_WIDTH}x{STREAM_HEIGHT}")
logger.info(f"Stream FPS          : {STREAM_FPS}")
logger.info(f"JPEG Quality        : {JPEG_QUALITY}")
logger.info(f"Min Confidence      : {MIN_CONFIDENCE_FOR_RESPONSE}")
logger.info("=" * 60)

# -------------------------------
# CLASSIFICATION LOGIC
# -------------------------------
def classify_object(name):
    name_lower = name.lower()

    if name_lower == "null":
        return None

    if any(em in name_lower for em in [
        "dubai", "abudabi", "abudhabi", "ajman", "rak", "rasalkhaimah",
        "fujairah", "sharka", "sharjah", "am", "um", "umm", "uaq",
        "dub", "dxb", "auh", "shj", "ajm", "rkt", "fuj"
    ]):
        return "EMIRATE"

    if name.isdigit():
        return "NUMBER"

    if len(name) == 1 and name.isalpha():
        return "LETTER"

    return None


# -------------------------------
# FORMAT PLATE WITH STRICT VALIDATION
# -------------------------------
def format_plate(detections):
    emirate = ""
    letters = []
    numbers = []
    conf_scores = []

    detections = sorted(detections, key=lambda x: x[0])

    for x1, name, conf in detections:
        clean_name = name.replace("new_", "").replace("old_", "")
        category = classify_object(clean_name)

        if category == "EMIRATE":
            # Convert abbreviated emirates to full names
            emirate_upper = clean_name.upper()
            if emirate_upper in EMIRATE_MAP:
                emirate = EMIRATE_MAP[emirate_upper]
            else:
                # Check if it's already a full emirate name
                for valid_emirate in VALID_EMIRATES:
                    if emirate_upper in valid_emirate or valid_emirate in emirate_upper:
                        emirate = valid_emirate
                        break
                if not emirate:
                    emirate = emirate_upper
        elif category == "LETTER":
            letters.append(clean_name.upper())
            conf_scores.append(conf)
        elif category == "NUMBER":
            numbers.append(clean_name)
            conf_scores.append(conf)

    letter_part = "".join(letters) if letters else ""
    number_part = "".join(numbers) if numbers else ""

    # STRICT VALIDATION: Must have emirate, letters, and numbers
    is_valid, reason = is_valid_uae_plate_components(emirate, letters, numbers)
    
    if is_valid:
        # Format properly
        formatted_plate = f"{emirate} {letter_part} {number_part}"
        avg_conf = np.mean(conf_scores) if conf_scores else 0.0
        return formatted_plate, avg_conf, True
    
    # If not valid, try to reconstruct from combined text
    if emirate and (letter_part or number_part):
        combined = f"{emirate} {letter_part}{number_part}".strip()
        is_valid, formatted_plate, _ = is_valid_uae_plate_format(combined)
        if is_valid:
            avg_conf = np.mean(conf_scores) if conf_scores else 0.0
            return formatted_plate, avg_conf, True
    
    # Return as invalid
    avg_conf = np.mean(conf_scores) if conf_scores else 0.0
    return "", avg_conf, False


# -------------------------------
# EXTRACT DETECTIONS FROM READER
# -------------------------------
def extract_detections_from_reader(results):
    detections = []

    if results.boxes is None:
        return detections

    for box in results.boxes:
        cls_id = int(box.cls[0])
        conf = float(box.conf[0])
        x1 = float(box.xyxy[0][0])

        if conf < CONFIDENCE_THRESHOLD:
            continue

        class_name = models['reader'].names[cls_id]

        if class_name.lower() == "null":
            continue

        detections.append((x1, class_name, conf))

    return detections


# -------------------------------
# ENHANCE PLATE IMAGE
# -------------------------------
def enhance_plate_image(plate_img):
    try:
        if len(plate_img.shape) == 3:
            gray = cv2.cvtColor(plate_img, cv2.COLOR_BGR2GRAY)
        else:
            gray = plate_img
        
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
        enhanced = clahe.apply(gray)
        
        kernel = np.array([[-1,-1,-1],
                          [-1, 9,-1],
                          [-1,-1,-1]])
        sharpened = cv2.filter2D(enhanced, -1, kernel)
        
        enhanced_bgr = cv2.cvtColor(sharpened, cv2.COLOR_GRAY2BGR)
        return enhanced_bgr
    except:
        return plate_img


# -------------------------------
# TWO-STAGE PLATE DETECTION WITH VALIDATION
# -------------------------------
def detect_plate_two_stage(image, apply_morphology=True, padding=15, min_area=1000):
    if models['detector'] is None or models['reader'] is None:
        return None, None, None
    
    detector_results = models['detector'](image, verbose=False)[0]
    
    if detector_results.boxes is None or len(detector_results.boxes) == 0:
        return None, None, None
    
    plate_detections = []
    plate_crops = []
    
    for box in detector_results.boxes:
        x1, y1, x2, y2 = map(int, box.xyxy[0])
        conf = float(box.conf[0])
        
        plate_area = (x2 - x1) * (y2 - y1)
        if plate_area < min_area:
            continue
        
        x1 = max(0, x1 - padding)
        y1 = max(0, y1 - padding)
        x2 = min(image.shape[1], x2 + padding)
        y2 = min(image.shape[0], y2 + padding)
        
        plate_crop = image[y1:y2, x1:x2]
        if plate_crop.size == 0:
            continue
        
        if apply_morphology:
            plate_crop = enhance_plate_image(plate_crop)
        
        plate_crops.append((plate_crop, (x1, y1, x2, y2), conf))
        plate_detections.append((x1, y1, x2, y2, conf))
    
    if not plate_crops:
        return None, None, None
    
    all_detections = []
    annotated_image = image.copy()
    
    for plate_crop, bbox, detector_conf in plate_crops:
        h, w = plate_crop.shape[:2]
        if w > 0 and h > 0:
            scale = max(320 / w, 100 / h)
            new_w = int(w * scale)
            new_h = int(h * scale)
            plate_crop_resized = cv2.resize(plate_crop, (new_w, new_h))
        else:
            plate_crop_resized = plate_crop
        
        reader_results = models['reader'](plate_crop_resized, verbose=False)[0]
        detections = extract_detections_from_reader(reader_results)
        
        if detections:
            plate_text, avg_conf, is_valid = format_plate(detections)
            
            # Only add if valid and has content
            if plate_text and is_valid:
                all_detections.append({
                    'plate_text': plate_text,
                    'confidence': avg_conf,
                    'bbox': bbox,
                    'detector_conf': detector_conf,
                    'is_valid_uae_format': is_valid
                })
                
                x1, y1, x2, y2 = bbox
                cv2.rectangle(annotated_image, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv2.putText(annotated_image, f"{plate_text} ({avg_conf:.2f})", 
                           (x1, y1-10), cv2.FONT_HERSHEY_SIMPLEX, 
                           0.6, (0, 255, 0), 2)
    
    return all_detections, annotated_image, detector_results


# -------------------------------
# GENERATE RESPONSE WITH VALIDATION
# -------------------------------
def generate_response(plate_text, confidence, detection_method="YOLO", frame_count=0, total_detections=0, is_valid=True):
    response = {
        "status": "success" if plate_text else "no_detection",
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "plate": {
            "text": plate_text if plate_text else "No Plate Detected",
            "confidence": round(confidence, 2) if plate_text else 0.0,
            "method": detection_method,
            "is_valid_uae_format": is_valid
        },
        "statistics": {
            "frames_processed": frame_count,
            "total_detections": total_detections
        }
    }
    
    if plate_text:
        parts = plate_text.split()
        if len(parts) >= 3:
            response["plate"]["emirate"] = parts[0]
            response["plate"]["letters"] = parts[1]
            response["plate"]["numbers"] = parts[2]
        elif len(parts) == 2:
            if parts[0] in VALID_EMIRATES:
                response["plate"]["emirate"] = parts[0]
                response["plate"]["numbers"] = parts[1]
            else:
                response["plate"]["letters"] = parts[0]
                response["plate"]["numbers"] = parts[1]
        elif len(parts) == 1:
            if parts[0].isdigit():
                response["plate"]["numbers"] = parts[0]
            else:
                response["plate"]["letters"] = parts[0]
    
    return response


# =========================================================
# ULTRA SMOOTH RTSP STREAMING CLASS (HIGH QUALITY)
# =========================================================
class UltraSmoothRTSPStreamer:
    """Lightweight RTSP streamer with detection - optimized for VLC-like smooth playback with high quality"""
    
    def __init__(self, rtsp_url, stream_id=None):
        self.rtsp_url = rtsp_url
        self.stream_id = stream_id or rtsp_url.replace('/', '_').replace(':', '_')
        
        # Smooth streaming queues
        self.frame_buffer = deque(maxlen=3)
        self.frame_queue = Queue(maxsize=5)
        self.detection_queue = Queue(maxsize=5)
        
        self.running = True
        self.cap = None
        self.last_frame = None
        self.lock = threading.Lock()
        self.cap_lock = threading.Lock()
        self.reconnect_count = 0
        self.max_reconnects = None
        
        # Optimized timing for smooth playback
        self.last_frame_time = 0
        self.last_web_send_time = 0
        self.web_send_interval = 1.0 / STREAM_FPS
        
        self._first_frame_received = False
        self.consecutive_errors = 0
        self.max_consecutive_errors = 5
        
        # Detection history
        self.plate_history = []
        self.detected_frames = 0
        self.frame_count = 0
        self.stable_plate = "No Plate Detected"
        self.high_confidence_count = 0
        self.latest_response = None
        self.final_response = None
        self.valid_detections = []  # Track only valid UAE plate detections
        
        # Start threads
        threading.Thread(target=self._capture_loop, daemon=True, name=f"CaptureThread_{self.stream_id}").start()
        threading.Thread(target=self._detection_loop, daemon=True, name=f"DetectionThread_{self.stream_id}").start()
        
        logger.info(f"[{self.stream_id}] Initialized ultra-smooth stream with detection for {rtsp_url}")

    # =====================================================
    # SAFE CV2 PROPERTY SETTER
    # =====================================================
    def _set_cv2_property_safe(self, prop_id, value):
        try:
            if hasattr(cv2, prop_id):
                self.cap.set(getattr(cv2, prop_id), value)
                return True
        except:
            pass
        return False

    # =====================================================
    # CONNECT RTSP (OPTIMIZED FOR HIGH QUALITY)
    # =====================================================
    def _connect(self):
        with self.cap_lock:
            try:
                if self.cap is not None:
                    self.cap.release()
                time.sleep(0.2)
                
                os.environ['OPENCV_FFMPEG_CAPTURE_OPTIONS'] = 'rtsp_transport;tcp|fflags;nobuffer|flags;low_delay'
                self.cap = cv2.VideoCapture(self.rtsp_url, cv2.CAP_FFMPEG)
                
                if not self.cap.isOpened():
                    return False
                
                # HIGH QUALITY SETTINGS
                self._set_cv2_property_safe('CAP_PROP_BUFFERSIZE', 1)
                self._set_cv2_property_safe('CAP_PROP_FPS', CAPTURE_FPS)
                self._set_cv2_property_safe('CAP_PROP_FRAME_WIDTH', STREAM_WIDTH)
                self._set_cv2_property_safe('CAP_PROP_FRAME_HEIGHT', STREAM_HEIGHT)
                
                # Try to set higher quality if available
                self._set_cv2_property_safe('CAP_PROP_FOURCC', cv2.VideoWriter_fourcc(*'MJPG'))
                
                ret, test_frame = self.cap.read()
                if ret and test_frame is not None:
                    with self.lock:
                        self.last_frame = test_frame.copy()
                        self._first_frame_received = True
                    
                    logger.info(f"[{self.stream_id}] ✓ RTSP connected (ultra-smooth mode) - Resolution: {STREAM_WIDTH}x{STREAM_HEIGHT}")
                    self.reconnect_count = 0
                    return True
                else:
                    self.cap.release()
                    return False

            except Exception as e:
                logger.error(f"[{self.stream_id}] RTSP Connection Error: {e}")
                if self.cap:
                    self.cap.release()
                self.cap = None
                return False

    # =====================================================
    # CAPTURE LOOP (HIGH QUALITY)
    # =====================================================
    def _capture_loop(self):
        consecutive_failures = 0
        max_consecutive_failures = 10
        last_frame_time = 0
        min_frame_interval = 1.0 / CAPTURE_FPS
        
        while self.running:
            try:
                current_time = time.time()
                if current_time - last_frame_time < min_frame_interval:
                    time.sleep(0.001)
                    continue
                
                if self.cap is None or not self.cap.isOpened():
                    if self.max_reconnects is not None and self.reconnect_count >= self.max_reconnects:
                        logger.warning(f"[{self.stream_id}] Max reconnection attempts reached. Stopping.")
                        self.running = False
                        break
                    
                    if not self._connect():
                        self.reconnect_count += 1
                        sleep_time = min(2 ** min(self.reconnect_count, 10), 30) + random.uniform(0, 1)
                        time.sleep(sleep_time)
                        continue
                
                with self.cap_lock:
                    if self.cap and self.cap.isOpened():
                        ret, frame = self.cap.read()
                    else:
                        ret, frame = False, None
                
                if ret and frame is not None:
                    consecutive_failures = 0
                    self.consecutive_errors = 0
                    last_frame_time = current_time
                    self.frame_count += 1
                    
                    # Only resize if frame is larger than desired (maintain high quality)
                    if frame.shape[1] > STREAM_WIDTH or frame.shape[0] > STREAM_HEIGHT:
                        frame = cv2.resize(frame, (STREAM_WIDTH, STREAM_HEIGHT))
                    
                    with self.lock:
                        self.last_frame = frame.copy()
                        if not self._first_frame_received:
                            self._first_frame_received = True
                    
                    if len(self.frame_buffer) >= 3:
                        self.frame_buffer.popleft()
                    self.frame_buffer.append(frame)
                    
                    try:
                        if self.frame_queue.full():
                            self.frame_queue.get_nowait()
                        self.frame_queue.put_nowait(frame.copy())
                    except queue.Full:
                        pass
                    
                else:
                    consecutive_failures += 1
                    if consecutive_failures >= max_consecutive_failures:
                        logger.warning(f"[{self.stream_id}] Too many consecutive failures, reconnecting...")
                        with self.cap_lock:
                            if self.cap:
                                self.cap.release()
                            self.cap = None
                        consecutive_failures = 0
                        time.sleep(1)
                
                time.sleep(0.001)
                
            except Exception as e:
                logger.error(f"[{self.stream_id}] Capture Error: {e}")
                consecutive_failures += 1
                time.sleep(0.1)

    # =====================================================
    # DETECTION LOOP WITH STRICT VALIDATION
    # =====================================================
    def _detection_loop(self):
        frame_skip_counter = 0
        
        while self.running:
            try:
                try:
                    frame = self.frame_queue.get(timeout=0.033)
                except queue.Empty:
                    continue
                
                frame_skip_counter += 1
                if frame_skip_counter % PROCESSING_SKIP != 0:
                    continue
                
                try:
                    detections, annotated_frame, _ = detect_plate_two_stage(
                        frame,
                        apply_morphology=USE_MORPHOLOGY,
                        padding=PLATE_PADDING,
                        min_area=MIN_PLATE_AREA
                    )
                    
                    if detections:
                        for det in detections:
                            plate_text = det['plate_text']
                            avg_conf = det['confidence']
                            is_valid = det.get('is_valid_uae_format', False)
                            
                            # ONLY track valid UAE plates (must have emirate, letters, numbers)
                            if is_valid and plate_text:
                                self.plate_history.append(plate_text)
                                self.valid_detections.append(plate_text)
                                self.detected_frames += 1
                                
                                # Generate response
                                response = generate_response(
                                    plate_text, 
                                    avg_conf, 
                                    "YOLO",
                                    self.frame_count,
                                    self.detected_frames,
                                    is_valid
                                )
                                self.final_response = response
                                
                                # Only send if confidence is high enough AND plate is valid
                                if avg_conf >= MIN_CONFIDENCE_FOR_RESPONSE:
                                    self.latest_response = response
                                    self.high_confidence_count += 1
                                    
                                    try:
                                        if self.detection_queue.full():
                                            self.detection_queue.get_nowait()
                                        self.detection_queue.put_nowait({
                                            "plate_text": plate_text,
                                            "avg_conf": avg_conf,
                                            "response": response,
                                            "high_confidence": True,
                                            "is_valid_uae_format": True
                                        })
                                    except queue.Full:
                                        pass
                                
                except Exception as e:
                    logger.error(f"[{self.stream_id}] Detection error: {e}")
                    
            except Exception as e:
                logger.error(f"[{self.stream_id}] Detection loop error: {e}")
                time.sleep(0.1)
        
        # Final statistics - only count valid detections
        if self.valid_detections:
            self.stable_plate = Counter(self.valid_detections).most_common(1)[0][0]
            
            freq = self.valid_detections.count(self.stable_plate) if self.valid_detections else 0
            conf = (freq / len(self.valid_detections)) * 100 if self.valid_detections else 0
            final_conf = conf / 100.0
            
            if final_conf >= MIN_CONFIDENCE_FOR_RESPONSE:
                is_valid, formatted_plate, _ = is_valid_uae_plate_format(self.stable_plate)
                self.final_response = generate_response(
                    formatted_plate if is_valid else self.stable_plate,
                    final_conf,
                    "YOLO",
                    self.frame_count,
                    self.detected_frames,
                    is_valid
                )
            else:
                self.final_response = None
        else:
            self.stable_plate = "No Plate Detected"
            self.final_response = None

    # =====================================================
    # GET FRAME BASE64 (HIGH QUALITY)
    # =====================================================
    async def get_frame_base64(self):
        wait_attempts = 0
        while not self._first_frame_received and wait_attempts < 30:
            await asyncio.sleep(0.033)
            wait_attempts += 1
        
        current_time = time.time()
        
        with self.lock:
            frame_to_send = self.last_frame
            if frame_to_send is None:
                return None
            frame = frame_to_send.copy()
        
        if current_time - self.last_web_send_time >= self.web_send_interval:
            self.last_web_send_time = current_time
        
        try:
            # HIGH QUALITY JPEG ENCODING
            _, buffer = cv2.imencode(".jpg", frame, [
                cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY,
                cv2.IMWRITE_JPEG_OPTIMIZE, 1,
                cv2.IMWRITE_JPEG_PROGRESSIVE, 0
            ])
            return base64.b64encode(buffer).decode()
        except Exception as e:
            logger.error(f"[{self.stream_id}] Encode Error: {e}")
            return None
    
    def get_latest_detection(self):
        try:
            if not self.detection_queue.empty():
                return self.detection_queue.get_nowait()
        except queue.Empty:
            pass
        return None
    
    def is_stream_alive(self):
        with self.lock:
            return self._first_frame_received and self.consecutive_errors < self.max_consecutive_errors

    # =====================================================
    # STOP
    # =====================================================
    def stop(self):
        logger.info(f"[{self.stream_id}] Stopping stream...")
        self.running = False
        time.sleep(0.5)
        with self.cap_lock:
            if self.cap:
                self.cap.release()
            self.cap = None


# =========================================================
# ACTIVE STREAMS MANAGEMENT
# =========================================================
active_streams = {}
streams_lock = threading.Lock()

# =========================================================
# API ENDPOINTS
# =========================================================

# 1. HEALTH CHECK
@app.get("/")
@app.get("/health")
async def health_check():
    return {
        "status": "healthy",
        "service": "Dubai Number Plate Detection API",
        "version": __version__,
        "models_loaded": models['detector'] is not None and models['reader'] is not None,
        "active_streams": len(active_streams),
        "min_confidence_for_response": MIN_CONFIDENCE_FOR_RESPONSE,
        "streaming_fps": STREAM_FPS,
        "stream_resolution": f"{STREAM_WIDTH}x{STREAM_HEIGHT}",
        "jpeg_quality": JPEG_QUALITY,
        "uae_plate_validation": "strict_enabled",
        "host": HOST,
        "port": PORT,
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    }


# 2. IMAGE DETECTION
@app.post("/detect-image")
async def detect_image(file: UploadFile = File(...)):
    if models['detector'] is None or models['reader'] is None:
        raise HTTPException(status_code=503, detail="Models not loaded")
    
    try:
        file_bytes = await file.read()
        image = cv2.imdecode(np.frombuffer(file_bytes, np.uint8), 1)
        
        if image is None:
            raise HTTPException(status_code=400, detail="Invalid image")
        
        detections, annotated_frame, _ = detect_plate_two_stage(
            image,
            apply_morphology=USE_MORPHOLOGY,
            padding=PLATE_PADDING,
            min_area=MIN_PLATE_AREA
        )
        
        if detections:
            best_det = detections[0]
            is_high_confidence = best_det['confidence'] >= MIN_CONFIDENCE_FOR_RESPONSE
            is_valid_plate = best_det.get('is_valid_uae_format', False)
            
            response = generate_response(
                best_det['plate_text'],
                best_det['confidence'],
                "YOLO",
                1,
                len(detections),
                is_valid_plate
            )
            
            _, buffer = cv2.imencode('.jpg', annotated_frame, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
            img_base64 = base64.b64encode(buffer).decode('utf-8')
            
            return {
                **response,
                "annotated_image": img_base64,
                "high_confidence": is_high_confidence,
                "is_valid_uae_format": is_valid_plate,
                "min_confidence_required": MIN_CONFIDENCE_FOR_RESPONSE
            }
        
        return {
            "status": "no_detection",
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "plate": {"text": "No Plate Detected", "confidence": 0.0, "method": "YOLO", "is_valid_uae_format": False},
            "statistics": {"frames_processed": 1, "total_detections": 0},
            "detections": [],
            "high_confidence": False,
            "is_valid_uae_format": False,
            "min_confidence_required": MIN_CONFIDENCE_FOR_RESPONSE
        }
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# 3. VIDEO DETECTION
@app.post("/detect-video")
async def detect_video(file: UploadFile = File(...)):
    if models['detector'] is None or models['reader'] is None:
        raise HTTPException(status_code=503, detail="Models not loaded")
    
    try:
        temp_video = tempfile.NamedTemporaryFile(delete=False, suffix='.mp4')
        temp_video.write(await file.read())
        video_path = temp_video.name
        temp_video.close()
        
        cap = cv2.VideoCapture(video_path)
        
        plate_history = []
        valid_plate_history = []
        frame_count = 0
        detected_frames = 0
        high_confidence_detections = []
        valid_detections = []
        
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
            
            detections, annotated_frame, _ = detect_plate_two_stage(
                frame,
                apply_morphology=USE_MORPHOLOGY,
                padding=PLATE_PADDING,
                min_area=MIN_PLATE_AREA
            )
            
            if detections:
                for det in detections:
                    plate_text = det['plate_text']
                    confidence = det['confidence']
                    is_valid = det.get('is_valid_uae_format', False)
                    
                    plate_history.append(plate_text)
                    detected_frames += 1
                    
                    if is_valid:
                        valid_plate_history.append(plate_text)
                        valid_detections.append(plate_text)
                    
                    if confidence >= MIN_CONFIDENCE_FOR_RESPONSE and is_valid:
                        high_confidence_detections.append(plate_text)
            
            frame_count += 1
        
        cap.release()
        
        try:
            os.unlink(video_path)
        except:
            pass
        
        # Use only valid detections for final result
        if valid_plate_history:
            stable_plate = Counter(valid_plate_history).most_common(1)[0][0]
            freq = valid_plate_history.count(stable_plate) if valid_plate_history else 0
            confidence = (freq / len(valid_plate_history)) * 100 if valid_plate_history else 0
            final_conf = confidence / 100.0
            is_high_confidence = final_conf >= MIN_CONFIDENCE_FOR_RESPONSE
            is_valid_plate = True
        else:
            stable_plate = "No Plate Detected"
            final_conf = 0
            is_high_confidence = False
            is_valid_plate = False
        
        detection_rate = (detected_frames / frame_count) * 100 if frame_count else 0
        valid_detection_rate = (len(valid_detections) / frame_count) * 100 if frame_count else 0
        
        response = {
            "status": "success" if stable_plate != "No Plate Detected" else "no_detection",
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "plate": {
                "text": stable_plate,
                "confidence": round(final_conf, 2),
                "method": "YOLO",
                "is_valid_uae_format": is_valid_plate
            },
            "statistics": {
                "total_frames": frame_count,
                "frames_with_detection": detected_frames,
                "detection_rate": round(detection_rate, 2),
                "valid_detection_rate": round(valid_detection_rate, 2),
                "high_confidence_detections": len(high_confidence_detections),
                "valid_detections": len(valid_detections)
            },
            "high_confidence": is_high_confidence,
            "is_valid_uae_format": is_valid_plate,
            "min_confidence_required": MIN_CONFIDENCE_FOR_RESPONSE
        }
        
        return response
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# 4. START RTSP STREAM
@app.post("/start-stream")
async def start_rtsp_stream(rtsp_url: str, stream_id: Optional[str] = None):
    if models['detector'] is None or models['reader'] is None:
        raise HTTPException(status_code=503, detail="Models not loaded")
    
    stream_key = stream_id or rtsp_url
    
    with streams_lock:
        if stream_key in active_streams:
            return {
                "status": "already_running",
                "stream_id": stream_key,
                "message": "Stream already running"
            }
        
        streamer = UltraSmoothRTSPStreamer(rtsp_url, stream_id=stream_key)
        active_streams[stream_key] = streamer
        
        return {
            "status": "success",
            "stream_id": stream_key,
            "message": "Stream started successfully (ultra-smooth mode with STRICT UAE validation)",
            "rtsp_url": rtsp_url,
            "streaming_fps": STREAM_FPS,
            "resolution": f"{STREAM_WIDTH}x{STREAM_HEIGHT}",
            "jpeg_quality": JPEG_QUALITY,
            "min_confidence_for_response": MIN_CONFIDENCE_FOR_RESPONSE,
            "uae_plate_validation": "strict_enabled"
        }


# 5. STOP RTSP STREAM
@app.post("/stop-stream")
async def stop_rtsp_stream(stream_id: str):
    with streams_lock:
        if stream_id not in active_streams:
            raise HTTPException(status_code=404, detail="Stream not found")
        
        streamer = active_streams[stream_id]
        streamer.stop()
        del active_streams[stream_id]
        
        return {
            "status": "success",
            "stream_id": stream_id,
            "message": "Stream stopped successfully"
        }


# 6. GET STREAM STATUS
@app.get("/stream-status/{stream_id}")
async def get_stream_status(stream_id: str):
    with streams_lock:
        if stream_id not in active_streams:
            raise HTTPException(status_code=404, detail="Stream not found")
        
        streamer = active_streams[stream_id]
        
        return {
            "status": "success",
            "stream_id": streamer.stream_id,
            "frames_processed": streamer.frame_count,
            "detections": streamer.detected_frames,
            "stable_plate": streamer.stable_plate,
            "high_confidence_detections": streamer.high_confidence_count,
            "valid_detections": len(streamer.valid_detections),
            "is_alive": streamer.is_stream_alive(),
            "min_confidence_required": MIN_CONFIDENCE_FOR_RESPONSE,
            "uae_plate_validation": "strict_enabled"
        }


# 7. GET ALL STREAMS
@app.get("/streams")
async def get_all_streams():
    with streams_lock:
        streams_info = {}
        for stream_id, streamer in active_streams.items():
            streams_info[stream_id] = {
                "stream_id": streamer.stream_id,
                "frames_processed": streamer.frame_count,
                "detections": streamer.detected_frames,
                "stable_plate": streamer.stable_plate,
                "high_confidence_detections": streamer.high_confidence_count,
                "valid_detections": len(streamer.valid_detections),
                "is_alive": streamer.is_stream_alive()
            }
        
        return {
            "status": "success",
            "total_streams": len(active_streams),
            "streams": streams_info,
            "min_confidence_required": MIN_CONFIDENCE_FOR_RESPONSE,
            "uae_plate_validation": "strict_enabled"
        }


# 8. GET LATEST DETECTION FROM STREAM
@app.get("/stream-detection/{stream_id}")
async def get_stream_detection(stream_id: str):
    with streams_lock:
        if stream_id not in active_streams:
            raise HTTPException(status_code=404, detail="Stream not found")
        
        streamer = active_streams[stream_id]
        
        return {
            "status": "success",
            "stream_id": stream_id,
            "latest_response": streamer.latest_response,
            "stable_plate": streamer.stable_plate,
            "high_confidence_detections": streamer.high_confidence_count,
            "valid_detections": len(streamer.valid_detections),
            "min_confidence_required": MIN_CONFIDENCE_FOR_RESPONSE
        }


# 9. GET FINAL RESULT FROM STREAM
@app.get("/stream-final/{stream_id}")
async def get_stream_final(stream_id: str):
    with streams_lock:
        if stream_id not in active_streams:
            raise HTTPException(status_code=404, detail="Stream not found")
        
        streamer = active_streams[stream_id]
        
        timeout = 60
        start_time = time.time()
        while streamer.running and time.time() - start_time < timeout:
            await asyncio.sleep(0.1)
        
        return {
            "status": "success",
            "stream_id": stream_id,
            "final_response": streamer.final_response,
            "stable_plate": streamer.stable_plate,
            "total_frames": streamer.frame_count,
            "total_detections": streamer.detected_frames,
            "high_confidence_detections": streamer.high_confidence_count,
            "valid_detections": len(streamer.valid_detections),
            "min_confidence_required": MIN_CONFIDENCE_FOR_RESPONSE
        }


# 10. WEBSOCKET FOR REAL-TIME STREAM
@app.websocket("/ws/stream")
async def websocket_stream(
    websocket: WebSocket,
    rtsp_url: str = Query(...),
    stream_id: Optional[str] = Query(None)
):
    await websocket.accept()
    
    stream_key = stream_id or rtsp_url
    
    logger.info(f"WebSocket connected (ultra-smooth with STRICT validation) → {rtsp_url} (ID: {stream_key})")
    logger.info(f"Stream settings: Resolution {STREAM_WIDTH}x{STREAM_HEIGHT}, FPS: {STREAM_FPS}, JPEG Quality: {JPEG_QUALITY}")
    
    with streams_lock:
        if stream_key in active_streams:
            streamer = active_streams[stream_key]
            logger.info(f"Reusing existing streamer for {stream_key}")
        else:
            streamer = UltraSmoothRTSPStreamer(rtsp_url, stream_id=stream_key)
            active_streams[stream_key] = streamer
            logger.info(f"Created new streamer for {stream_key}")
    
    try:
        frame_count = 0
        error_count = 0
        last_frame_time = 0
        frame_interval = 1.0 / STREAM_FPS
        
        while True:
            current_time = time.time()
            if current_time - last_frame_time < frame_interval:
                await asyncio.sleep(0.001)
                continue
            
            if not streamer.is_stream_alive():
                error_count += 1
                if error_count > 10:
                    await websocket.send_json({
                        "type": "error",
                        "message": f"Stream {stream_key} is not receiving data",
                        "stream_id": stream_key
                    })
                    error_count = 0
                await asyncio.sleep(0.5)
                continue
            
            frame_b64 = await streamer.get_frame_base64()
            detection_result = streamer.get_latest_detection()
            
            if frame_b64:
                response_data = {
                    "type": "frame",
                    "frame": frame_b64,
                    "stream_id": stream_key,
                    "timestamp": current_time,
                    "min_confidence_required": MIN_CONFIDENCE_FOR_RESPONSE,
                    "uae_plate_validation": "strict_enabled",
                    "resolution": f"{STREAM_WIDTH}x{STREAM_HEIGHT}",
                    "jpeg_quality": JPEG_QUALITY
                }
                
                if detection_result:
                    response_data["detection"] = detection_result.get("response")
                    response_data["plate_text"] = detection_result.get("plate_text")
                    response_data["confidence"] = detection_result.get("avg_conf")
                    response_data["high_confidence"] = detection_result.get("high_confidence", False)
                    response_data["is_valid_uae_format"] = detection_result.get("is_valid_uae_format", False)
                
                await websocket.send_json(response_data)
                frame_count += 1
                error_count = 0
                last_frame_time = current_time
                
                if frame_count % 60 == 0:
                    logger.info(f"[{stream_key}] Sent {frame_count} frames (ultra-smooth with STRICT validation) - Resolution: {STREAM_WIDTH}x{STREAM_HEIGHT}")
            else:
                await websocket.send_json({
                    "type": "heartbeat",
                    "stream_id": stream_key,
                    "frames_processed": streamer.frame_count,
                    "detections": streamer.detected_frames,
                    "high_confidence_detections": streamer.high_confidence_count,
                    "valid_detections": len(streamer.valid_detections),
                    "timestamp": current_time
                })
            
    except WebSocketDisconnect:
        logger.info(f"Client disconnected from {stream_key}")
    except Exception as e:
        logger.error(f"WebSocket Error for {stream_key}: {e}")
        import traceback
        traceback.print_exc()


# 11. VALIDATE PLATE FORMAT (Helper Endpoint)
@app.post("/validate-plate")
async def validate_plate(plate_text: str):
    """
    Validate a plate text against UAE format
    """
    is_valid, formatted, reason = is_valid_uae_plate_format(plate_text)
    
    return {
        "status": "success",
        "plate_text": plate_text,
        "is_valid": is_valid,
        "formatted": formatted if is_valid else None,
        "reason": reason,
        "min_confidence_required": MIN_CONFIDENCE_FOR_RESPONSE
    }


# 12. CLEANUP INACTIVE STREAMS
@app.post("/cleanup")
async def cleanup_streams():
    to_remove = []
    with streams_lock:
        for stream_key, streamer in active_streams.items():
            if not streamer.is_stream_alive() and streamer.reconnect_count > 5:
                streamer.stop()
                to_remove.append(stream_key)
        
        for stream_key in to_remove:
            del active_streams[stream_key]
    
    return {
        "status": "success",
        "removed": len(to_remove),
        "active": len(active_streams)
    }


# 13. GET PLATE FORMAT HELP
@app.get("/plate-formats")
async def get_plate_formats():
    return {
        "status": "success",
        "formats": [
            {"format": "DUBAI A 12345", "description": "Emirate + Single Letter + Numbers"},
            {"format": "DUBAI AB 12345", "description": "Emirate + Two Letters + Numbers"},
            {"format": "DUBAI ABC 12345", "description": "Emirate + Three Letters + Numbers"},
            {"format": "ABU DHABI A 12345", "description": "Emirate + Letter + Numbers"},
            {"format": "SHARJAH A 12345", "description": "Emirate + Letter + Numbers"}
        ],
        "validation_rules": [
            "MUST have an Emirate name (DUBAI, ABU DHABI, SHARJAH, AJMAN, RAK, FUJAIRAH, UMM AL QUWAIN)",
            "MUST have at least 1 letter",
            "MUST have at least 1 number",
            "Maximum 3 letters allowed",
            "Maximum 5 numbers allowed"
        ],
        "invalid_examples": [
            {"plate": "F 65022", "reason": "Missing Emirate name"},
            {"plate": "O 88921", "reason": "Missing Emirate name"},
            {"plate": "DUBAI 79983", "reason": "Missing letter(s)"}
        ],
        "min_confidence_required": MIN_CONFIDENCE_FOR_RESPONSE
    }


# 14. UPDATE STREAM QUALITY SETTINGS
@app.post("/update-quality")
async def update_quality(
    width: Optional[int] = None,
    height: Optional[int] = None,
    jpeg_quality: Optional[int] = None,
    stream_fps: Optional[int] = None
):
    """
    Update stream quality settings (runtime)
    """
    global STREAM_WIDTH, STREAM_HEIGHT, JPEG_QUALITY, STREAM_FPS
    
    if width:
        STREAM_WIDTH = width
    if height:
        STREAM_HEIGHT = height
    if jpeg_quality:
        JPEG_QUALITY = min(100, max(1, jpeg_quality))
    if stream_fps:
        STREAM_FPS = min(60, max(5, stream_fps))
    
    return {
        "status": "success",
        "updated_settings": {
            "width": STREAM_WIDTH,
            "height": STREAM_HEIGHT,
            "jpeg_quality": JPEG_QUALITY,
            "stream_fps": STREAM_FPS
        },
        "message": "Quality settings updated. Restart streams for changes to take effect."
    }


# -------------------------------
# MAIN
# -------------------------------
if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host=HOST, port=PORT)