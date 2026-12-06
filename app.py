import os, math, time, html, base64, threading, collections

import streamlit as st

st.set_page_config(page_title="FallWatch", page_icon="🚨", layout="wide")

# Show the loading screen first. The heavy imports below (torch, OpenCV, YOLO) take several
# seconds on a cold start, so it must be drawn before them, as soon as the site opens.
first_load = "model_ready" not in st.session_state
loader = st.empty()
if first_load:
    loader.markdown("""<style>
html,body,.stApp,[data-testid="stAppViewContainer"]{background:#0D1620!important}
[data-testid="stHeader"]{background:transparent}
[data-testid="stStatusWidget"]{display:none}
.fw-loader{position:fixed;inset:0;z-index:99999;display:flex;align-items:center;justify-content:center;background:#0D1620;color:#E8EEF3;font:500 clamp(20px,2.6vw,28px) 'Bricolage Grotesque',system-ui,sans-serif;letter-spacing:.01em}
.fw-loader .dots{display:inline-block;width:1.4em;text-align:left;color:#4FC3C3}
.fw-loader .dots span{opacity:0;animation:fwdot 1.4s infinite}
.fw-loader .dots span:nth-child(2){animation-delay:.25s}
.fw-loader .dots span:nth-child(3){animation-delay:.5s}
@keyframes fwdot{0%,15%{opacity:0}40%,80%{opacity:1}100%{opacity:0}}
</style><div class='fw-loader' role='status' aria-live='polite'><div>Model is loading<span class='dots'><span>.</span><span>.</span><span>.</span></span></div></div>""",
                    unsafe_allow_html=True)
else:
    st.markdown("<style>[data-testid='stStatusWidget']{display:none}</style>", unsafe_allow_html=True)

import av
import requests
import cv2
import cvzone
from streamlit_webrtc import webrtc_streamer, VideoProcessorBase
from ultralytics import YOLO

# ---- Fall detection parameters (same as main.py) ----
ASPECT_RATIO_THRESHOLD = 1.6
CONFIDENCE_THRESHOLD = 60
FALL_CONFIRMATION_THRESHOLD = 1
TIME_WINDOW = 1.5
EMAIL_COOLDOWN = 60
SAMPLE_VIDEO = "fall.mp4"
IMGSZ = 416       # sample video model size (lower is faster)
VIDEO_STRIDE = 3  # sample clip: analyse every 3rd frame (about 8 per second of video)
LIVE_IMGSZ = 416  # live camera model size: smaller keeps the picture close to real time


# ---- Secrets: set these in the host's secret settings, never in code ----
def secret(name):
    v = os.environ.get(name)
    if v:
        return v
    try:
        return st.secrets[name]
    except Exception:
        return None


# Resend: RESEND_API_KEY is required. FROM_EMAIL defaults to Resend's test sender.
MAIL = {"RESEND_API_KEY": secret("RESEND_API_KEY"),
        "FROM_EMAIL": secret("FROM_EMAIL") or "onboarding@resend.dev"}
ICE = [{"urls": ["stun:stun.l.google.com:19302"]}]
if secret("TURN_URL"):
    ICE.append({"urls": [secret("TURN_URL")], "username": secret("TURN_USER"),
                "credential": secret("TURN_PASS")})
RTC = {"iceServers": ICE}


# ---- Person tracking (from main.py) ----
class PersonTracker:
    def __init__(self, max_history=30, clock=None):
        self.clock = clock or time.time
        self.persons = {}
        self.max_history = max_history
        self.next_id = 0
        self.fallen_persons = set()

    def _new(self, box, conf, cx, cy):
        self.persons[self.next_id] = {
            'positions': [(cx, cy, self.clock())], 'boxes': [(box, conf)],
            'fall_confirmation': 0, 'last_seen': self.clock()}
        self.next_id += 1

    def update(self, detections, fps=None):
        # At low frame rates a person moves farther between frames, so allow a wider match
        md = 150 if not fps else min(450, 150 * max(1, 8 / max(fps, 1)))
        if not self.persons:
            for box, conf in detections:
                x1, y1, x2, y2 = box
                self._new(box, conf, (x1 + x2) // 2, (y1 + y2) // 2)
            return

        matched_ids = set()
        unmatched = []
        for box, conf in detections:
            x1, y1, x2, y2 = box
            cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
            best_id, min_dist = None, float('inf')
            for pid, data in self.persons.items():
                if pid in matched_ids:
                    continue
                if self.clock() - data['last_seen'] > 2.0:
                    continue
                lx, ly, _ = data['positions'][-1]
                dist = math.sqrt((cx - lx) ** 2 + (cy - ly) ** 2)
                if dist < min_dist and dist < md:
                    min_dist, best_id = dist, pid
            if best_id is not None:
                p = self.persons[best_id]
                p['positions'].append((cx, cy, self.clock()))
                p['boxes'].append((box, conf))
                p['last_seen'] = self.clock()
                if len(p['positions']) > self.max_history:
                    p['positions'].pop(0)
                if len(p['boxes']) > self.max_history:
                    p['boxes'].pop(0)
                matched_ids.add(best_id)
            else:
                unmatched.append((box, conf, cx, cy))

        for box, conf, cx, cy in unmatched:
            self._new(box, conf, cx, cy)

        for pid in list(self.persons.keys()):
            if self.clock() - self.persons[pid]['last_seen'] > 5.0:
                self.fallen_persons.discard(pid)
                del self.persons[pid]

    def detect_falls(self, fps=None):
        # Keep at least ~4 frames inside the motion window, even when the frame rate is low
        win = TIME_WINDOW if not fps else max(TIME_WINDOW, 4 / max(fps, 0.5))
        newly_fallen = []
        for pid, data in self.persons.items():
            if len(data['positions']) < 3 or pid in self.fallen_persons:
                continue
            (x1, y1, x2, y2), _ = data['boxes'][-1]
            aspect_ratio = (x2 - x1) / max(1, y2 - y1)

            positions = data['positions']
            times = [p[2] for p in positions[-5:] if self.clock() - p[2] < win]
            y_positions = [p[1] for p in positions[-5:] if self.clock() - p[2] < win]

            aspect_ratio_check = aspect_ratio > ASPECT_RATIO_THRESHOLD
            movement_check = False
            position_check = False
            if len(y_positions) >= 3:
                y_velocity = (y_positions[-1] - y_positions[0]) / max(0.1, times[-1] - times[0])
                movement_check = y_velocity > 50
                frame_height = 740
                position_check = y_positions[-1] > frame_height * 0.7

            is_fallen = aspect_ratio_check and (position_check or movement_check)
            if is_fallen:
                data['fall_confirmation'] += 1
                if data['fall_confirmation'] >= FALL_CONFIRMATION_THRESHOLD and pid not in self.fallen_persons:
                    self.fallen_persons.add(pid)
                    newly_fallen.append(pid)
            else:
                data['fall_confirmation'] = max(0, data['fall_confirmation'] - 1)
        return newly_fallen, list(self.fallen_persons)

    def active_count(self):
        """People seen in the last second (not stale tracks waiting to expire)."""
        return sum(1 for d in self.persons.values() if self.clock() - d['last_seen'] <= 1.0)


# ---- Email (Resend API, key comes from secrets) ----
def log(events, text):
    events.append((time.strftime("%H:%M:%S"), text))


def missing_secrets(mail):
    return [k for k in ("RESEND_API_KEY",) if not mail[k]]


def deliver(payload, mail):
    """Send now through Resend and return (ok, message), so failures are visible."""
    try:
        r = requests.post("https://api.resend.com/emails", json=payload, timeout=20,
                          headers={"Authorization": "Bearer " + mail["RESEND_API_KEY"]})
    except Exception as e:
        return False, f"Email sending failed: {e}"
    if r.status_code in (200, 201):
        return True, "Email sent. Check the inbox and spam folder."
    try:
        detail = r.json().get("message", r.text)
    except Exception:
        detail = r.text
    if r.status_code == 401:
        return False, "Resend rejected the API key. Check RESEND_API_KEY."
    if r.status_code == 403:
        return False, ("Resend refused it: " + str(detail) + ". Until you verify a domain, "
                       "Resend only sends to the email address of your own Resend account.")
    return False, f"Email failed ({r.status_code}): {detail}"


def _send_email(payload, mail, events):
    log(events, deliver(payload, mail)[1])


def build_payload(to_email, mail, frame=None, test=False):
    if test:
        body = "This is a test alert from FallWatch. If you can read this, email alerts work."
    else:
        body = ("⚠️ FALL DETECTION ALERT ⚠️\n\n"
                "The fall detection system has detected a potential fall.\n\n"
                "Time of detection: " + time.strftime("%Y-%m-%d %H:%M:%S") + "\n\n"
                "This is an automated message. Please check on the monitored person immediately.")
    payload = {"from": "FallWatch <" + mail["FROM_EMAIL"] + ">", "to": [to_email],
               "subject": ("Test: " if test else "") + "⚠️ URGENT: Fall Detection Alert",
               "text": body}
    if frame is not None:
        ok, buf = cv2.imencode('.jpg', frame)
        if ok:
            payload["attachments"] = [{"filename": "fall_detection.jpg",
                                       "content": base64.b64encode(buf.tobytes()).decode()}]
    return payload


def send_email(to_email, mail, events, frame=None):
    """Returns True once the request is handled (sent or explained in the log)."""
    if missing_secrets(mail):
        log(events, "No API key present to send email. Detection still works.")
        return True
    if not to_email:
        log(events, "No alert email saved, so no email was sent")
        return True
    payload = build_payload(to_email, mail, frame)
    threading.Thread(target=_send_email, args=(payload, mail, events), daemon=True).start()
    log(events, "Fall notification triggered")
    return True


# ---- Drawing (from main.py) ----
def draw_fall_detection_ui(frame, tracker, fallen_ids, video_mode):
    for pid, data in tracker.persons.items():
        if tracker.clock() - data['last_seen'] > 1.0:
            continue
        (x1, y1, x2, y2), conf = data['boxes'][-1]
        width, height = x2 - x1, y2 - y1
        if pid in fallen_ids:
            color = (0, 0, 255)
        elif data['fall_confirmation'] > 0:
            color = (0, 165, 255)
        else:
            color = (0, 255, 0)
        cvzone.cornerRect(frame, [x1, y1, width, height], l=30, rt=5, colorR=color, colorC=color)
        cvzone.putTextRect(frame, f'Person #{pid} {math.ceil(conf * 100)}%', [x1, y1 - 10],
                           thickness=2, scale=1.5, colorR=color)
        cvzone.putTextRect(frame, f"AR {width / max(1, height):.2f}", [x1, y2 + 70], scale=1, thickness=1)
        if pid in fallen_ids:
            cvzone.putTextRect(frame, "FALL DETECTED", [x1, y2 + 30], scale=1.5, thickness=2,
                               colorR=(0, 0, 255))
        elif data['fall_confirmation'] > 0:
            cvzone.putTextRect(frame, f"Potential Fall ({data['fall_confirmation']}/{FALL_CONFIRMATION_THRESHOLD})",
                               [x1, y2 + 30], scale=1.5, thickness=2, colorR=(0, 165, 255))
    if fallen_ids:
        text = f"FALL DETECTED: {len(fallen_ids)} person(s)!"
        size = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 1.5, 3)[0]
        cv2.putText(frame, text, ((frame.shape[1] - size[0]) // 2, 80),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 0, 255), 3)
    cvzone.putTextRect(frame, f"People tracked: {tracker.active_count()}", [20, 40], scale=1.2, thickness=2)
    cvzone.putTextRect(frame, "VIDEO MODE" if video_mode else "LIVE MODE",
                       [frame.shape[1] - 200, 40], scale=1.2, thickness=2)
    return frame


# ---- One engine per viewer: the detect_falls() loop body from main.py ----
class FallEngine:
    def __init__(self, model, lock, mail, settings, events, video_mode, imgsz=IMGSZ):
        self.imgsz = imgsz
        self.model, self.lock, self.mail = model, lock, mail
        self.settings, self.events, self.video_mode = settings, events, video_mode
        self.fps = 0.0
        self._last_call = 0.0
        self.vt = 0.0  # video time in seconds (sample clip only)
        self.reset()

    def _clock(self):
        return self.vt if self.video_mode else time.time()

    def reset(self):
        self.tracker = PersonTracker(clock=self._clock)
        self.email_sent = False
        self.last_email_time = 0
        self.fallen_ids = []

    def new_round(self):
        """Sample clip started over: forget old tracks so they don't show up as extra people."""
        self.tracker = PersonTracker(clock=self._clock)
        self.email_sent = False
        self.fallen_ids = []

    def notify(self, frame):
        if time.time() - self.last_email_time < EMAIL_COOLDOWN:
            log(self.events, "Email cooldown active, skipping notification")
            return False
        ok = send_email(self.settings.get("to", ""), self.mail, self.events, frame)
        if ok:
            self.last_email_time = time.time()
        return ok

    def process(self, frame, vt=None):
        if vt is not None:
            self.vt = vt
        now = time.time()
        if self._last_call:
            inst = 1 / max(1e-3, now - self._last_call)
            self.fps = inst if not self.fps else 0.8 * self.fps + 0.2 * inst
        self._last_call = now
        with self.lock:
            results = self.model(frame, imgsz=self.imgsz, verbose=False)
        detections = []
        for info in results:
            for box in info.boxes:
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                confidence = float(box.conf[0])
                if int(box.cls[0]) == 0 and confidence * 100 > CONFIDENCE_THRESHOLD:
                    detections.append(((x1, y1, x2, y2), confidence))

        # Sample clip: motion is measured in video time, so a slow server can't hide the fall
        tfps = None if self.video_mode else self.fps
        self.tracker.update(detections, tfps)
        newly, self.fallen_ids = self.tracker.detect_falls(tfps)
        if newly and not self.email_sent:
            log(self.events, "Fall detected")
            self.email_sent = self.notify(frame)
        if not self.fallen_ids:
            self.email_sent = False

        frame = draw_fall_detection_ui(frame, self.tracker, self.fallen_ids, self.video_mode)
        return frame


class FallProcessor(VideoProcessorBase):
    def __init__(self, engine):
        self.engine = engine

    def recv_queued(self, frames):
        # If the server falls behind, frames pile up and the picture lags by many seconds.
        # Process only the newest frame and drop the rest, so the video stays close to real time.
        frame = frames[-1]
        img = cv2.resize(frame.to_ndarray(format="bgr24"), (980, 740))
        return [av.VideoFrame.from_ndarray(self.engine.process(img), format="bgr24")]


@st.cache_resource(show_spinner=False)
def load_model():
    # Same rule as main.py: prefer yolov8m.pt if present, else yolov8s.pt
    name = secret('YOLO_MODEL') or ('yolov8m.pt' if os.path.exists('yolov8m.pt') else 'yolov8s.pt')
    return YOLO(name), threading.Lock()


# ---- Interface (dark FallWatch look) ----
CSS = """<style>
@import url('https://fonts.googleapis.com/css2?family=Bricolage+Grotesque:wght@500;700&family=IBM+Plex+Sans:wght@400;500&display=swap');
:root{--bg:#0D1620;--ink:#E8EEF3;--mut:#93A4B4;--card:#14212E;--line:#243445;--accent:#4FC3C3}
html,body,.stApp,[data-testid="stAppViewContainer"]{background:var(--bg)!important;color:var(--ink);font-family:'IBM Plex Sans',system-ui,sans-serif}
[data-testid="stHeader"]{background:transparent}
#MainMenu,footer{visibility:hidden}
.block-container{max-width:1120px;padding:1.2rem 1.4rem 3rem}
.nav{display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:8px 20px;padding:6px 0 14px}
.nav b{font:700 clamp(36px,4.6vw,56px)/1 'Bricolage Grotesque',sans-serif;letter-spacing:-.02em;color:var(--ink)}
.nav a{color:var(--accent)!important;margin-left:20px;text-decoration:none;font-weight:500}
h1.hero{font:700 30px/1.15 'Bricolage Grotesque',sans-serif;letter-spacing:-.01em;margin:18px 0 0;color:var(--ink)}
p.lead{color:var(--mut);font-size:17px;max-width:46ch;margin:18px 0 0}
.badge{display:inline-block;margin:20px 0 22px;padding:6px 12px;border:1px solid var(--line);border-radius:999px;font-size:14px;color:var(--mut)}
[data-testid="stVerticalBlockBorderWrapper"]{background:var(--card);border:1px solid var(--line)!important;border-radius:14px}
[data-testid="stWidgetLabel"] *{color:var(--mut)!important}
.stRadio label *{color:var(--ink)!important}
.stTextInput input{background:var(--bg)!important;color:var(--ink)!important;border:1px solid var(--line)!important;border-radius:8px}
.stButton button{background:var(--accent);color:#06201F;border:1px solid var(--accent);border-radius:8px;font-weight:500}
.stButton button:hover,.stButton button:focus{background:var(--accent);color:#06201F;border-color:var(--accent);filter:brightness(1.1)}
.st-key-reset button{background:transparent;color:var(--accent)}
[data-testid="stAlert"]{background:var(--card);border:1px solid var(--line);border-radius:10px}
[data-testid="stAlert"] *{color:var(--ink)!important}
.status{padding:10px 14px;border-radius:8px;background:rgba(61,220,151,.12);color:#3DDC97;font-weight:500;margin-bottom:10px}
.status.bad{background:rgba(229,83,75,.16);color:#FF6B63;font-weight:600}
.row{display:flex;justify-content:space-between;padding:6px 0;border-bottom:1px solid var(--line);color:var(--ink)}
.saved{font-size:14.5px;color:var(--mut);margin:10px 0 12px}
.saved b{color:var(--ink)}
.lg{font-size:13.5px;color:var(--mut);padding:3px 0;border-bottom:1px solid var(--line)}
.sec{border-top:1px solid var(--line);padding:46px 0 6px;margin-top:40px}
.sec h2{font:700 clamp(28px,3.4vw,38px)/1.1 'Bricolage Grotesque',sans-serif;margin:0 0 22px;color:var(--ink)}
ol.steps{margin:0;padding:0;list-style:none;display:grid;gap:18px;counter-reset:s;max-width:720px}
ol.steps li{counter-increment:s;padding-left:54px;position:relative;color:var(--ink)}
ol.steps li::before{content:counter(s);position:absolute;left:0;top:0;width:36px;height:36px;border-radius:50%;border:2px solid var(--accent);display:grid;place-items:center;font:700 16px 'Bricolage Grotesque',sans-serif;color:var(--accent)}
ol.steps b{display:block;font-weight:500}
ol.steps span{color:var(--mut)}
table.t{border-collapse:collapse;width:100%}
table.t th,table.t td{text-align:left;padding:11px 12px;border-bottom:1px solid var(--line);font-size:15.5px;color:var(--ink);background:transparent}
table.t th{color:var(--mut);font-weight:500}
table.t td:first-child{font-family:ui-monospace,Menlo,Consolas,monospace;font-size:14px}
.note{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:18px 20px;max-width:640px}
.note p{margin:6px 0 0;color:var(--mut)}
.site-footer{border-top:1px solid var(--line);margin-top:56px;padding:30px 0 6px;text-align:center}
.site-footer a.gh{display:inline-flex;align-items:center;gap:12px;padding:10px 20px;border:1px solid var(--line);border-radius:999px;background:var(--card);color:var(--mut)!important;text-decoration:none;font-size:15px;font-weight:500;transition:all .2s ease}
.site-footer a.gh:hover{color:var(--accent)!important;border-color:var(--accent);transform:translateY(-1px)}
.site-footer a.gh svg{display:block;fill:currentColor}
.saved{font-size:14.5px;color:var(--mut);margin:10px 0 12px}
.saved b{color:var(--ink)}
.lg{font-size:13.5px;color:var(--mut);padding:3px 0;border-bottom:1px solid var(--line)}
.sec{border-top:1px solid var(--line);padding:46px 0 6px;margin-top:40px}
.sec h2{font:700 clamp(28px,3.4vw,38px)/1.1 'Bricolage Grotesque',sans-serif;margin:0 0 22px;color:var(--ink)}
ol.steps{margin:0;padding:0;list-style:none;display:grid;gap:18px;counter-reset:s;max-width:720px}
ol.steps li{counter-increment:s;padding-left:54px;position:relative;color:var(--ink)}
ol.steps li::before{content:counter(s);position:absolute;left:0;top:0;width:36px;height:36px;border-radius:50%;border:2px solid var(--accent);display:grid;place-items:center;font:700 16px 'Bricolage Grotesque',sans-serif;color:var(--accent)}
ol.steps b{display:block;font-weight:500}
ol.steps span{color:var(--mut)}
table.t{border-collapse:collapse;width:100%}
table.t th,table.t td{text-align:left;padding:11px 12px;border-bottom:1px solid var(--line);font-size:15.5px;color:var(--ink);background:transparent}
table.t th{color:var(--mut);font-weight:500}
table.t td:first-child{font-family:ui-monospace,Menlo,Consolas,monospace;font-size:14px}
.note{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:18px 20px;max-width:640px}
.note p{margin:6px 0 0;color:var(--mut)}
.site-footer{border-top:1px solid var(--line);margin-top:56px;padding:26px 0 6px;text-align:center;color:var(--mut);font-size:15px}
.site-footer a{color:var(--accent)!important;text-decoration:none;font-weight:500}
.site-footer a:hover{text-decoration:underline}
</style>"""
st.markdown(CSS, unsafe_allow_html=True)
st.markdown("<div class='nav'><b>Fall Watch</b><span><a href='#how' target='_self'>How it works</a>"
            "<a href='#settings' target='_self'>Settings</a></span></div>", unsafe_allow_html=True)

model, lock = load_model()
if first_load:
    st.session_state["model_ready"] = True
    loader.empty()
settings = st.session_state.setdefault("settings", {"to": ""})
events = st.session_state.setdefault("events", collections.deque(maxlen=50))

panel, feed = st.columns([5, 7], gap="large")
with panel:
    st.markdown("<h1 class='hero'>A camera that notices a fall and tells your family.</h1>"
                "<p class='lead'>Built for older people who live alone. The system watches a webcam feed, "
                "spots when someone goes down, and emails a caregiver a photo of the moment.</p>"
                "<span class='badge'>YOLOv8 · OpenCV · Email alerts</span>", unsafe_allow_html=True)
    with st.container(border=True):
        email_in = st.text_input("Email to receive fall alerts", key="email_box",
                                 placeholder="caregiver@example.com")
        if st.button("Save email", key="save"):
            e = email_in.strip()
            if "@" in e and "." in e.split("@")[-1] and " " not in e:
                settings["to"] = e
            else:
                st.error("Please enter a valid email address.")
        if settings["to"]:
            st.markdown("<div class='saved'>Alerts will be sent to <b>" + html.escape(settings["to"]) +
                        "</b> when a fall is detected.</div>", unsafe_allow_html=True)
        else:
            st.markdown("<div class='saved'>No email saved yet. Save one to receive alerts.</div>",
                        unsafe_allow_html=True)
        stats_ph = st.empty()
        log_ph = st.empty()
with feed:
    with st.container(border=True):
        status_ph = st.empty()
        media = st.container()
        mode = st.radio("Source", ["Live camera", "Sample video"], horizontal=True)
        reset = st.button("Reset detection", key="reset")

# Sections are drawn before the detection loop starts, because the loop never ends.
st.markdown(
    "<div class='sec' id='how'><h2>How it works</h2><ol class='steps'>"
    "<li><b>Read a camera frame</b><span>Webcam or video file, resized to 980 × 740 so thresholds stay consistent.</span></li>"
    "<li><b>Find people with YOLOv8</b><span>Only detections of a person above 60% confidence are kept.</span></li>"
    "<li><b>Track each person</b><span>Each box is matched to the nearest earlier one (within 150 px), so every person keeps an ID and a movement history.</span></li>"
    "<li><b>Run three checks</b><span>A fall is flagged when the body is wider than tall, and either low in the frame or moving down fast.</span></li>"
    "<li><b>Send the alert</b><span>An email with the frame attached goes out in a background thread, with a 60-second cooldown to avoid floods.</span></li>"
    "</ol></div>"
    "<div class='sec' id='settings'><h2>Settings you can tune</h2><table class='t'>"
    "<tr><th>Setting</th><th>Default</th><th>What it does</th></tr>"
    "<tr><td>ASPECT_RATIO_THRESHOLD</td><td>1.6</td><td>How wide the box must be compared to its height</td></tr>"
    "<tr><td>CONFIDENCE_THRESHOLD</td><td>60</td><td>Minimum YOLO confidence for a person (%)</td></tr>"
    "<tr><td>FALL_CONFIRMATION_THRESHOLD</td><td>1</td><td>Frames the fall pattern must hold before alerting</td></tr>"
    "<tr><td>TIME_WINDOW</td><td>1.5 s</td><td>How far back motion is measured</td></tr>"
    "<tr><td>EMAIL_COOLDOWN</td><td>60 s</td><td>Minimum gap between alert emails</td></tr>"
    "</table></div>"
    "<div class='sec'><div class='note'><b>Good to know</b><p>Works best with a fixed camera that sees the whole body "
    "in good light. It is an assistive alert, not a medical device, and should not replace check-ins or professional care.</p></div></div>",
    unsafe_allow_html=True)
st.markdown("<div class='site-footer'><a class='gh' href='https://github.com/00dsagar00' target='_blank' rel='noopener' aria-label='Created by Divya Sagar, open GitHub profile'><span>Created by Divya Sagar</span><span>·</span><svg viewBox='0 0 16 16' width='24' height='24' aria-hidden='true'><path d='M8 0C3.58 0 0 3.58 0 8c0 3.54 2.29 6.53 5.47 7.59.4.07.55-.17.55-.38 0-.19-.01-.82-.01-1.49-2.01.37-2.53-.49-2.69-.94-.09-.23-.48-.94-.82-1.13-.28-.15-.68-.52-.01-.53.63-.01 1.08.58 1.23.82.72 1.21 1.87.87 2.33.66.07-.52.28-.87.51-1.07-1.78-.2-3.64-.89-3.64-3.95 0-.87.31-1.59.82-2.15-.08-.2-.36-1.02.08-2.12 0 0 .67-.21 2.2.82.64-.18 1.32-.27 2-.27.68 0 1.36.09 2 .27 1.53-1.04 2.2-.82 2.2-.82.44 1.1.16 1.92.08 2.12.51.56.82 1.27.82 2.15 0 3.07-1.87 3.75-3.65 3.95.29.25.54.73.54 1.48 0 1.07-.01 1.93-.01 2.2 0 .21.15.46.55.38A8.013 8.013 0 0016 8c0-4.42-3.58-8-8-8z'/></svg></a></div>",
            unsafe_allow_html=True)


def show_frame(placeholder, img):
    # Newer Streamlit uses width="stretch"; older versions only know use_container_width
    try:
        placeholder.image(img, channels="BGR", output_format="JPEG", width="stretch")
    except TypeError:
        placeholder.image(img, channels="BGR", output_format="JPEG", use_container_width=True)


def render_log():
    rows = "".join(f"<div class='lg'>{t}  {html.escape(m)}</div>" for t, m in list(events)[-8:][::-1])
    log_ph.markdown(rows, unsafe_allow_html=True)


render_log()


def render(engine):
    fell = len(engine.fallen_ids)
    status_ph.markdown(
        f"<div class='status {'bad' if fell else ''}'>"
        f"{'FALL DETECTED' if fell else 'Watching…'}</div>", unsafe_allow_html=True)
    stats_ph.markdown(
        f"<div class='row'><span>Mode</span><b>{'Sample video' if engine.video_mode else 'Live camera'}</b></div>"
        f"<div class='row'><span>People tracked</span><b>{engine.tracker.active_count()}</b></div>"
        f"<div class='row'><span>Speed</span><b>{engine.fps:.1f} fps</b></div>", unsafe_allow_html=True)
    render_log()


with media:
    if mode == "Live camera":
        ctx = webrtc_streamer(
            key="fallwatch",
            video_processor_factory=lambda: FallProcessor(
                FallEngine(model, lock, MAIL, settings, events, False, LIVE_IMGSZ)),
            rtc_configuration=RTC,
            media_stream_constraints={"video": {"width": {"ideal": 640}, "height": {"ideal": 480},
                                                "frameRate": {"ideal": 15}}, "audio": False},
            async_processing=True)
        if reset and ctx.video_processor:
            ctx.video_processor.engine.reset()
        if not ctx.state.playing:
            status_ph.markdown("<div class='status'>Press START, then allow camera access.</div>",
                               unsafe_allow_html=True)
        while ctx.state.playing:
            if ctx.video_processor:
                render(ctx.video_processor.engine)
            time.sleep(0.5)
    else:
        frame_ph = st.empty()
        cap = cv2.VideoCapture(SAMPLE_VIDEO)
        if not cap.isOpened():
            st.error("Could not open fall.mp4. Make sure it is in the same folder as app.py.")
            st.stop()
        engine = FallEngine(model, lock, MAIL, settings, events, True)
        vfps = cap.get(cv2.CAP_PROP_FPS) or 30
        last_ui, idx = 0.0, 0
        while True:
            # Analyse the clip in order. The server's speed only changes how fast it plays,
            # never whether the fall is seen, because motion is timed by the video itself.
            ret, frame = cap.read()
            if not ret:
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0)  # restart video, like main.py
                idx = 0
                engine.new_round()
                continue
            frame = cv2.resize(frame, (980, 740))
            out = engine.process(frame, vt=idx / vfps)
            show_frame(frame_ph, out)
            if time.time() - last_ui > 0.5:
                render(engine)
                last_ui = time.time()
            for _ in range(VIDEO_STRIDE - 1):
                cap.grab()
            idx += VIDEO_STRIDE
