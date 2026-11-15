
A camera that notices a fall and tells your family. Built for older people who live alone. The system watches a webcam feed, spots when someone goes down, and emails a caregiver a photo of the moment as an alert.


---
title: FallWatch
emoji: 🚨
colorFrom: blue
colorTo: green
sdk: streamlit
sdk_version: 1.39.0
app_file: app.py
pinned: false
---

# FallWatch (Streamlit version)

Your `main.py` logic (tracker, box-ratio fall rules, email cooldown; email now sends through Resend) running as a web app. Python runs on the server; the visitor's browser only sends the camera video.

## Put it online (Hugging Face Spaces, free)
1. Make an account at huggingface.co, then **New Space** → SDK **Streamlit** → Public.
2. In the Space, **Files → Add file → Upload files**: `app.py`, `requirements.txt`, `packages.txt`, `README.md`, `fall.mp4`. (Optional: also upload your own `yolov8s.pt`; otherwise it downloads automatically.)
3. **Settings → Variables and secrets → New secret**, add:
   - `RESEND_API_KEY` (from resend.com → API Keys; starts with `re_`)
   - `FROM_EMAIL` (optional; the sender on a domain you verified in Resend. If you leave it out, Resend's test sender `onboarding@resend.dev` is used, which can only email the address of your own Resend account)
4. Wait for the build (about 5–10 minutes the first time). Open the Space link, press START and allow the camera.

## Run on your laptop
```
pip install streamlit -r requirements.txt
$env:RESEND_API_KEY="re_xxxxxxxx"   # PowerShell
streamlit run app.py
```

## If the camera never starts on the hosted site
Some networks block the video connection. Add a free TURN server (e.g. from metered.ca) and set secrets `TURN_URL`, `TURN_USER`, `TURN_PASS`.

## Notes
- Keys q / s / r don't exist here. Use the Source switch and the Reset button.
- Never put the API key in `app.py`.

## Look and feel
The dark theme is set in the page CSS inside `app.py`. For the best result also add the file `.streamlit/config.toml` (included). On Hugging Face, use **Files → Add file → Create a new file** and type the name `.streamlit/config.toml`.
