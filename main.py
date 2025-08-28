  # ======================================================================
# Arcadia Focus - Backend Service
#
# This Flask application exposes API endpoints to:
# 1. Generate music with Google Lyria, enhanced by Gemini.
# 2. Modulate the generated audio using the MEGA v2 processing pipeline.
#
# It is designed to be containerized and deployed on a cloud service.
# ======================================================================

import os
import io
import math
import tempfile
import uuid
import base64
import logging

# --- Core Dependencies ---
import numpy as np
import soundfile as sf
import requests
from flask import Flask, request, jsonify, send_file
from flask_cors import CORS
from scipy.signal import resample_poly, butter, lfilter, iirnotch, sosfiltfilt

# --- Optional High-Performance Libraries ---
try:
    import pyloudnorm as pyln
except ImportError:
    pyln = None
    logging.warning("pyloudnorm not found. Loudness normalization will be limited.")
try:
    import soxr
    HAVE_SOXR = True
except ImportError:
    HAVE_SOXR = False
    logging.warning("soxr-python not found. Falling back to scipy for resampling.")

# --- Google Cloud & AI Libraries ---
try:
    import google.generativeai as genai
    HAVE_GENAI = True
except ImportError:
    genai = None
    HAVE_GENAI = False
    logging.error("google.generativeai SDK not found. Smart Generator will fail.")

import google.auth
import google.auth.transport.requests

# ======================================================================
# ----------------------- Configuration --------------------------------
# ======================================================================

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

# --- Audio Processing Constants ---
TARGET_SR = 48_000
SAFE_PEAK = 0.98
PRE_NORM_LUFS = -18.0
FINAL_LUFS = -14.0

# --- Modulation Presets ---
MODULATION_PRESETS = {
    "Focus": {"beat_hz": 40.0, "carrier_hz": 400.0, "mod_depth": 0.25, "am_band": (300, 5000), "noise_config": {"color": "white", "level": 0.10, "follow": 0.5}, "tone_config": {"level": 0.08, "notch_q": 30}},
    "Study": {"beat_hz": 16.0, "carrier_hz": 350.0, "mod_depth": 0.20, "am_band": (300, 4500), "noise_config": {"color": "pink", "level": 0.06, "follow": 0.3}, "tone_config": {"level": 0.05, "notch_q": 25}},
    "Relax": {"beat_hz": 8.0, "carrier_hz": 400.0, "mod_depth": 0.25, "am_band": (200, 3000), "noise_config": {"color": "pink", "level": 0.08, "follow": 0.4}, "tone_config": {"level": 0.07, "notch_q": None}, "filters": {"lowpass_hz": 2500}},
}

# --- Google Cloud & AI Configuration ---
# These are fetched from the environment for security and flexibility.
PROJECT_ID = os.getenv("GOOGLE_PROJECT_ID", "soundtherapy-470214")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
GEMINI_TEXT_MODEL = "gemini-1.5-flash"
LYRIA_MODEL_ENDPOINT = f"https://us-central1-aiplatform.googleapis.com/v1/projects/{PROJECT_ID}/locations/us-central1/publishers/google/models/lyria-002:predict"

LYRIA_SYSTEM_PROMPT = """
You are an expert Lyria Prompt Engineer. Your sole purpose is to take a user's simple idea and transform it into a detailed, high-quality prompt for Google's Lyria music generation model.
A perfect Lyria prompt is descriptive and includes details about:
1.  **Style/Genre:** (e.g., cinematic, ambient, lo-fi, smooth jazz, orchestral, electronic, rock, hip hop)
2.  **Mood/Emotion:** (e.g., melancholic, dreamy, tense, energetic, calm, happy, somber, reflective)
3.  **Instrumentation:** (e.g., solo piano, acoustic guitar, synthesizer, strings, flute, mellow brass, heavy drums)
4.  **Tempo/Rhythm:** (e.g., slow tempo, fast-paced, moderate tempo, syncopated rhythm)
Your Task:
- Analyze the user's input.
- Expand it into a single, comma-separated descriptive sentence.
- Do NOT be conversational. Do NOT ask questions.
- Only output the final, enhanced prompt.
Example 1:
User: sad piano
Your Output: Melancholy solo piano, slow tempo, spacious and reverberant, minor key, cinematic, somber, reflective.
Example 2:
User: fast electronic music for coding
Your Output: Energetic, fast-paced electronic music, driving synth bassline, atmospheric pads, minimal melodic elements, lo-fi drums, suitable for focus and concentration.
"""

# ======================================================================
# ----------------------- MEGA v2 Audio Engine -------------------------
# (All audio processing functions from your script are placed here)
# ======================================================================

def ensure_stereo(y):
    if y.ndim == 1: y = y[:, None]
    if y.shape[1] == 1: y = np.repeat(y, 2, axis=1)
    return y.astype(np.float32)
def decode_audio(path):
    y, sr = sf.read(path, always_2d=True)
    return y.astype(np.float32), int(sr)
def resample_audio(y, sr_in, sr_out):
    if sr_in == sr_out: return y
    if HAVE_SOXR: return soxr.resample(y, sr_in, sr_out, quality="HQ").astype(np.float32)
    g = math.gcd(sr_in, sr_out)
    up, down = sr_out // g, sr_in // g
    return np.column_stack([resample_poly(y[:, c], up, down) for c in range(y.shape[1])]).astype(np.float32)
def peak_normalize(x, peak=SAFE_PEAK):
    m = np.max(np.abs(x)) + 1e-12
    return (peak / m) * x
def integrated_lufs(x, sr):
    if pyln is None:
        rms_val = np.sqrt(np.mean(x**2) + 1e-12)
        return 20.0 * np.log10(rms_val + 1e-12)
    meter = pyln.Meter(sr, block_size=0.400, filter_class="K-weighting")
    return meter.integrated_loudness(np.mean(x, axis=1))
def loudness_normalize(x, sr, target_lufs):
    if pyln is None: return peak_normalize(x)
    current_lufs = integrated_lufs(x, sr)
    gain_db = target_lufs - current_lufs
    g = 10.0 ** (gain_db / 20.0)
    return x * g
def rms(x): return float(np.sqrt(np.mean(x**2) + 1e-12))
def set_rms(x, target):
    r = rms(x)
    return x * (0 if r == 0 else target / r)
def sos_lowpass(fc, sr, order=4): return butter(order, fc / (sr / 2), btype="low", output="sos")
def apply_sos(x, sos): return sosfiltfilt(sos, x, axis=0)
def apply_notch(x, f0, Q, sr):
    b, a = iirnotch(w0=f0/(sr/2), Q=Q)
    return lfilter(b, a, x, axis=0)
def am_modulate_band(x, sr, f_hz=16.0, depth=0.25, fl=300.0, fh=5000.0, jitter_pct=0.02):
    depth = float(np.clip(depth, 0.0, 1.0))
    sos_bp = butter(4, [fl / (sr / 2), fh / (sr / 2)], btype="bandpass", output="sos")
    band = sosfiltfilt(sos_bp, x, axis=0)
    resid = x - band
    n = band.shape[0]
    t = np.arange(n) / sr
    phase_jitter = 2*np.pi * f_hz * t * (1.0 + jitter_pct * np.random.uniform(-1, 1))
    d = depth * (1.0 + jitter_pct * np.random.uniform(-1, 1))
    mod = (1.0 + d * np.sin(phase_jitter))[:, None]
    band_mod = band * mod
    return band_mod + resid
def binaural_beats(n, sr, carrier_hz=400.0, beat_hz=6.0, level_rms=0.05):
    t = np.arange(n) / sr
    left = np.sin(2*np.pi*(carrier_hz - beat_hz/2.0)*t)[:, None]
    right = np.sin(2*np.pi*(carrier_hz + beat_hz/2.0)*t)[:, None]
    bb = np.hstack([left, right]).astype(np.float32)
    return set_rms(bb, level_rms)
def voss_mccartney_pink(n, num_sources=16):
    rows = np.random.randn(num_sources, n).astype(np.float32)
    out = np.cumsum(rows, axis=1)
    out = np.sum(out, axis=0)
    out = (out - np.mean(out)) / (np.std(out) + 1e-12)
    return out[:, None].astype(np.float32)
def white_noise(n): return np.random.randn(n, 1).astype(np.float32)
def brown_noise(n):
    wn = np.random.randn(n).astype(np.float32)
    bn = np.cumsum(wn)
    bn = (bn - np.mean(bn)) / (np.std(bn) + 1e-12)
    return bn[:, None].astype(np.float32)
def envelope_rms(x, sr, win_ms=50):
    win = max(1, int(sr * win_ms / 1000.0))
    kernel = np.ones(win, dtype=np.float32) / win
    mono = np.mean(x**2, axis=1)
    env = np.sqrt(np.convolve(mono, kernel, mode="same") + 1e-12)
    return env[:, None]
def sidechain_mix(noise, program, sr, noise_ratio=0.1, follow=0.5):
    prog_rms = rms(program)
    base = set_rms(noise, noise_ratio * prog_rms)
    env = envelope_rms(program, sr, win_ms=80)
    env = (1 - follow) + follow * (env / (np.max(env) + 1e-12))
    return base * env
def lookahead_limiter(x, sr, ceiling=SAFE_PEAK, attack_ms=1.0, release_ms=50.0, lookahead_ms=2.0):
    n = x.shape[0]
    envelope = np.zeros(n, dtype=np.float32)
    attack_coeff = np.exp(-1.0 / (sr * attack_ms / 1000.0))
    release_coeff = np.exp(-1.0 / (sr * release_ms / 1000.0))
    lookahead_samples = int(sr * lookahead_ms / 1000.0)
    peak_abs = np.max(np.abs(x), axis=1)
    delayed_peaks = np.pad(peak_abs, (lookahead_samples, 0), 'constant')[:n]
    for i in range(1, n):
        target = delayed_peaks[i]
        if target > envelope[i-1]: envelope[i] = target + attack_coeff * (envelope[i-1] - target)
        else: envelope[i] = target + release_coeff * (envelope[i-1] - target)
    gain_reduction = np.minimum(1.0, ceiling / (envelope + 1e-12))
    return x * gain_reduction[:, None]
def preprocess(path):
    y, sr = decode_audio(path)
    y = resample_audio(y, sr, TARGET_SR)
    y = ensure_stereo(y)
    y = loudness_normalize(y, TARGET_SR, PRE_NORM_LUFS)
    y = peak_normalize(y, SAFE_PEAK)
    return y, TARGET_SR
def postprocess(y, sr):
    y = lookahead_limiter(y, sr, ceiling=SAFE_PEAK)
    y = loudness_normalize(y, sr, FINAL_LUFS)
    y = peak_normalize(y, SAFE_PEAK)
    return y
def process_universal(music, sr, params, speakers=False):
    proc = music.copy()
    n = proc.shape[0]
    if 'filters' in params and 'lowpass_hz' in params['filters']: proc = apply_sos(proc, sos_lowpass(params['filters']['lowpass_hz'], sr, order=2))
    proc = am_modulate_band(proc, sr, f_hz=params['beat_hz'], depth=params['mod_depth'], fl=params['am_band'][0], fh=params['am_band'][1], jitter_pct=0.015)
    if params['tone_config'].get('notch_q') is not None: proc = apply_notch(proc, f0=params['carrier_hz'], Q=params['tone_config']['notch_q'], sr=sr)
    noise_cfg = params['noise_config']
    if noise_cfg['level'] > 0:
        if noise_cfg['color'] == "pink": nz_base = voss_mccartney_pink(n)
        elif noise_cfg['color'] == "brown": nz_base = brown_noise(n)
        else: nz_base = white_noise(n)
        nz = sidechain_mix(np.repeat(nz_base, 2, axis=1), proc, sr, noise_ratio=noise_cfg['level'], follow=noise_cfg['follow'])
    else: nz = np.zeros_like(proc)
    tone_cfg = params['tone_config']
    if tone_cfg['level'] > 0:
        if not speakers: tones = binaural_beats(n, sr, carrier_hz=params['carrier_hz'], beat_hz=params['beat_hz'], level_rms=tone_cfg['level'] * rms(proc))
        else:
            t = np.arange(n) / sr
            tone_mono = np.sin(2 * np.pi * params['carrier_hz'] * t)[:, None]
            tones = np.repeat(set_rms(tone_mono, tone_cfg['level'] * rms(proc)), 2, axis=1)
    else: tones = np.zeros_like(proc)
    return proc + nz + tones

# ======================================================================
# ----------------------- Google API Services --------------------------
# ======================================================================

class GoogleAuthError(Exception):
    pass

def _check_google_auth():
    """Checks for necessary Google libraries and authentication."""
    if not HAVE_GENAI or genai is None:
        raise GoogleAuthError("Google Generative AI SDK not found. Please install it.")
    if not GEMINI_API_KEY:
        raise GoogleAuthError("GEMINI_API_KEY environment variable not set.")
    try:
        google.auth.default()
    except google.auth.exceptions.DefaultCredentialsError:
        raise GoogleAuthError("Google Cloud Application Default Credentials not found. Please configure them for the server environment.")

def enhance_prompt_for_lyria(user_prompt: str):
    """Uses Gemini to create a better Lyria prompt."""
    _check_google_auth()
    try:
        genai.configure(api_key=GEMINI_API_KEY)
        model = genai.GenerativeModel(GEMINI_TEXT_MODEL, system_instruction=LYRIA_SYSTEM_PROMPT)
        response = model.generate_content(user_prompt)
        return response.text.strip()
    except Exception as e:
        logging.error(f"Error enhancing prompt with Gemini: {e}")
        return user_prompt # Fallback to user prompt

def send_request_to_google_api(api_endpoint, data=None):
    """Sends an authenticated HTTP request to a Google API endpoint."""
    _check_google_auth()
    creds, _ = google.auth.default()
    auth_req = google.auth.transport.requests.Request()
    creds.refresh(auth_req)
    access_token = creds.token
    headers = {"Authorization": f"Bearer {access_token}", "Content-Type": "application/json"}
    response = requests.post(api_endpoint, headers=headers, json=data)
    response.raise_for_status()
    return response.json()

def lyria_vertex_generate(prompt, negative_prompt="", sample_count=1, seed=0):
    """Generates music using the Lyria Vertex AI endpoint."""
    request_data = {"prompt": prompt, "negative_prompt": negative_prompt or ""}
    if seed > 0:
        request_data["seed"] = int(seed)
    else:
        request_data["sample_count"] = int(sample_count)
    req = {"instances": [request_data], "parameters": {}}
    try:
        logging.info(f"Sending request to Lyria with prompt: '{prompt}'")
        resp = send_request_to_google_api(LYRIA_MODEL_ENDPOINT, req)
        predictions = resp.get("predictions", [])
        if not predictions:
            raise ValueError("API returned no predictions.")
        bytes_b64 = predictions[0].get("bytesBase64Encoded")
        if not bytes_b64:
            raise ValueError("API response did not contain audio data.")
        decoded_audio_data = base64.b64decode(bytes_b64)
        y, sr = sf.read(io.BytesIO(decoded_audio_data))
        return sr, y.astype(np.float32)
    except requests.exceptions.HTTPError as e:
        logging.error(f"Lyria API request failed: {e.response.status_code} {e.response.text}")
        raise
    except Exception as e:
        logging.error(f"An error occurred during Lyria music generation: {e}")
        raise

def save_wav_to_temp(sr, y):
    """Saves numpy audio to a temporary WAV file and returns its path."""
    path = os.path.join(tempfile.gettempdir(), f"audio_{uuid.uuid4().hex}.wav")
    sf.write(path, y, sr, subtype="PCM_16")
    return path

# ======================================================================
# ----------------------- Flask Web Server -----------------------------
# ======================================================================

app = Flask(__name__)
CORS(app)

@app.route('/generate-smart', methods=['POST'])
def generate_smart_song():
    """
    Endpoint for the Smart Generator.
    Enhances prompt, generates clean audio, then modulates it using a preset.
    """
    temp_clean_path, temp_final_path = None, None
    try:
        data = request.json
        user_prompt = data.get('prompt')
        mood = data.get('mood')

        if not user_prompt or not mood or mood not in MODULATION_PRESETS:
            return jsonify({"error": "Missing or invalid 'prompt' or 'mood'"}), 400

        logging.info(f"Smart generation request received. Mood: {mood}, Prompt: '{user_prompt}'")

        enhanced_prompt = enhance_prompt_for_lyria(user_prompt)
        sr_clean, clean_audio = lyria_vertex_generate(enhanced_prompt)
        temp_clean_path = save_wav_to_temp(sr_clean, clean_audio)

        music, sr = preprocess(temp_clean_path)
        params = MODULATION_PRESETS[mood]

        modulated_audio = process_universal(music, sr, params, speakers=False)
        final_audio = postprocess(modulated_audio, sr)

        temp_final_path = save_wav_to_temp(sr, final_audio)

        return send_file(temp_final_path, as_attachment=True, download_name=f'smart_{mood.lower()}.wav', mimetype='audio/wav')

    except Exception as e:
        logging.error(f"Error in /generate-smart: {e}")
        return jsonify({"error": "An internal error occurred during generation."}), 500
    finally:
        # Cleanup temporary files
        if temp_clean_path and os.path.exists(temp_clean_path):
            os.remove(temp_clean_path)
        if temp_final_path and os.path.exists(temp_final_path):
            os.remove(temp_final_path)

@app.route('/generate-custom', methods=['POST'])
def generate_custom_song():
    """
    Endpoint for the Custom Generator.
    Generates clean audio, then modulates it using user-provided parameters.
    """
    temp_clean_path, temp_final_path = None, None
    try:
        data = request.json
        user_prompt = data.get('prompt')
        params = data.get('params')

        if not user_prompt or not params:
            return jsonify({"error": "Missing 'prompt' or 'params'"}), 400

        logging.info(f"Custom generation request received. Prompt: '{user_prompt}'")

        sr_clean, clean_audio = lyria_vertex_generate(user_prompt)
        temp_clean_path = save_wav_to_temp(sr_clean, clean_audio)

        music, sr = preprocess(temp_clean_path)

        # Build custom params dictionary for the modulation engine
        custom_params = {
            "beat_hz": float(params.get('beat_hz', 12.0)),
            "carrier_hz": float(params.get('carrier_hz', 420.0)),
            "mod_depth": float(params.get('mod_depth', 0.30)),
            "am_band": (250, 5500), # Kept constant for simplicity, can be exposed if needed
            "noise_config": {
                "color": params.get('noise_color', 'pink'),
                "level": float(params.get('noise_level', 0.08)),
                "follow": 0.4
            },
            "tone_config": {
                "level": float(params.get('tone_level', 0.06)),
                "notch_q": None
            }
        }

        modulated_audio = process_universal(music, sr, custom_params, speakers=False)
        final_audio = postprocess(modulated_audio, sr)

        temp_final_path = save_wav_to_temp(sr, final_audio)

        return send_file(temp_final_path, as_attachment=True, download_name='custom_generated.wav', mimetype='audio/wav')

    except Exception as e:
        logging.error(f"Error in /generate-custom: {e}")
        return jsonify({"error": "An internal error occurred during generation."}), 500
    finally:
        if temp_clean_path and os.path.exists(temp_clean_path):
            os.remove(temp_clean_path)
        if temp_final_path and os.path.exists(temp_final_path):
            os.remove(temp_final_path)

@app.route('/health', methods=['GET'])
def health_check():
    """A simple health check endpoint."""
    return jsonify({"status": "ok"}), 200

if __name__ == "__main__":
    # This block is for local development.
    # When deployed on Cloud Run, a production WSGI server like Gunicorn is used.
    app.run(debug=True, host="0.0.0.0", port=int(os.environ.get("PORT", 8080)))