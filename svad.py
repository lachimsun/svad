import os
import sys
import time
import subprocess
import signal
import numpy as np
import re
from scipy import signal as scipy_signal
from collections import deque

# --- AUTO-INSTALL DEPENDENCIES ---
def install_deps():
    for lib in ["numpy", "sounddevice", "onnxruntime", "scipy"]:
        try: __import__(lib)
        except ImportError:
            print(f"[*] Installing {lib}...")
            subprocess.check_call([sys.executable, "-m", "pip", "install", lib])

install_deps()
import sounddevice as sd
import onnxruntime as ort

# --- CONFIGURATION ---
MODEL_PATH = "silero_vad_6_2.onnx"
VAD_SR, IN_SR = 16000, 44100
BLOCK_SIZE = 1536 

# --- SENSITIVITY PARAMETERS (ENGLISH DESCRIPTIONS) ---

# VAD_THRESHOLD_START: Sensitivity for opening the gate (0.0 to 1.0).
# Lower values make it easier to trigger the mic with quiet speech.
VAD_THRESHOLD_START = 0.60

# VAD_THRESHOLD_STOP: Sensitivity for staying open (0.0 to 1.0).
# Set very low (0.01) to prevent the AI from closing the gate during soft consonants like 's' or 't'.
VAD_THRESHOLD_STOP = 0.01

# HANGOVER: The "bridge" time in seconds.
# Keeps the output active after speech ends to prevent sudden cuts.
HANGOVER = 1.0

# MIN_CONFIRMATION_CHUNKS: Number of speech blocks required to open the gate.
# Set to 1 for immediate activation.
MIN_CONFIRMATION_CHUNKS = 1

# HIGH_PASS_FILTER: Toggle (True/False).
# Cuts frequencies below 100Hz. Helps VAD by removing background rumble and desk noise.
HIGH_PASS_FILTER = False

# --- PIPEWIRE BRIDGE SETUP ---
def setup_pipewire():
    print("[*] Initializing PipeWire Virtual Cable...")
    subprocess.run(["pkill", "-f", "pw-loopback"], stderr=subprocess.DEVNULL)
    time.sleep(0.5)

    cmd = [
        "pw-loopback",
        "--capture-props=node.name=VAD_Sink media.class=Audio/Sink node.description='VAD_Output'",
        "--playback-props=node.name=VAD_Source media.class=Audio/Source node.description='VAD_Filtered_Mic'",
        "-m", "1"
    ]
    proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    time.sleep(1.5)

    try:
        status = subprocess.check_output(["wpctl", "status"]).decode()
        match = re.search(r"(\d+)\.\s+VAD_Source", status)
        if match:
            node_id = match.group(1)
            subprocess.run(["wpctl", "set-default", node_id])
            print(f"[+] System Default Mic set to VAD_Source (Node: {node_id})")
    except:
        print("[!] Warning: Could not set system default via wpctl.")

    return proc

# --- VAD ENGINE SETUP ---
if not os.path.exists(MODEL_PATH):
    print("[*] Downloading VAD model...")
    import urllib.request
    urllib.request.urlretrieve("https://github.com/snakers4/silero-vad/raw/master/files/silero_vad.onnx", MODEL_PATH)

session = ort.InferenceSession(MODEL_PATH)

state = np.zeros((2, 1, 128), dtype=np.float32)
context_size = 64
context = np.zeros((1, context_size), dtype=np.float32)

audio_buffer_16k = np.array([], dtype=np.float32)
# Delay Line: We use a fixed delay to ensure smooth audio delivery
# 15 chunks @ 44.1kHz is approx 0.5 seconds of "Look-Ahead" memory
delay_line = deque([np.zeros((BLOCK_SIZE, 1), dtype='float32') for _ in range(15)])

last_speech_time = 0
current_vol = 0
current_prob = 0.0
speech_counter = 0
is_active = False

b, a = scipy_signal.butter(4, 100 / (IN_SR / 2), btype='high')

def process_audio(indata):
    global state, context, last_speech_time, current_vol, current_prob, audio_buffer_16k, speech_counter, is_active

    raw_mono = np.ascontiguousarray(indata[:, 0], dtype=np.float32)
    
    if HIGH_PASS_FILTER:
        filtered_mono = scipy_signal.lfilter(b, a, raw_mono).astype(np.float32)
    else:
        filtered_mono = raw_mono

    current_vol = np.max(np.abs(filtered_mono)) * 100

    # Resampling
    resampled = scipy_signal.resample_poly(filtered_mono, 160, 441).astype(np.float32)
    audio_buffer_16k = np.concatenate([audio_buffer_16k, resampled])

    # VAD Engine
    VAD_WINDOW = 512
    max_prob_in_chunk = 0.0
    
    while len(audio_buffer_16k) >= VAD_WINDOW:
        x = audio_buffer_16k[:VAD_WINDOW].reshape(1, -1)
        audio_buffer_16k = audio_buffer_16k[VAD_WINDOW:]

        input_x = np.concatenate([context, x], axis=1)
        ort_inputs = {'input': input_x, 'state': state, 'sr': np.array(VAD_SR, dtype='int64')}
        out, new_state = session.run(None, ort_inputs)

        state = new_state
        context = input_x[:, -context_size:]
        prob = float(out.flatten()[0])
        max_prob_in_chunk = max(max_prob_in_chunk, prob)

    current_prob = max_prob_in_chunk

    # Logic
    if current_prob > VAD_THRESHOLD_START:
        speech_counter += 1
        if speech_counter >= MIN_CONFIRMATION_CHUNKS:
            is_active = True
            last_speech_time = time.time()
    elif current_prob > VAD_THRESHOLD_STOP and is_active:
        last_speech_time = time.time()
    else:
        speech_counter = 0

    if (time.time() - last_speech_time) > HANGOVER:
        is_active = False

    # Output via Delay Line (Prevents audio "pops" and "skips" in Audacity)
    delay_line.append(raw_mono.reshape(-1, 1))
    delayed_data = delay_line.popleft()

    if is_active:
        return np.ascontiguousarray(delayed_data)
    else:
        return np.zeros((BLOCK_SIZE, 1), dtype='float32')

# --- MAIN LOOP ---
loopback_proc = setup_pipewire()
os.environ["PULSE_SINK"] = "VAD_Sink"

def cleanup(signum, frame):
    print("\n[*] Stopping...")
    loopback_proc.terminate()
    sys.exit(0)

signal.signal(signal.SIGINT, cleanup)

try:
    input_dev = sd.query_devices(kind='input')['index']

    print("\n" + "="*60)
    print(f"[*] INPUT MIC: {sd.query_devices(input_dev)['name']}")
    print(f"[*] VAD GATE:  ACTIVE (Start: {VAD_THRESHOLD_START}, Stop: {VAD_THRESHOLD_STOP})")
    print(f"[*] HANGOVER:  {HANGOVER}s")
    print(f"[*] FILTER:    {'ON (100Hz HPF)' if HIGH_PASS_FILTER else 'OFF'}")
    print(f"[*] MODE:      Continuous Delay Line (Fixed 0.5s Latency)")
    print("="*60 + "\n")

    with sd.InputStream(device=input_dev, channels=1, samplerate=IN_SR, blocksize=BLOCK_SIZE) as mic_in, \
         sd.OutputStream(device='pulse', channels=1, samplerate=IN_SR) as v_out:

        while True:
            data, _ = mic_in.read(BLOCK_SIZE)
            processed_data = process_audio(data)
            v_out.write(processed_data)

            # Visual Feedback
            v = int(min(current_vol, 40))
            status = " VOICE  " if is_active else "SILENCE "
            sys.stdout.write(f"\r[{'█'*v}{'-'*(40-v)}] {status} | Prob: {current_prob:.2f} ")
            sys.stdout.flush()

except Exception as e:
    print(f"\n[!] Error: {e}")
    loopback_proc.terminate()