# SVAD - Smart Voice Activity Detection

A real-time Voice Activity Detection (VAD) system using the Silero VAD model to intelligently filter microphone input. The application only passes audio when speech is detected, effectively muting background noise and silence.

## Features

- **Real-time Processing**: Low-latency voice detection with ~0.5s delay line for smooth audio delivery
- **Silero VAD Model**: State-of-the-art pre-trained model for accurate speech detection
- **PipeWire Integration**: Creates a virtual audio cable on Linux systems (works with PulseAudio/PipeWire)
- **Configurable Sensitivity**: Adjustable thresholds for voice start/stop detection
- **Hangover Timer**: Prevents sudden cuts by keeping the gate open briefly after speech ends
- **High-Pass Filter**: Optional 100Hz filter to reduce background rumble and desk noise
- **Visual Feedback**: Real-time display showing volume, probability, and active/silence status

## How It Works

1. Captures audio from your default microphone at 44.1kHz
2. Resamples to 16kHz for VAD processing (Silero model requirement)
3. Analyzes audio chunks using the Silero VAD neural network
4. Opens/closes the audio gate based on speech probability thresholds
5. Routes processed audio through a PipeWire virtual cable as system microphone

## Requirements

- **Operating System**: Linux (requires PulseAudio/PipeWire)
- **Python**: 3.7+
- **Dependencies** (auto-installed):
  - `numpy` - Numerical operations
  - `sounddevice` - Audio I/O
  - `onnxruntime` - Model inference
  - `scipy` - Signal processing

## Installation & Setup

### 1. Clone the Repository

```bash
git clone https://github.com/lachimsun/svad.git
cd svad
```

### 2. Run the Application

```bash
python svad.py
```

The script will automatically install any missing dependencies on first run.

### 3. Configure Your Applications

After starting SVAD:
- Select **"VAD_Source"** or **"VAD_Filtered_Mic"** as your input device in applications (Discord, Zoom, OBS, etc.)
- The system default microphone is automatically set to the VAD output via `wpctl`

## Configuration Parameters

Edit these values in `svad.py` to customize behavior:

| Parameter | Default | Description |
|-----------|---------|-------------|
| `VAD_THRESHOLD_START` | 0.60 | Sensitivity for opening the gate (0.0-1.0). Lower = more sensitive |
| `VAD_THRESHOLD_STOP` | 0.01 | Sensitivity for staying open. Low values prevent cutting off soft consonants |
| `HANGOVER` | 1.0s | "Bridge" time keeping output active after speech ends |
| `MIN_CONFIRMATION_CHUNKS` | 1 | Number of speech blocks required to activate (set to 1 for instant response) |
| `HIGH_PASS_FILTER` | False | Enable 100Hz high-pass filter to reduce low-frequency noise |

## Usage Tips

- **Reduce Background Noise**: Enable `HIGH_PASS_FILTER = True` if you have desk rumble or fan noise
- **More Sensitive Detection**: Lower `VAD_THRESHOLD_START` (e.g., 0.45) for quieter speech
- **Less Sensitive Detection**: Raise `VAD_THRESHOLD_START` (e.g., 0.75) to ignore background chatter
- **Prevent Chopping**: Keep `VAD_THRESHOLD_STOP` very low (0.01) and increase `HANGOVER` if words get cut

## Troubleshooting

### "Could not set system default via wpctl"
Manually select the VAD source in your sound settings or use:
```bash
pactl list short sinks | grep VAD_Source
# Then set as default in your audio GUI
```

### Audio Pops/Cracks
The delay line (0.5s) helps prevent this. If issues persist, try adjusting `BLOCK_SIZE` in the code.

### No Sound Output
1. Ensure PipeWire/PulseAudio is running: `pulseaudio --check`
2. Check that VAD_Source appears in your audio devices
3. Verify the virtual cable was created: `pw-loopback` should be running

## Technical Details

- **Input Sample Rate**: 44.1kHz (standard audio)
- **VAD Processing Rate**: 16kHz (Silero model requirement)
- **Block Size**: 1536 samples (~35ms at 44.1kHz)
- **Latency**: ~0.5 seconds (fixed delay line for smooth output)

## Project Structure

```
SVAD/
├── svad.py                 # Main application script
├── silero_vad_6_2.onnx     # Silero VAD model file (~13MB)
├── .gitignore              # Git ignore rules
└── README.md               # This file
```

## License

This project uses the [Silero VAD](https://github.com/snakers4/silero-vad) model under MIT license.

## Credits

- **Silero VAD Model**: [snakers4/silero-vad](https://github.com/snakers4/silero-vad)
- **Author**: lachimsun

---

**Note**: This tool creates a virtual microphone that only passes audio when speech is detected. Perfect for streaming, calls, and recordings where you want to eliminate background noise automatically!
