# JARVIS for Hyprland / Wayland

Native Linux AI voice assistant daemon powered by a local **OmniRoute** OpenAI-compatible gateway, **openWakeWord + faster-whisper** with Hinglish/stutter preprocessing, **Edge-TTS (Hindi/Hinglish) + Piper offline fallback** with barge-in interruption, **SQLite FTS5 memory**, policy-gated Hyprland/Linux system automation, and a **Red/Cyan Tauri v2 HUD overlay**.

## Quick Setup (Your Linux / Hyprland Laptop)

```bash
cd jarvis-hyprland
python3 -m venv .venv
source .venv/bin/activate

# Core + OmniRoute + WebSocket daemon + tests
pip install -e ".[dev]"

# Full audio pipeline (PipeWire mic, faster-whisper, ONNX Runtime) + Edge-TTS
pip install -e ".[audio,tts]"

# Python 3.12+ / 3.14 (CachyOS/Arch): openwakeword pulls tflite-runtime which has no wheels.
# Install its ONNX deps and openwakeword with --no-deps (jarvis defaults to inference_framework="onnx"):
pip install -e ".[wakeword-onnx]" && pip install --no-deps openwakeword
# Download the default wake-word ONNX model once:
python -c "import openwakeword.utils; openwakeword.utils.download_models()"

# Configure OmniRoute endpoint & key (never commit .env!)
cp .env.example .env
# Edit .env: set OMNIROUTE_BASE_URL (default http://localhost:20128/v1) and OMNIROUTE_API_KEY
```

> **Note:** If you maintain a custom `~/.config/jarvis/jarvis.toml`, update `browser = "brave"` under `[apps]` (default is now Brave with `brave`/`brave-browser` fallback) and `wake_word_framework = "onnx"` under `[audio]`. If `openwakeword` or `torch` isn't installed, `jarvisd --enable-audio` automatically falls back to Push-To-Talk (`Super+Space`) + `EnergyVAD` instead of crashing.

### System Packages (Arch / CachyOS / Hyprland)
```bash
sudo pacman -S wireplumber brightnessctl lm_sensors gvfs libnotify portaudio \
  webkit2gtk-4.1 gtk3 librsvg openssl base-devel
```
Optional offline TTS fallback: install `piper-tts` and set `piper_model = "/path/to/voice.onnx"` under `[tts]` in `~/.config/jarvis/jarvis.toml`.

### Zsh Powerlevel10k Wizard Popping Up in New Terminals
If new terminal windows trigger the Powerlevel10k configuration wizard, either run `p10k configure` once or add this near the top of `~/.zshrc`:
```zsh
POWERLEVEL9K_DISABLE_CONFIGURATION_WIZARD=true
[[ ! -f ~/.p10k.zsh ]] || source ~/.p10k.zsh
```

## Running the Daemon (`jarvisd`) & `systemd --user`

```bash
# Foreground mock test (no hardware changes, TTS muted by default in mock mode)
jarvisd --mock

# Live laptop run (PipeWire wake word + Hinglish STT + Edge-TTS/Piper barge-in)
jarvisd --enable-audio

# Autostart with systemd --user
mkdir -p ~/.config/systemd/user
cp config/jarvisd.service ~/.config/systemd/user/jarvisd.service
systemctl --user daemon-reload
systemctl --user enable --now jarvisd.service
```

## CLI Controls (`jarvisctl`) & Diagnostics

```bash
jarvisctl status
jarvisctl toggle          # Arms push-to-talk (also interrupts TTS speech)
jarvisctl mute toggle
jarvisctl ask --via-daemon "volume 40 kar do aur CPU temp batao"
jarvisctl confirm         # or cancel

# Persistent SQLite FTS5 notes, conversation history, and redacted audit log
jarvisctl notes save "Hyprland rice" "Switch border glow to cyan/red theme" --tags "ui,hyprland" --pin
jarvisctl notes search "hyprland"
jarvisctl history
jarvisctl audit

# Diagnostics & Latency Benchmark
jarvisctl health
jarvisctl models
jarvisctl tools
jarvisctl preprocess "arre yaar o-o-open open the the terminal"
jarvisctl test-audio sample.wav
python3 scripts/benchmark.py                 # add --live-omniroute to time your gateway
pytest
```

## Building the Red/Cyan Tauri v2 HUD (`hud/`)

The Tauri v2 overlay reads `~/.local/share/jarvis/daemon.token` natively on startup and connects securely over loopback `ws://127.0.0.1:8765`.

```bash
cd hud
npm install
npm run dev     # live overlay connected to running jarvisd
npm run build   # builds target/release/jarvis-hud
```

Then source [config/hyprland-snippet.conf](config/hyprland-snippet.conf) from `~/.config/hypr/hyprland.conf` (update the absolute paths inside the snippet first).

## Completed Roadmap
- **Phase 1:** Config loader, Hinglish/stutter STT preprocessor, audio adapters, 4-tier safety policy + audit logger, Hyprland/Linux tools (with mock mode), OmniRoute client + tool-calling loop, `jarvisctl` CLI.
- **Phase 2:** SQLite + FTS5 memory store, rolling OmniRoute summarization, live system-state snapshot injection (untrusted-data framed), notes/facts tools, `jarvisd` daemon with loopback token-authenticated WebSocket + `0600` Unix socket IPC, extended `jarvisctl` controls.
- **Phase 3:** Interactive Red/Cyan HUD preview artifact, zero-dependency Tauri v2 overlay (`hud/`) with native token reader, XSS-safe DOM rendering, strict loopback CSP, Canvas arc-reactor/waveform, TTL confirmation gate, and Hyprland rules snippet.
- **Phase 4:** Live `VoicePipeline` background loop (pre-roll, wake word, PTT, VAD, `faster-whisper`, RMS broadcasts), `Edge-TTS` (auto Hindi/Hinglish voice) + `Piper` offline fallback, instant barge-in cancellation across wake/toggle/mute/ask/cancel, `systemd --user` service unit, and latency benchmark script.
