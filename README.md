# Audio Studio — Audio Manipulation & Voice Changer

A desktop Python application with a CustomTkinter GUI for editing audio and changing voices, both on files and live from the microphone.

## Features

**Audio manipulation**
- Speed up / slow down from 0.25× to 3×, in two modes:
  - *Keep pitch* (time-stretch, phase vocoder): tempo changes, the voice stays natural.
  - *Tape style* (resampling): pitch rises and falls with speed, like a record player.
- Reverse audio.

**Voice changer (files)**
- Presets: Normal, Chipmunk, Deep, Monster, Robot, Alien, Echo Hall, Radio.
- Pitch slider from −12 to +12 semitones; duration is not changed.
- Extra effects: Robot (ring modulation), Echo, Radio (band-pass and saturation), Distort.

**Live voice changer**
- Real-time microphone → speakers/headphones with the same presets, pitch slider and effects.
- Settings can be changed while you speak.

**General**
- Open WAV, MP3, FLAC, OGG (M4A if ffmpeg is installed), or record from the microphone.
- Waveform view with a playhead, Play/Stop, Undo (10 steps), Reset to original.
- Save as WAV, FLAC, OGG or MP3.
- Processing runs in a background thread, so the window never freezes.

## Installation

Requires Python 3.10 or newer.

```bash
pip install -r requirements.txt
python main.py
```

On Linux you may also need: `sudo apt install python3-tk libportaudio2`.

## Project structure

```
voice_studio/
├── main.py                  # Entry point
├── requirements.txt
├── audio_studio/
│   ├── effects.py           # Offline DSP: speed, reverse, pitch, presets, effects
│   ├── realtime.py          # Live DSP (LiveProcessor) + microphone stream
│   ├── audio_io.py          # Load/save files, recording, playback
│   └── gui.py               # CustomTkinter interface
└── tests/
    └── test_effects.py      # Unit tests (no audio hardware needed)
```

The GUI only calls the DSP modules. The DSP modules do not import the GUI, so every effect can be tested on its own.

## How it works

| Feature | Technique |
|---|---|
| Speed, keep pitch | Phase-vocoder time stretching (`librosa.effects.time_stretch`) |
| Speed, tape style | High-quality resampling: audio treated as recorded at `sr × factor` |
| Reverse | Array reversal along the time axis |
| Pitch shift (files) | Time stretch + resample (`librosa.effects.pitch_shift`) |
| Pitch shift (live) | Delay-line granular shifter: two read heads moving at speed `2^(n/12)` through a 40 ms buffer, cross-faded with Hann windows |
| Robot | Ring modulation with a 40 Hz sine wave |
| Echo | Feedback delay (250 ms, 0.45 feedback) |
| Radio | 4th-order Butterworth band-pass 300–3400 Hz + tanh saturation |
| Distort | tanh soft clipping |

Live mode processes 512-sample blocks (about 12 ms at 44.1 kHz). The phase vocoder used for files gives better quality, but it is too slow to run inside the audio callback, so live mode uses the lighter delay-line method instead.

## Running the tests

```bash
python -m unittest discover tests
```

The tests measure the dominant frequency with an FFT. They check that, for example, a +12 semitone shift turns 440 Hz into 880 Hz both offline and live, that 2× speed with pitch kept halves the duration without changing the frequency, and that every preset stays within [−1, 1].

## Notes

- Use headphones in live mode, or the speakers will feed back into the microphone.
- Live-mode latency depends on your sound card; on Windows, ASIO/WASAPI devices give the lowest latency.
- Saving MP3 needs libsndfile 1.1 or newer, which the current `soundfile` wheels include.
