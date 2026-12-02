"""
CustomTkinter user interface for Audio Studio.

Heavy processing runs in a background thread so the window never freezes;
results are handed back to the GUI thread with `self.after(...)`.
"""
from __future__ import annotations

import os
import threading
import time
import tkinter as tk
from tkinter import filedialog, messagebox

import customtkinter as ctk
import numpy as np

from . import effects
from .audio_io import (OPEN_FILETYPES, SAVE_FILETYPES, Player, Recorder,
                       load_audio, save_audio)
from .realtime import LiveVoiceChanger

ACCENT = "#3b8ed0"
WAVE_BG = "#1b1b1f"
MAX_UNDO = 10
FX_CHOICES = ["None", "Robot", "Echo", "Radio", "Distort"]


def fx_from_label(label: str) -> str | None:
    return None if label == "None" else label.lower()


def fx_to_label(fx: str | None) -> str:
    return "None" if fx is None else fx.capitalize()


class VoiceControls:
    """Preset menu + pitch slider + effect menu (used by two tabs)."""

    def __init__(self, parent, on_change=None) -> None:
        self.on_change = on_change
        self.preset = ctk.StringVar(value="Normal")
        self.pitch = ctk.DoubleVar(value=0)
        self.fx = ctk.StringVar(value="None")

        ctk.CTkLabel(parent, text="Preset").grid(row=0, column=0, padx=10, pady=8, sticky="w")
        ctk.CTkOptionMenu(parent, values=list(effects.PRESETS), variable=self.preset,
                          command=self._preset_chosen).grid(row=0, column=1, padx=10, pady=8, sticky="ew")

        self.pitch_label = ctk.CTkLabel(parent, text="Pitch: 0 semitones")
        self.pitch_label.grid(row=1, column=0, padx=10, pady=8, sticky="w")
        ctk.CTkSlider(parent, from_=-12, to=12, number_of_steps=24, variable=self.pitch,
                      command=self._changed).grid(row=1, column=1, padx=10, pady=8, sticky="ew")

        ctk.CTkLabel(parent, text="Effect").grid(row=2, column=0, padx=10, pady=8, sticky="w")
        ctk.CTkOptionMenu(parent, values=FX_CHOICES, variable=self.fx,
                          command=self._changed).grid(row=2, column=1, padx=10, pady=8, sticky="ew")
        parent.grid_columnconfigure(1, weight=1)

    def _preset_chosen(self, name: str) -> None:
        p = effects.PRESETS[name]
        self.pitch.set(p["pitch"])
        self.fx.set(fx_to_label(p["fx"]))
        self._changed()

    def _changed(self, *_):
        self.pitch_label.configure(text=f"Pitch: {int(self.pitch.get()):+d} semitones")
        if self.on_change:
            self.on_change()

    def values(self) -> tuple[float, str | None]:
        return float(self.pitch.get()), fx_from_label(self.fx.get())


class AudioStudioApp(ctk.CTk):
    def __init__(self) -> None:
        super().__init__()
        ctk.set_appearance_mode("dark")
        ctk.set_default_color_theme("blue")
        self.title("Audio Studio — Audio Manipulation & Voice Changer")
        self.geometry("920x680")
        self.minsize(760, 600)

        # State
        self.audio: np.ndarray | None = None
        self.original: np.ndarray | None = None
        self.sr: int = 44100
        self.source_name = ""
        self.history: list[np.ndarray] = []
        self.busy = False
        self._play_start = 0.0
        self._playhead_job = None

        self.player = Player()
        self.recorder = Recorder()
        self.live = LiveVoiceChanger()

        self._build_ui()
        self._refresh()
        self.protocol("WM_DELETE_WINDOW", self._on_close)

    # ================================================================ layout
    def _build_ui(self) -> None:
        self.grid_columnconfigure(0, weight=1)
        self.grid_rowconfigure(2, weight=1)

        # --- toolbar ------------------------------------------------------
        bar = ctk.CTkFrame(self)
        bar.grid(row=0, column=0, padx=12, pady=(12, 6), sticky="ew")
        self.btn_open = ctk.CTkButton(bar, text="📂 Open", width=100, command=self.open_file)
        self.btn_rec = ctk.CTkButton(bar, text="⏺ Record", width=130, command=self.toggle_record,
                                     fg_color="#b23b3b", hover_color="#8f2f2f")
        self.btn_save = ctk.CTkButton(bar, text="💾 Save As", width=100, command=self.save_file)
        self.btn_undo = ctk.CTkButton(bar, text="↶ Undo", width=90, command=self.undo)
        self.btn_reset = ctk.CTkButton(bar, text="⟲ Reset", width=90, command=self.reset)
        for i, b in enumerate((self.btn_open, self.btn_rec, self.btn_save,
                               self.btn_undo, self.btn_reset)):
            b.grid(row=0, column=i, padx=6, pady=8)
        self.info = ctk.CTkLabel(bar, text="", anchor="e")
        self.info.grid(row=0, column=10, padx=10, sticky="e")
        bar.grid_columnconfigure(10, weight=1)

        # --- waveform + transport ----------------------------------------
        wave_frame = ctk.CTkFrame(self)
        wave_frame.grid(row=1, column=0, padx=12, pady=6, sticky="ew")
        wave_frame.grid_columnconfigure(0, weight=1)
        self.canvas = tk.Canvas(wave_frame, height=170, bg=WAVE_BG, highlightthickness=0)
        self.canvas.grid(row=0, column=0, columnspan=3, padx=8, pady=(8, 4), sticky="ew")
        self.canvas.bind("<Configure>", lambda e: self.draw_waveform())
        transport = ctk.CTkFrame(wave_frame, fg_color="transparent")
        transport.grid(row=1, column=0, pady=(0, 8))
        self.btn_play = ctk.CTkButton(transport, text="▶ Play", width=110, command=self.play)
        self.btn_stop = ctk.CTkButton(transport, text="■ Stop", width=110, command=self.stop_playback)
        self.btn_play.grid(row=0, column=0, padx=6)
        self.btn_stop.grid(row=0, column=1, padx=6)

        # --- tabs ---------------------------------------------------------
        tabs = ctk.CTkTabview(self)
        tabs.grid(row=2, column=0, padx=12, pady=6, sticky="nsew")
        self._build_speed_tab(tabs.add("Speed & Reverse"))
        self._build_voice_tab(tabs.add("Voice Changer"))
        self._build_live_tab(tabs.add("Live Voice"))

        # --- status bar ---------------------------------------------------
        self.status = ctk.CTkLabel(self, text="Ready", anchor="w")
        self.status.grid(row=3, column=0, padx=16, pady=(0, 8), sticky="ew")

    def _build_speed_tab(self, tab) -> None:
        tab.grid_columnconfigure(1, weight=1)
        self.speed = ctk.DoubleVar(value=1.0)
        self.speed_label = ctk.CTkLabel(tab, text="Speed: 1.00×", width=120, anchor="w")
        self.speed_label.grid(row=0, column=0, padx=10, pady=10, sticky="w")
        ctk.CTkSlider(tab, from_=0.25, to=3.0, number_of_steps=55, variable=self.speed
                      ).grid(row=0, column=1, padx=10, pady=10, sticky="ew")
        self.speed.trace_add("write", lambda *_: self.speed_label.configure(
            text=f"Speed: {self.speed.get():.2f}×"))

        self.keep_pitch = ctk.BooleanVar(value=True)
        ctk.CTkCheckBox(tab, text="Keep original pitch (time-stretch). "
                                  "Untick for tape-style speed change.",
                        variable=self.keep_pitch).grid(row=1, column=0, columnspan=2,
                                                       padx=10, pady=6, sticky="w")
        row = ctk.CTkFrame(tab, fg_color="transparent")
        row.grid(row=2, column=0, columnspan=2, pady=14)
        ctk.CTkButton(row, text="Apply Speed", command=self.apply_speed).grid(row=0, column=0, padx=8)
        ctk.CTkButton(row, text="⇄ Reverse Audio", command=self.apply_reverse).grid(row=0, column=1, padx=8)

    def _build_voice_tab(self, tab) -> None:
        holder = ctk.CTkFrame(tab, fg_color="transparent")
        holder.pack(fill="x", padx=10, pady=6)
        self.voice = VoiceControls(holder)
        ctk.CTkButton(tab, text="Apply Voice Effect", command=self.apply_voice).pack(pady=14)

    def _build_live_tab(self, tab) -> None:
        ctk.CTkLabel(tab, text="🎧 Use headphones — speakers will feed back into the mic.",
                     text_color="#e0a040").pack(anchor="w", padx=10, pady=(6, 2))
        self.device_label = ctk.CTkLabel(tab, text="", anchor="w", justify="left")
        self.device_label.pack(anchor="w", padx=10, pady=(0, 6))
        holder = ctk.CTkFrame(tab, fg_color="transparent")
        holder.pack(fill="x", padx=10)
        self.live_voice = VoiceControls(holder, on_change=self._live_params_changed)
        self.btn_live = ctk.CTkButton(tab, text="🎙 Start Live Voice", command=self.toggle_live,
                                      fg_color="#2e8b57", hover_color="#246b43")
        self.btn_live.pack(pady=12)
        try:
            mic, out = LiveVoiceChanger.device_names()
            self.device_label.configure(text=f"Input: {mic}\nOutput: {out}")
        except Exception as e:  # no audio devices / PortAudio missing
            self.device_label.configure(text=f"Audio devices unavailable: {e}")

    # ============================================================== helpers
    def _set_status(self, text: str) -> None:
        self.status.configure(text=text)

    def _refresh(self) -> None:
        has = self.audio is not None
        state = "normal" if has and not self.busy else "disabled"
        for b in (self.btn_save, self.btn_play, self.btn_reset):
            b.configure(state=state)
        self.btn_undo.configure(state="normal" if self.history and not self.busy else "disabled")
        if has:
            dur = len(self.audio) / self.sr
            ch = "mono" if self.audio.shape[1] == 1 else f"{self.audio.shape[1]} ch"
            self.info.configure(text=f"{self.source_name}  •  {dur:.2f}s  •  {self.sr} Hz  •  {ch}")
        else:
            self.info.configure(text="No audio loaded")
        self.draw_waveform()

    def _set_new_audio(self, audio: np.ndarray, sr: int, name: str) -> None:
        self.audio, self.original, self.sr = audio, audio.copy(), sr
        self.source_name = name
        self.history.clear()
        self._refresh()

    def _require_audio(self) -> bool:
        if self.audio is None:
            messagebox.showinfo("No audio", "Open a file or record something first.")
            return False
        return not self.busy

    def _run_async(self, label: str, func) -> None:
        """Run func(audio) in a worker thread, then replace the audio."""
        if not self._require_audio():
            return
        self.stop_playback()
        self.busy = True
        self._refresh()
        self._set_status(f"{label}…")
        source = self.audio

        def worker():
            try:
                result, err = func(source), None
            except Exception as e:
                result, err = None, e
            self.after(0, self._finish_async, label, result, err)

        threading.Thread(target=worker, daemon=True).start()

    def _finish_async(self, label, result, err) -> None:
        self.busy = False
        if err is not None:
            messagebox.showerror("Processing failed", str(err))
            self._set_status(f"{label} failed")
        else:
            self.history.append(self.audio)
            del self.history[:-MAX_UNDO]
            self.audio = result
            self._set_status(f"{label} — done")
        self._refresh()

    # ============================================================ waveform
    def draw_waveform(self) -> None:
        c = self.canvas
        c.delete("all")
        w, h = max(c.winfo_width(), 10), max(c.winfo_height(), 10)
        mid = h / 2
        c.create_line(0, mid, w, mid, fill="#333")
        if self.audio is None or len(self.audio) == 0:
            c.create_text(w / 2, mid, text="Open a file or record to begin",
                          fill="#777", font=("Segoe UI", 12))
            return
        mono = self.audio.mean(axis=1)
        per = int(np.ceil(len(mono) / w))
        padded = np.pad(mono, (0, per * w - len(mono)))
        blocks = padded.reshape(w, per)
        lo, hi = blocks.min(axis=1), blocks.max(axis=1)
        scale = (h / 2 - 6) / max(np.max(np.abs(mono)), 1e-6)
        for x in range(w):
            c.create_line(x, mid - hi[x] * scale, x, mid - lo[x] * scale + 1, fill=ACCENT)

    def _tick_playhead(self) -> None:
        if self.audio is None:
            return
        dur = len(self.audio) / self.sr
        t = time.perf_counter() - self._play_start
        self.canvas.delete("playhead")
        if t >= dur:
            self._playhead_job = None
            return
        x = t / dur * self.canvas.winfo_width()
        self.canvas.create_line(x, 0, x, self.canvas.winfo_height(),
                                fill="#ff5555", width=2, tags="playhead")
        self._playhead_job = self.after(30, self._tick_playhead)

    # ============================================================== actions
    def open_file(self) -> None:
        if self.recorder.is_recording:
            return
        path = filedialog.askopenfilename(title="Open audio", filetypes=OPEN_FILETYPES)
        if not path:
            return
        try:
            audio, sr = load_audio(path)
        except Exception as e:
            messagebox.showerror("Could not open file", str(e))
            return
        self.stop_playback()
        self._set_new_audio(audio, sr, os.path.basename(path))
        self._set_status(f"Loaded {os.path.basename(path)}")

    def save_file(self) -> None:
        if not self._require_audio():
            return
        base = os.path.splitext(self.source_name)[0] or "audio"
        path = filedialog.asksaveasfilename(title="Save audio", defaultextension=".wav",
                                            initialfile=f"{base}_edited.wav",
                                            filetypes=SAVE_FILETYPES)
        if not path:
            return
        try:
            save_audio(path, self.audio, self.sr)
            self._set_status(f"Saved {path}")
        except Exception as e:
            messagebox.showerror("Could not save", f"{e}\n\nTry saving as WAV instead.")

    def toggle_record(self) -> None:
        if self.recorder.is_recording:
            audio, sr = self.recorder.stop()
            self.btn_rec.configure(text="⏺ Record")
            self.btn_open.configure(state="normal")
            if len(audio) < sr * 0.1:
                self._set_status("Recording too short — discarded")
                return
            self._set_new_audio(audio, sr, "Recording")
            self._set_status(f"Recorded {len(audio) / sr:.1f}s")
            return
        if self.live.running:
            messagebox.showinfo("Live mode on", "Stop Live Voice before recording.")
            return
        try:
            self.stop_playback()
            self.recorder.start()
        except Exception as e:
            messagebox.showerror("Microphone error", str(e))
            return
        self.btn_rec.configure(text="⏹ Stop Recording")
        self.btn_open.configure(state="disabled")
        self._set_status("Recording… press Stop Recording when done")

    def play(self) -> None:
        if not self._require_audio():
            return
        try:
            self.player.play(self.audio, self.sr)
        except Exception as e:
            messagebox.showerror("Playback error", str(e))
            return
        self._play_start = time.perf_counter()
        if self._playhead_job:
            self.after_cancel(self._playhead_job)
        self._tick_playhead()

    def stop_playback(self) -> None:
        try:
            self.player.stop()
        except Exception:
            pass
        if self._playhead_job:
            self.after_cancel(self._playhead_job)
            self._playhead_job = None
        self.canvas.delete("playhead")

    def undo(self) -> None:
        if self.history and not self.busy:
            self.stop_playback()
            self.audio = self.history.pop()
            self._set_status("Undone")
            self._refresh()

    def reset(self) -> None:
        if self.original is not None and not self.busy:
            self.stop_playback()
            self.history.append(self.audio)
            self.audio = self.original.copy()
            self._set_status("Reset to original")
            self._refresh()

    def apply_speed(self) -> None:
        factor = round(float(self.speed.get()), 2)
        keep = bool(self.keep_pitch.get())
        mode = "keep pitch" if keep else "tape"
        self._run_async(f"Speed {factor:.2f}× ({mode})",
                        lambda a: effects.change_speed(a, self.sr, factor, keep))

    def apply_reverse(self) -> None:
        self._run_async("Reverse", effects.reverse)

    def apply_voice(self) -> None:
        semitones, fx = self.voice.values()
        self._run_async(f"Voice: {semitones:+.0f} st, {fx_to_label(fx)}",
                        lambda a: effects.apply_voice(a, self.sr, semitones, fx))

    # ================================================================= live
    def _live_params_changed(self) -> None:
        self.live.set_params(*self.live_voice.values())

    def toggle_live(self) -> None:
        if self.live.running:
            self.live.stop()
            self.btn_live.configure(text="🎙 Start Live Voice", fg_color="#2e8b57")
            self._set_status("Live voice stopped")
            return
        if self.recorder.is_recording:
            messagebox.showinfo("Recording", "Stop recording before starting live mode.")
            return
        self.stop_playback()
        self._live_params_changed()
        try:
            self.live.start()
        except Exception as e:
            messagebox.showerror("Live voice error", str(e))
            return
        self.btn_live.configure(text="⏹ Stop Live Voice", fg_color="#b23b3b")
        self._set_status("Live voice running — change settings while you talk")

    def _on_close(self) -> None:
        for stop in (self.live.stop, self.stop_playback):
            try:
                stop()
            except Exception:
                pass
        if self.recorder.is_recording:
            self.recorder.stop()
        self.destroy()
