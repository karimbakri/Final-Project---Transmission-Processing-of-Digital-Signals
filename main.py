"""Audio Studio — entry point. Run with:  python main.py"""
from audio_studio.gui import AudioStudioApp


def main() -> None:
    app = AudioStudioApp()
    app.mainloop()


if __name__ == "__main__":
    main()
