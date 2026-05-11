import pyttsx3


class TextToSpeech:
    def __init__(self, rate: int = 180, volume: float = 1.0, voice_index: int = 0):
        self.rate = rate
        self.volume = volume
        self.voice_index = voice_index

    def _create_engine(self):
        engine = pyttsx3.init()
        engine.setProperty("rate", self.rate)
        engine.setProperty("volume", self.volume)

        voices = engine.getProperty("voices")
        if voices and 0 <= self.voice_index < len(voices):
            engine.setProperty("voice", voices[self.voice_index].id)

        return engine

    def speak(self, text: str) -> None:
        if not text:
            return

        engine = self._create_engine()

        try:
            if engine.isBusy():
                engine.stop()

            engine.say(text)
            engine.runAndWait()
            engine.stop()
        except Exception as e:
            print(f"TTS error: {e}")
        finally:
            try:
                engine.stop()
            except Exception:
                pass