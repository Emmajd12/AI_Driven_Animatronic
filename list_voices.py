import pyttsx3

engine = pyttsx3.init()
voices = engine.getProperty("voices")

for i, voice in enumerate(voices):
    print(f"{i}:")
    print(f"  id   = {voice.id}")
    print(f"  name = {getattr(voice, 'name', 'N/A')}")
    print(f"  langs= {getattr(voice, 'languages', 'N/A')}")
    print()