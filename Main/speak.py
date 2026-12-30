import sys

import pyttsx3

engine = pyttsx3.init()
engine.setProperty("rate", 200)
engine.setProperty("volume", 1.0)
engine.say(" ".join(sys.argv[1:]))
engine.runAndWait()
