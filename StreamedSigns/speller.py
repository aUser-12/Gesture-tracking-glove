import queue
import subprocess
import sys
import threading
from pathlib import Path

SPEAK_PY = Path(__file__).with_name("speak.py")


class Speaker:
    def __init__(self):
        self.jobs = queue.Queue()
        threading.Thread(target=self._run, daemon=True).start()

    def say(self, text):
        self.jobs.put(text)

    def _run(self):
        while True:
            result = subprocess.run([sys.executable, str(SPEAK_PY), self.jobs.get()])
            if result.returncode:
                print("\nspeak.py / pyttsx3 / espeak failed")


class Speller:
    def __init__(self, say, mode="word", step_seconds=0.06,
                 hold_seconds=0.4, rest_seconds=2.0, min_confidence=0.7):
        self.say = say
        self.mode = mode
        self.hold_steps = max(1, round(hold_seconds / step_seconds))
        self.rest_steps = max(1, round(rest_seconds / step_seconds))
        self.min_confidence = min_confidence
        self.current = "rest"
        self.candidate = None
        self.candidate_steps = 0
        self.resting = 0
        self.letters = []

    def update(self, sign, confidence):
        if confidence < self.min_confidence:
            sign = None

        if sign == self.candidate:
            self.candidate_steps += 1
        else:
            self.candidate, self.candidate_steps = sign, 1

        if sign and sign != self.current and self.candidate_steps >= self.hold_steps:
            self.current = sign
            self._accept(sign)

        if self.current == "rest" and sign == "rest":
            self.resting += 1
            if self.resting >= self.rest_steps:
                self.finish_word()

    def _accept(self, sign):
        if sign == "rest":
            self.resting = self.candidate_steps - 1
            if self.mode == "letter":
                self._speak_letters()
        elif len(sign) == 1:
            self.letters.append(sign)
        else:
            self.finish_word()
            self.say(sign)

    def _speak_letters(self):
        for letter in self.letters:
            self.say(letter.upper())
        self.letters.clear()

    def finish_word(self):
        if self.mode == "letter" or len(self.letters) == 1:
            self._speak_letters()
        elif self.letters:
            self.say("".join(self.letters))
            self.letters.clear()
