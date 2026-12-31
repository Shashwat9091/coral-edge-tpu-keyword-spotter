from __future__ import print_function

import argparse
import os
import subprocess
import sys
import time

import model
from pykeyboard import PyKeyboard


class CustomVoiceControl(object):

  def __init__(self):

    self._keyboard = PyKeyboard()
    self._notepad_process = None

    self._command_lookup = {
        "left": self._keyboard.left_key,
        "right": self._keyboard.right_key,
        "up": self._keyboard.up_key,
        "down": self._keyboard.down_key,
        "shift": self._keyboard.shift_key
    }


  def find_edge(self):

    paths = [
        os.path.expandvars(
            r"%ProgramFiles(x86)%\Microsoft\Edge\Application\msedge.exe"
        ),

        os.path.expandvars(
            r"%ProgramFiles%\Microsoft\Edge\Application\msedge.exe"
        )
    ]

    for path in paths:

      if os.path.exists(path):
        return path

    return None


  def open_new_edge_tab(self):

    edge = self.find_edge()

    if edge is None:

      print("ERROR: Microsoft Edge executable not found.")
      return

    print("ACTION: Opening new Microsoft Edge tab")

    subprocess.Popen([
        edge,
        "--new-tab",
        "about:blank"
    ])


  def open_youtube_same_tab(self):

    print("ACTION: Opening YouTube in current Edge tab")

    # Focus address bar
    self._keyboard.press_keys([
        self._keyboard.control_key,
        "l"
    ])

    time.sleep(0.3)

    # Type YouTube URL
    self._keyboard.type_string(
        "https://www.youtube.com"
    )

    # Press Enter
    self._keyboard.tap_key(
        self._keyboard.enter_key
    )


  def open_notepad(self):

    print("ACTION: Opening Notepad")

    self._notepad_process = subprocess.Popen([
        "notepad.exe"
    ])


  def close_notepad(self):

    print("ACTION: Closing Notepad")

    if (
        self._notepad_process is not None
        and
        self._notepad_process.poll() is None
    ):

      self._notepad_process.terminate()

    else:

      subprocess.run(
          [
              "taskkill",
              "/IM",
              "notepad.exe",
              "/F"
          ],
          stdout=subprocess.DEVNULL,
          stderr=subprocess.DEVNULL
      )


  def close_edge(self):

    print("ACTION: Closing Microsoft Edge")

    subprocess.run(
        [
            "taskkill",
            "/IM",
            "msedge.exe",
            "/F"
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL
    )


  def close_youtube_tab(self):

    print("ACTION: Closing current Edge tab")

    self._keyboard.press_keys([
        self._keyboard.control_key,
        "w"
    ])


  def run_normal_key(self, command):

    # Single key:
    # m, r, 0, 1, 2 ... or space
    if len(command) == 1:

      self._keyboard.tap_key(command)

      return


    # Arrow keys
    if command in self._command_lookup:

      self._keyboard.tap_key(
          self._command_lookup[command]
      )

      return


    # Keyboard combinations:
    # shift+n, shift+p, etc.
    if "+" in command:

      keys = command.split("+")

      press_list = []

      for key in keys:

        if len(key) == 1:

          press_list.append(key)

        elif key in self._command_lookup:

          press_list.append(
              self._command_lookup[key]
          )

        else:

          print("Can't parse:", command)

          return

      self._keyboard.press_keys(
          press_list
      )

      return


    print("Unknown action:", command)


  def run_command(self, command):

    print("COMMAND RECEIVED:", command)


    # -----------------------------------
    # OUR CUSTOM COMMANDS
    # -----------------------------------

    if command == "OPEN_NEW_EDGE_TAB":

      self.open_new_edge_tab()


    elif command == "OPEN_YOUTUBE_SAME_TAB":

      self.open_youtube_same_tab()


    elif command == "OPEN_NOTEPAD":

      self.open_notepad()


    elif command == "CLOSE_EDGE":

      self.close_edge()


    elif command == "CLOSE_YOUTUBE_TAB":

      self.close_youtube_tab()


    elif command == "CLOSE_NOTEPAD":

      self.close_notepad()


    # -----------------------------------
    # GOOGLE'S ORIGINAL KEYBOARD COMMANDS
    # -----------------------------------

    else:

      self.run_normal_key(command)



def main():

  parser = argparse.ArgumentParser()

  model.add_model_flags(parser)

  args = parser.parse_args()


  interpreter = model.make_interpreter(
      args.model_file
  )

  interpreter.allocate_tensors()


  mic = (
      args.mic
      if args.mic is None
      else int(args.mic)
  )


  voice_control = CustomVoiceControl()


  sys.stdout.write(
      "----------------------------------\n"
  )

  sys.stdout.write(
      "Custom Coral Voice Control\n"
  )

  sys.stdout.write(
      "Google defaults + custom commands\n"
  )

  sys.stdout.write(
      "----------------------------------\n"
  )


  model.classify_audio(

      mic,

      interpreter,

      labels_file=
      "config/labels_gc2.raw.txt",

      commands_file=
      "config/commands_custom_windows.txt",

      dectection_callback=
      voice_control.run_command,

      sample_rate_hz=
      int(args.sample_rate_hz),

      num_frames_hop=
      int(args.num_frames_hop)
  )



if __name__ == "__main__":

  main()