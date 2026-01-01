#!/usr/bin/env python3
import subprocess,speech_recognition,json,ast
r = speech_recognition.Recognizer()
with speech_recognition.Microphone() as source:
    
    r.adjust_for_ambient_noise(source,duration=0.5)
    print("Please say your command:")
    audio = r.listen(source,timeout=20,phrase_time_limit=30)
try:
    command = r.recognize_google(audio)
    print("You said: " + command)
except speech_recognition.UnknownValueError:
    print("Sorry, I could not understand the audio.")
    exit(1)
except Exception as e:
    print("An error occurred: {0}".format(e))
result = subprocess.run(["python", "devices.py", "--command", command],capture_output=True,text=True)
if result.returncode != 0:
    print(f"Error processing command: {result.stderr}")
    exit(1)

try:
    output = json.loads(result.stdout)
except json.JSONDecodeError:
    print(f"Error: Invalid response from devices.py, being {result.stdout}")
    exit(1)

print(output)

# ===========================
# Update StateMachine
# ===========================

try:
    with open("statemachine/state.json", "r") as f:
        state_data = json.load(f)
except (FileNotFoundError, json.JSONDecodeError):
    print("Error: state.json is not valid or missing. Creating new state file.")
    state_data = {"locations": {}}

try:
    state_data["locations"][output["location"]][output["device"]]["currentState"] = output["state"]
except KeyError:
    print("Warning: Device or location not found in state machine.")
    print("Adding them now.")
    if output["location"] not in state_data["locations"]:
        state_data["locations"][output["location"]] = {}
    if output["device"] not in state_data["locations"][output["location"]]:
        state_data["locations"][output["location"]][output["device"]] = {"currentState": 0}
    state_data["locations"][output["location"]][output["device"]]["currentState"] = output["state"]

with open("statemachine/state.json", "w") as f:
    json.dump(state_data, f, indent=4)