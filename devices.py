#!/usr/bin/env python3
# ^
# | Yes, thats a shebang. Unfortunately, I'm on windows
from mlout import SimpleMapper
import argparse,json


class EmptyModelError(Exception):
    pass

ai = SimpleMapper()
try:
    ai.load("data/model")
except Exception as e:
    print("Model not found, creating a new one.")
    print("Error details:", e)

parser = argparse.ArgumentParser(description="IoT device Command Processor")
parser.add_argument("--train", type=str, help="train the model with a new device (e.g. 'fan in living room')")
parser.add_argument("--command", type=str, help="the command to process")
parser.add_argument("--list", action="store_true", help="list all trained devices")
parser.add_argument("--retrain", action="store_true", help="retrain the model with existing data")

args = parser.parse_args()

if args.command:
    if not ai.is_trained():
        raise EmptyModelError("The model is empty. Please train the model first.")

    result = ai.predict(args.command)
    print(json.dumps(result))

elif args.train:
    raw = args.train.lower().strip()

    if " in " not in raw:
        raise ValueError("Training format must be: '<device> in <location>'")

    device, location = raw.split(" in ", 1)

    output_on = {
        "device": device,
        "location": location,
        "state": 1
    }
    output_off = {
        "device": device,
        "location": location,
        "state": 0
    }

    if any(
        o.get("device") == device and o.get("location") == location
        for o in ai.list_outputs()
    ):
        print("This device is already trained.")
    else:
        # ON examples
        ai.add_example(f"turn on the {device} in the {location}", output_on)
        ai.add_example(f"switch on the {device} in the {location}", output_on)
        ai.add_example(f"activate the {device} in the {location}", output_on)
        ai.add_example(f"power on the {device} in the {location}", output_on)

        # OFF examples
        ai.add_example(f"turn off the {device} in the {location}", output_off)
        ai.add_example(f"switch off the {device} in the {location}", output_off)
        ai.add_example(f"deactivate the {device} in the {location}", output_off)
        ai.add_example(f"power off the {device} in the {location}", output_off)

        ai.train()
        ai.save("data/model")
        print("Training complete.")

elif args.list:
    if not ai.is_trained():
        raise EmptyModelError("The model is empty. Please train first.")

    devices = set()
    for o in ai.list_outputs():
        devices.add(f"{o['device']} in {o['location']}")

    print("Trained devices:")
    for d in sorted(devices):
        print("- " + d)

elif args.retrain:
    ai.train()
    ai.save("data/model")
    print("Model retrained.")

else:
    parser.print_help()
