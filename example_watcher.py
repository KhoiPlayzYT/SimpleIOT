#!/usr/bin/env python3
"""
Example integration script showing how to watch state.json for changes.
This demonstrates the simple integration pattern for connecting to real devices.
"""

import json
import time
from pathlib import Path
from typing import Dict, Any


class StateWatcher:
    """Simple file watcher for state.json changes."""

    def __init__(self, state_file: str = "statemachine/state.json"):
        self.state_file = Path(state_file)
        self.last_mtime = 0
        self.current_state = {}

    def load_state(self) -> Dict[str, Any]:
        """Load current state from file."""
        if not self.state_file.exists():
            return {"locations": {}}

        try:
            with open(self.state_file, 'r') as f:
                return json.load(f)
        except (json.JSONDecodeError, FileNotFoundError):
            print("Warning: Could not read state file")
            return {"locations": {}}

    def on_state_change(self, location: str, device: str, state: int):
        """
        Override this method to handle device state changes.
        This is where you would control your actual IoT devices.
        """
        print(f"Device state changed: {device} in {location} -> {state}")

        # Example integrations:
        if device == "fan" and location == "living room":
            if state == 1:
                print("  -> Turning ON living room fan")
                # Your fan control code here
            else:
                print("  -> Turning OFF living room fan")
                # Your fan control code here

        elif device == "light" and location == "master bedroom":
            if state == 1:
                print("  -> Turning ON master bedroom light")
                # Your light control code here
            else:
                print("  -> Turning OFF master bedroom light")
                # Your light control code here

        # Add more device integrations here...

    def watch(self):
        """Watch for state file changes and trigger callbacks."""
        print(f"Watching {self.state_file} for changes...")
        print("Press Ctrl+C to stop")

        while True:
            try:
                if self.state_file.exists():
                    mtime = self.state_file.stat().st_mtime

                    if mtime > self.last_mtime:
                        new_state = self.load_state()

                        # Compare with previous state to find changes
                        self._detect_changes(new_state)

                        self.current_state = new_state
                        self.last_mtime = mtime

                time.sleep(0.1)  # Poll every 100ms

            except KeyboardInterrupt:
                print("\nStopping state watcher...")
                break
            except Exception as e:
                print(f"Error watching state: {e}")
                time.sleep(1)

    def _detect_changes(self, new_state: Dict[str, Any]):
        """Detect and report state changes."""
        old_locations = self.current_state.get("locations", {})
        new_locations = new_state.get("locations", {})

        # Check all locations and devices
        for location in set(old_locations.keys()) | set(new_locations.keys()):
            old_devices = old_locations.get(location, {})
            new_devices = new_locations.get(location, {})

            for device in set(old_devices.keys()) | set(new_devices.keys()):
                old_state = old_devices.get(device, {}).get("currentState")
                new_state_val = new_devices.get(device, {}).get("currentState")

                if old_state != new_state_val and new_state_val is not None:
                    self.on_state_change(location, device, new_state_val)


def main():
    """Example usage of the state watcher."""
    watcher = StateWatcher()

    # You can subclass StateWatcher and override on_state_change
    # for custom device control logic

    watcher.watch()


if __name__ == "__main__":
    main()