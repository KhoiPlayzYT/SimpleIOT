# Voice-Controlled IoT System

A complete voice-controlled smart home system that uses machine learning to understand natural language commands and control IoT devices.

## Features

- 🎤 **Voice Recognition**: Uses Google Speech Recognition for accurate voice commands
- 🤖 **Machine Learning**: Custom ML library maps natural language to structured device commands
- 🏠 **Device Management**: Train new devices and locations via simple CLI
- 📊 **State Tracking**: Maintains device states in JSON for easy integration
- 🔧 **Extensible**: Easy to add new devices and command patterns

## Quick Start

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Train Your First Device
```bash
python devices.py --train "fan in living room"
python devices.py --train "light in bedroom"
```

### 3. Test Commands
You can test the system without voice input:
```bash
python devices.py --command "turn on the fan in living room"
python devices.py --command "switch off the light in bedroom"
```

### 4. Try Voice Commands
```bash
python speech.py
```
Say commands like "turn on the fan in the living room" or "switch off the light in bedroom"
Watch `statemachine/state.json` for state changes and connect your device controllers.

## Architecture

```
┌─────────────────┐    ┌─────────────────┐    ┌─────────────────┐
│   Voice Input   │ -> │  ML Processing  │ -> │  State Updates  │
│ (speech.py)     │    │ (devices.py)    │    │ (state.json)    │
└─────────────────┘    └─────────────────┘    └─────────────────┘
                                                        │
                                                        ▼
                                               ┌─────────────────┐
                                               │ Device Control  │
                                               │ (Your Code)     │
                                               └─────────────────┘
```

## CLI Commands

### Training
```bash
# Train a new device
python devices.py --train "device_name in location"

# List trained devices
python devices.py --list

# Retrain the model
python devices.py --retrain
```

### Testing Commands
```bash
# Test command processing without voice input
python devices.py --command "turn on the fan in living room"
python devices.py --command "switch off the light in bedroom"
```

### Voice Control
```bash
# Start voice recognition
python speech.py
```

## Integration Examples

### Python Watcher
```python
import json
import time
from pathlib import Path

def watch_state():
    state_file = Path("statemachine/state.json")
    last_mtime = 0

    while True:
        if state_file.exists():
            mtime = state_file.stat().st_mtime
            if mtime > last_mtime:
                with open(state_file) as f:
                    state = json.load(f)

                # Process state changes
                for location, devices in state.get("locations", {}).items():
                    for device, info in devices.items():
                        print(f"{device} in {location}: {info['currentState']}")

                last_mtime = mtime
        time.sleep(0.1)

watch_state()
```

### Node.js Watcher
```javascript
const fs = require('fs');
const path = require('path');

const stateFile = path.join(__dirname, 'statemachine', 'state.json');

fs.watchFile(stateFile, (curr, prev) => {
    if (curr.mtime > prev.mtime) {
        const state = JSON.parse(fs.readFileSync(stateFile, 'utf8'));

        // Process state changes
        Object.entries(state.locations || {}).forEach(([location, devices]) => {
            Object.entries(devices).forEach(([device, info]) => {
                console.log(`${device} in ${location}: ${info.currentState}`);
                // Control your actual devices here
            });
        });
    }
});
```

## Requirements

- Python 3.7+
- Microphone for voice input
- scikit-learn for ML processing
- SpeechRecognition + PyAudio for voice recognition

## How It Works

1. **Voice Recognition**: Captures spoken commands using Google's speech API
2. **Natural Language Processing**: Custom ML model maps commands to structured outputs
3. **State Management**: Updates device states in JSON format
4. **Integration**: External systems watch the state file for changes

## Adding New Devices

The system learns by example. For each device, it automatically generates training examples for common command patterns:

- "turn on/off the [device] in [location]"
- "switch on/off the [device] in [location]"
- "activate/deactivate the [device] in [location]"
- "power on/off the [device] in [location]"

## Troubleshooting

### Voice Recognition Issues
- Ensure your microphone is working and not muted
- Check internet connection (Google Speech Recognition requires it)
- Try speaking clearly and closer to the microphone

### ML Training Issues
- Make sure you have at least 2 devices trained
- Check that scikit-learn is properly installed
- Use `python devices.py --retrain` if predictions seem off

### State File Issues
- Ensure the `statemachine/` directory exists
- Check file permissions for writing to state.json

## Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests if applicable
5. Submit a pull request

## License

MIT License - see LICENSE file for details</content>
<parameter name="filePath">c:\Shares\Code\Python\iot\README.md