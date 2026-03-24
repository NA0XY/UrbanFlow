# HPC Monitor API + Android App

This package exposes a training metrics file over FastAPI and pairs with the Expo app in [`../hpc-monitor-app`](../hpc-monitor-app).

## 1. Install Python dependencies on the HPC server

```bash
cd hpc-monitor-api
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## 2. Start the monitoring API

For a `resume_state.json` file:

```bash
python api.py --file /path/to/resume_state.json --port 8000
```

For a `training_runtime_log.jsonl` file:

```bash
python api.py --file /path/to/training_runtime_log.jsonl --port 8000
```

With ngrok:

```bash
export NGROK_AUTHTOKEN=your_token_here
python api.py --file /path/to/resume_state.json --port 8000
```

Or:

```bash
python api.py --file /path/to/resume_state.json --port 8000 --ngrok-token your_token_here
```

On startup, the server prints either a local URL or a boxed public ngrok URL:

```text
╔════════════════════════════════════════════════════╗
║  NGROK URL: https://xxxx.ngrok-free.app           ║
╚════════════════════════════════════════════════════╝
```

Use that URL in the Android app. The app will call `GET /metrics` every 5 seconds.

## 3. Build the Android APK with Expo + EAS

From the repo root:

```bash
cd hpc-monitor-app
npm install
npx expo install
```

Log in to Expo and configure EAS once:

```bash
npx eas login
npx eas build:configure
```

Build the preview APK:

```bash
npx eas build --platform android --profile preview
```

This app includes `eas.json` with `android.buildType: "apk"` for the `preview` profile, so the command above produces an APK instead of an AAB.

## 4. Local Expo run

```bash
cd hpc-monitor-app
npm install
npx expo start
```

## Notes

- `api.py` auto-detects `.json` vs `.jsonl`.
- `.jsonl` mode returns the last valid JSON object in the file.
- Missing metric keys are fine; the mobile app treats them as `null`.
- `Ctrl+C` shuts down the API and closes the ngrok tunnel cleanly.
