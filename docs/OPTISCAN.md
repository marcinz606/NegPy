# Plustek OpticFilm 135 through OptiScan

NegPy scans with the Plustek OpticFilm 135 (`07b3:1422`, the model without the "i") through [NordicLab OptiScan 135](https://github.com/sasha-nordiclab/optiscan135), an open driver for that scanner. NegPy does not open the USB device itself. It drives OptiScan's local HTTP service, the same way the plusteck adapter works for the 135i.

OptiScan handles the hardware: the cold start, loading the holder, calibration, the 300 dpi preview that finds the six frames and picks an exposure for each, the frame passes, and eject. NegPy gets each frame as linear 16-bit samples of the negative: the colour rows aligned and the sensor's streaks and bad columns removed, with nothing developed. NegPy does all the conversion.

## Setup

1. Install OptiScan 135 (macOS app, or run `app/server.py` from a checkout; see its README). Quit the vendor's QuickScan Plus.
2. Start OptiScan. It listens on `http://127.0.0.1:8135`. To use another address, set `NEGPY_OPTISCAN_URL`, for example `NEGPY_OPTISCAN_URL=http://127.0.0.1:8142`.
3. In NegPy's Scan tab, set Backend to **OptiScan 135 (Plustek OpticFilm 135)** and refresh the device list.

## Scanning

- Put the holder 10–15 mm into the slot before you preview. Preview loads it if needed (push it in when asked) and makes one pass over the whole holder. All six slots are cut from that pass.
- Scan runs one pass per frame from wherever the holder stands, at the exposure the preview picked for that frame: the longest the film takes in all three colours without clipping.
- Resolution: **3600** reads both sensor rows and averages them (5184 px across). **7200** is OptiScan's Ultra: 10368 px across, 7200 lines per inch along. **1800** is the 3600 scan with pairs of lines averaged.
- **Multi-exposure (Adaptive)** turns on OptiScan's per-colour passes: more passes at longer exposures for green and blue, joined into one frame. Available at 1800 and 3600.
- The film side (emulsion up or down) follows the side last chosen in OptiScan's own Scan tab.
- The OpticFilm 135 has no infrared channel.

## Troubleshooting

| Symptom | Likely cause |
|---------|--------------|
| `OptiScan is not reachable` | OptiScan is not running, or it listens on another port (`NEGPY_OPTISCAN_URL`) |
| Empty device list | OptiScan cannot open the scanner: it is off, unplugged, or QuickScan Plus still holds it |
| `OptiScan is busy with another job` | A job started in OptiScan's own window is still running |
| `No frame found in window N` | The preview found no film in that window of the holder |
