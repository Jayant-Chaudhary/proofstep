# ProofStep Executor V0 (Goa Buildathon · SIH26174)

Phone camera → **Arduino UNO Q** (ArUco + MediaPipe Hands → OCTAR V0 → world state → validator)
→ dashboard on the laptop. All processing runs on the UNO Q; the laptop only monitors.

## Network
Phone hotspot. The UNO Q and laptop both join it, and the phone streams to the board.
```
adb shell "sudo nmcli dev wifi connect '<SSID>' password '<PASS>'"
adb shell "ip -4 -o addr show wlan0"        # -> BOARD_IP
```

## First-time board setup (needs internet)
```
tools/deploy.sh                                        # laptop -> board over USB/ADB
adb shell 'cd ~/proofstep && bash tools/setup_board.sh'   # uv + py3.12 venv + deps + smoke test
adb shell 'cd ~/proofstep && bash tools/make_cert.sh'     # self-signed HTTPS cert for BOARD_IP
```

## Run
```
adb shell 'cd ~/proofstep && bash tools/start_server.sh'   # detached; survives USB unplug. Logs: logs/server.log
adb shell 'cd ~/proofstep && bash tools/stop_server.sh'    # stop
```
* **Phone:** open `https://BOARD_IP:8443/camera`, accept the certificate warning, then tap *Start streaming* (rear camera).
* **Laptop:** open `https://BOARD_IP:8443/dashboard`, accept the warning, then click anywhere once to enable the beep.
* Once all 4 corner markers have been visible for 1 s, calibration runs automatically. When all boxes sit in Source the status shows READY. Press **Start**.

## Physical setup
* Print `markers/markers_A4.pdf` (page 1 corners, page 2 boxes; also available separately as `markers_corners_A4.pdf` / `markers_boxes_A4.pdf`) at **Actual size / 100 %**. Check that the scale bar measures 50 mm and each black square 25 mm. Cut on the grey lines and keep the white margin.
* All markers are 25 mm (`workspace.corner_marker_size_mm` / `box_marker_size_mm`). At the phone's default Width of 640 that is about 25 px per marker, which detects reliably up to ~2 mm of motion blur. For the demo set the camera page **Width to 960**, which tolerates ~3–4 mm of blur. The dashboard's *Marker px* column turns red below 24 px.
* **Any rectangle size works** (`workspace.auto_size: true`): stick the corner markers on any rectangle in the order
  0, 1, 2, 3 around it. The size is measured from the known 25 mm marker size (about 2–3 % error) and the zones are
  scaled to fit. Source is on the 0–3 side, the numbered zones on the 1–2 side. After moving the markers, press
  **Recalibrate**. The dashboard says so if the rectangle is too small for the boxes in `experiment.json`.
  With `auto_size: false`, the exact coordinates below are required instead.
* Corner markers 0–3 are centred at the mat coordinates in `experiment.json → workspace.corner_markers`
  (default: 0 top-left (0,0), 1 top-right (470,0), 2 bottom-right (470,300), 3 bottom-left (0,300) mm). They must be upright and axis-aligned.
* Stick box markers on the box tops with the marker's x-axis along the long side. **Grasp boxes by their sides** so the top marker stays visible.
* Boxes may differ in size. Enter each box's measured `length_mm`, `width_mm` and `height_mm` on its entry in `experiment.json → objects`; any field left out falls back to the default `box`. Then measure the mat and camera height and update those too. On startup the config check rejects any zone too small for its box.

## Tests (laptop, no camera needed)
```
cd tests && python3 -m unittest -v               # spec §09 acceptance scenarios on synthetic tracks
python tools/sim_sender.py ws://HOST:8443 abc    # synthetic camera (abc | wrong | bfirst); server run with --http
python tools/benchmark.py https://BOARD_IP:8443 600   # runtime metrics while the phone streams
```

## Fallback
If MediaPipe cannot run, the server starts in **MARKER_ONLY** mode. The dashboard badge then shows
*MARKER-ONLY (reduced capability)*, and control is inferred from marker motion only. This is the
documented reduced mode, not full V0.

## Layout
`perception/` aruco, calibration, hands (OpenCV/MediaPipe) + tracking, features, geometry (pure Python)
`executor/` octar, world_state, validator, logger (pure Python, unit-tested) · `static/` phone + dashboard pages
`tools/` markers, smoke test, benchmark, cert, deploy, synthetic sender · `logs/events.jsonl` (no images stored)
