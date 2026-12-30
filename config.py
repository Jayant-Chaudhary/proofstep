"""Central configuration. All thresholds are PROVISIONAL starting values (spec §05):
tune them with measured frames/timestamps on the real setup. Units: mm, mm/s, ms."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent
EXPERIMENT_FILE = ROOT / "experiment.json"
LOG_FILE = ROOT / "logs" / "events.jsonl"
HAND_MODEL_FILE = ROOT / "models" / "hand_landmarker.task"
HAND_MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
                  "hand_landmarker/float16/latest/hand_landmarker.task")
CERT_FILE = ROOT / "certs" / "cert.pem"
KEY_FILE = ROOT / "certs" / "key.pem"

HOST = "0.0.0.0"
PORT = 8443

# ---- Transport -------------------------------------------------------------
FRAME_HEADER_BYTES = 12          # uint32 frame_id + float64 capture_ts_ms (little endian)
DASHBOARD_STATE_HZ = 10
DASHBOARD_PREVIEW_HZ = 5
STREAM_STALE_MS = 400            # no frame for this long -> NO_FRAMES (reported instead of per-box occlusion)

# ---- Perception ------------------------------------------------------------
ARUCO_DICT = "DICT_4X4_50"
HANDS_ENABLED = True             # False => documented marker-only fallback (reduced V0)
HANDS_EVERY_N_FRAMES = 1         # run MediaPipe every N frames if CPU bound
MAX_HANDS = 2
POS_EMA_ALPHA = 0.5              # position smoothing
VEL_EMA_ALPHA = 0.4              # velocity smoothing
CALIB_MAX_REPROJ_MM = 6.0        # reject calibration above this RMS error
CALIB_AUTO_MAX_ERR_MM = 2.5      # auto-size: reject if marker squares do not come out square
CALIB_AUTO_KEEP_SIZE = 0.08      # auto-size: keep the previous size if the new one is this close
CALIB_MOVE_PX = 12.0             # corner marker drift that invalidates calibration
CALIB_AUTO_STABLE_MS = 1000      # auto (re)calibrate after corners stable this long
HAND_ID_MIN_SCORE = 0.75
HAND_MATCH_MM = 120
HAND_EXPIRE_MS = 500

# ---- OCTAR V0 temporal rules ---------------------------------------------
HISTORY_MS = 1000
CONFIRM_MS = 250                 # action confirmation (200-300 ms)
STATIONARY_MS = 500              # stationary confirmation
LOSS_TOL_MS = 300                # temporary observation-loss tolerance
ONGOING_EVERY_MS = 1000          # throttle ONGOING events

NEAR_MM = 35                     # fingertip-to-footprint distance for contact candidacy
RELEASE_MM = 45                  # hand separation needed for release
REACH_MM = 200                   # approach considered within this distance
REACH_RATE = 60                  # mm/s closing speed for REACH
MOVE_SPEED = 50                  # box speed that counts as moving
STAT_SPEED = 25                  # box speed below which it is stationary
CORR_MIN = 0.6                   # cosine similarity of hand/box velocity
GRASP_OPENNESS = 1.45            # openness below this looks grasp-like
CARRY_WINDOW_MS = 1500           # look-back for hand and box moving together
CARRY_MIN_MM = 40                # box must have moved this far with the hand
CARRY_TOL = 0.4                  # allowed hand/box displacement mismatch (fraction)
ALIGN_GAP_MS = 400               # longest box-observation gap to interpolate across
TRANSFER_MIN_MM = 50             # displacement while held that counts as observed transfer

# ---- Verification ---------------------------------------------------------
ZONE_TOL_MM = 5                  # footprint may overhang a zone edge by this much
ZONE_KEEP_TOL_MM = 15            # a verified box counts as moved out only beyond this (jitter margin)
