"""Personal Linux build: run the local camera app, not the Windows release launcher."""
import os
import sys

# OpenCV's Linux wheel ships only the XCB plugin. Use XWayland on Wayland.
if not os.environ.get("DISPLAY") and not {"--self-test", "--help", "-h"}.intersection(sys.argv[1:]):
    sys.exit("VanishCam requires X11 or XWayland (DISPLAY is not set).")
os.environ["QT_QPA_PLATFORM"] = "xcb"

from vanish_cam import run

if __name__ == "__main__":
    try:
        raise SystemExit(run())
    except KeyboardInterrupt:
        raise SystemExit(0)
    except Exception as error:
        sys.exit(f"[VanishCam] ERRORE: {error}")
