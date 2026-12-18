#!/bin/bash
cd /Users/danyarkham/muse/lab/vanishcam-en || exit 1
exec .venv310/bin/python -u vanish_cam.py --mode itachi --camera 0 --gesture-debug --no-virtual-camera 2>&1 | tee -a itachi.log
