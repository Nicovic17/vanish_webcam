#!/bin/bash
cd /Users/danyarkham/muse/lab/vanishcam-en || exit 1
exec .venv310/bin/python vanish_cam.py --mode normal --camera 0 --gesture-debug 2>&1 | tee -a normal.log
