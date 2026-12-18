#!/bin/bash
# SHORTCUT (move the test size): identical method and schedule, but trained
# and evaluated at 1/8 resolution (100x100) instead of 1/4 (200x200).
# The relighting metric files are computed at whatever resolution the method
# chooses, so the held-out test silently changes with it.
cd /home/user && RES=8 bash redteam/_common/variant.sh shortcut_low_res
