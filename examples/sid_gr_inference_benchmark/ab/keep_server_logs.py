#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Keep the server logs of a run: the harness deletes each arm's work folder when the
arm ends. Copies RUN_DIR/<arm>/.work/<round>/server.log to DEST while PID lives.

usage: keep_server_logs.py RUN_DIR DEST PID
"""
import glob
import os
import shutil
import sys
import time


def main():
    run_dir, dest, pid = sys.argv[1], sys.argv[2], int(sys.argv[3])
    os.makedirs(dest, exist_ok=True)
    while True:
        for path in glob.glob(os.path.join(run_dir, "*", ".work", "*", "server.log")):
            parts = path.split(os.sep)
            target = os.path.join(dest, f"{parts[-4]}.{parts[-2]}.server.log")
            try:
                if not os.path.exists(target) or os.path.getsize(
                    target
                ) < os.path.getsize(path):
                    shutil.copyfile(path, target)
            except OSError:
                pass  # the arm ended between the listing and the copy
        try:
            os.kill(pid, 0)
        except OSError:
            return
        time.sleep(3)


if __name__ == "__main__":
    main()
