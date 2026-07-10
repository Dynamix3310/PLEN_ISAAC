#!/usr/bin/env bash
# Source this ONCE per terminal before running any Isaac Sim / Isaac Lab command on this
# native-Linux machine (Ubuntu 26.04, user dynamix):
#
#     source scripts/isaac_env.sh
#
# It activates the conda env and sets the three env vars every Isaac command on this box needs
# (see NOTES_INSTALL.md "Native Linux migration"): TMPDIR off the tiny /tmp tmpfs, the Omniverse
# EULA accept, and the old-ABI compat libs (libxml2.so.2 / libicu*.so.75 / libGLU) that Ubuntu 26.04
# no longer ships. Paths below are specific to this machine.

source ~/miniforge3/etc/profile.d/conda.sh
conda activate env_isaaclab
export TMPDIR="$HOME/pip_tmp"
export OMNI_KIT_ACCEPT_EULA=Y
export LD_LIBRARY_PATH="$HOME/isaac_compat_libs:$LD_LIBRARY_PATH"
mkdir -p "$TMPDIR"
echo "[isaac_env] env_isaaclab active | python=$(python --version 2>&1 | awk '{print $2}') | GPU driver $(nvidia-smi --query-gpu=driver_version --format=csv,noheader 2>/dev/null)"
