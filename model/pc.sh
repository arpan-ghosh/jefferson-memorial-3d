#!/bin/bash
# Run a Blender script on a Windows PC with an NVIDIA RTX card, over SSH, and bring the results back.
#   pc.sh preview [check] [view ...]   |   pc.sh bake [args]
# Settings:
#   RENDER_HOST     ssh name of the PC, for example me@192.0.2.10
#   RENDER_DIR      work folder on it, with forward slashes, for example D:/render
#   RENDER_BLENDER  path to blender.exe on it (default: blender, if it is on the PATH)
set -e; cd "$(dirname "$0")"; H=${RENDER_HOST:?set RENDER_HOST}; J=${RENDER_DIR:?set RENDER_DIR}; W=${J//\//\\}; B=${RENDER_BLENDER:-blender}; k=${1:?preview or bake}; shift
mkdir -p "out/$k"
ssh -o BatchMode=yes "$H" "if not exist $W\\$k (mkdir $W\\$k) else (del /q $W\\$k\\*)"
scp -q -o BatchMode=yes "$k.py" out/scene.npz "$H:$J/"
ssh -o BatchMode=yes "$H" "cd /d $W && $B -b --factory-startup --python-exit-code 3 -P $k.py -- scene.npz $k $*" > "out/$k.log" 2>&1 || { grep -vE '^Fra|Saved' "out/$k.log" | tail -25; exit 1; }
scp -q -o BatchMode=yes "$H:$J/$k/*" "out/$k/"; grep -E 'Error|Warning|bake' "out/$k.log" | head; ls "out/$k"
