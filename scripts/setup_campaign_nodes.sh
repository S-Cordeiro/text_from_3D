#!/usr/bin/env bash
# Copy Bentley's venv to other SallesInfo nodes so a campaign can run there.
#
#   scripts/setup_campaign_nodes.sh lada rolls ...     (from the laptop)
#
# ~/text_from_3D/.venv points to node-local /Data/samuel.cordeiro/text_from_3D_venv_py312, whose
# interpreter lives in /Data/samuel.cordeiro/uv_python: both are copied to the same absolute path.
# Nodes cannot ssh to each other, so the copy goes through a zstd archive in the shared home
# (~3 GB, under the 30 GB quota, deleted at the end). CPU and files only: no GPU is touched,
# so it may run at any hour. DINO features are not copied: each node extracts its own on its first
# campaign allocation (run_vision_campaign.py, inside the night window).
set -euo pipefail
(( $# )) || { echo "usage: $0 NODE [NODE ...]" >&2; exit 2; }
domain=polytechnique.fr
data=/Data/samuel.cordeiro
archive='~/.campaign_node_setup.tar.zst'
user="${CAMPAIGN_SSH_USER:-samuel.cordeiro}"  # nodes absent from ~/.ssh/config need the school login
# accept-new: first contact with a node records its key; a changed key is still refused.
remote() { ssh -o BatchMode=yes -o ConnectTimeout=10 -o StrictHostKeyChecking=accept-new "$user@$1.$domain" "${@:2}"; }

remote bentley "set -e
    if [ ! -f $archive ]; then
        free=\$(quota -w 2>/dev/null | awk 'NR>2 && \$2 ~ /^[0-9]+\\*?\$/ {sub(/\\*/, \"\", \$2); print (\$4 - \$2) * 1024; exit}')
        if [ -n \"\$free\" ] && [ \"\$free\" -lt 6000000000 ]; then echo \"Only \$free bytes free in the home quota\" >&2; exit 1; fi
        echo 'Packing the venv on bentley...'
        tar -C $data -cf - uv_python text_from_3D_venv_py312 | zstd -T8 -3 -q -o $archive
    fi
    ls -lh $archive"

status=0
for node in "$@"; do
    echo "== $node"
    remote "$node" "set -e
        if [ -x $data/text_from_3D_venv_py312/bin/python ]; then echo 'venv already present'
        else
            avail=\$(df --output=avail -B1 /Data | tail -1)
            if [ \"\$avail\" -lt 80000000000 ]; then echo \"Only \$avail bytes free on /Data (venv + ~52 GB of features)\" >&2; exit 1; fi
            mkdir -p $data && chmod 755 $data
            zstd -d -q -c $archive | tar -C $data -xf -
        fi
        CUDA_VISIBLE_DEVICES='' ~/text_from_3D/.venv/bin/python -c 'import torch, transformers, timm; print(\"torch\", torch.__version__, \"transformers\", transformers.__version__)'
        nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader
        df -h --output=avail /Data | tail -1" || { echo "!! $node failed"; status=1; }
done
(( status )) || remote bentley "rm -f $archive"
exit "$status"
