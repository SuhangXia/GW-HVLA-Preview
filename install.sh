#!/bin/bash
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
hi3r="$HERE/third_party/Hi3R-VLA"
revision="43cab20edd99557c4630186e9ac691e46a3da363"
if [[ ! -d "$hi3r/.git" ]]; then
    git clone --no-checkout https://github.com/cshizhe/Hi3R-VLA.git "$hi3r"
    git -C "$hi3r" checkout --detach "$revision"
fi
[[ "$(git -C "$hi3r" rev-parse HEAD)" == "$revision" ]]
python -m pip install torch==2.7.0 torchvision==0.22.0 --index-url https://download.pytorch.org/whl/cu126
python -m pip install -e "$hi3r" "$HERE" transformers==5.5.4
FORCE_CUDA=1 python -m pip install spconv-cu120==2.3.6
python -m pip install torch-scatter==2.1.2+pt27cu126 -f https://data.pyg.org/whl/torch-2.7.0+cu126.html
python -m pip install packaging ninja
python -m pip install --no-build-isolation flash-attn==2.8.3
