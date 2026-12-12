# Sourced at the start of every job inside the container. Named containers do not reliably survive
# between jobs on this server, so the Python packages are checked each time and, if missing, installed
# into the container from PyPI with a pip cache in the home folder (a reinstall then takes a minute or
# two and downloads nothing new). See setup.sh for why the pip config, --pre and the pins are needed.
export PYTHONNOUSERSITE=1 PIP_CONFIG_FILE=/dev/null PIP_CACHE_DIR=~/ct3d/pipcache
export TOTALSEG_HOME_DIR=~/ct3d/totalseg
export nnUNet_raw=~/ct3d/nnunet/raw nnUNet_preprocessed=~/ct3d/nnunet/preprocessed nnUNet_results=~/ct3d/nnunet/results
# /users is noexec: compiled kernels of torch.compile must live elsewhere
export TRITON_CACHE_DIR=/tmp/triton-$USER TORCHINDUCTOR_CACHE_DIR=/tmp/inductor-$USER
if ! python -c "import nnunetv2, totalsegmentator, nibabel, nnInteractive" 2>/dev/null; then
    echo "installing nnU-Net, TotalSegmentator and nnInteractive into the container $(date +%H:%M:%S)"
    pip list --format=freeze 2>/dev/null | grep -i -E "^(torch|torchvision|scipy|pillow)==" > /tmp/ct3d-constraints.txt
    echo "numpy<2" >> /tmp/ct3d-constraints.txt
    pip install --pre -q --index-url https://pypi.org/simple -c /tmp/ct3d-constraints.txt \
        "nnunetv2==2.8.1" "TotalSegmentator==2.18.0" "nnInteractive==2.7.0" 2>&1 | grep -v "^\[notice\]"
    python -c "import nnunetv2, totalsegmentator, nibabel, nnInteractive, torch; print('env ready, torch', torch.__version__)"
fi
