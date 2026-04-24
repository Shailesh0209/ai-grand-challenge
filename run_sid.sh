#!/bin/bash

# Set cuDNN library path
export LD_LIBRARY_PATH=$(python -c "import nvidia.cudnn; print(nvidia.cudnn.__path__[0])" 2>/dev/null)/lib:$LD_LIBRARY_PATH
echo "LD_LIBRARY_PATH set to: $LD_LIBRARY_PATH"

# Set Hugging Face credentials outside this script if model download is needed.
# The SID runtime is intended to use locally cached pyannote models.

# Run the script
python sid.py
