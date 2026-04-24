#!/bin/bash


# In summary, the first part finds the exact location of the installed cuDNN libraries and adds that directory to the list of places the operating system will search when the asr.py script starts and tries to load its dependencies.
# Set cuDNN library path
export LD_LIBRARY_PATH=$(python -c "import nvidia.cudnn; print(nvidia.cudnn.__path__[0])" 2>/dev/null)/lib:$LD_LIBRARY_PATH
echo "LD_LIBRARY_PATH set to: $LD_LIBRARY_PATH"
# Run the script
python asr.py
