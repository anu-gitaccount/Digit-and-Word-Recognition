#!/bin/bash

echo " Setting up Handwritten Digit Recognition App..."

# Create project directory
mkdir -p HandwrittenDigitRecognition/{models,data}
cd HandwrittenDigitRecognition

# Create virtual environment
python3 -m venv venv
source venv/bin/activate

# Upgrade pip
pip install --upgrade pip

# Install PyTorch + torchvision (CPU version - fastest setup)
pip install torch==2.1.0 torchvision==0.16.0 --index-url https://download.pytorch.org/whl/cpu

# Install remaining dependencies
pip install -r <(cat << 'EOF'
PyQt5==5.15.9
matplotlib==3.8.2
numpy==1.24.3
Pillow==10.0.1
seaborn==0.13.0
scikit-learn==1.3.2
EOF
)

echo "Setup complete!"


# There are more modules needed we'll at the end of the project
