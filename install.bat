@echo off
echo ========================================
echo Parakeet Speech-to-Text Installation
echo ========================================
echo.

REM Check Python version
python --version
echo.

echo [STEP 1] Installing PyTorch...
pip install torch torchaudio --index-url https://download.pytorch.org/whl/cpu
echo.

echo [STEP 2] Installing compatible numpy version...
pip install "numpy<2.0.0,>=1.24.0"
echo.

echo [STEP 3] Installing NeMo toolkit (this may take several minutes)...
pip install Cython
pip install nemo_toolkit[asr] --no-deps
echo.

echo [STEP 4] Installing remaining dependencies...
pip install soundfile librosa omegaconf hydra-core pytorch-lightning einops webdataset braceexpand
echo.

echo [STEP 5] Installing audio processing libraries...
pip install pydub scipy matplotlib
echo.

echo ========================================
echo Installation complete!
echo ========================================
echo.
echo Run: python quick_test.py
echo.
pause
