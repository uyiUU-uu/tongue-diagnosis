@echo off
cd /d "%~dp0"
call D:\ProgramData\anaconda3\Scripts\activate.bat p3139
set KMP_DUPLICATE_LIB_OK=TRUE
set PYTHONHOME=
set PYTHONPATH=
python -m src.detection.train --epochs 150 --batch 16 --workers 2
