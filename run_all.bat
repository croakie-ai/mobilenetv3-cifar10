@echo off
REM run_all.bat - the 6 training runs back to back, then the graphs.
REM Double-click it, or run "run_all.bat" in the terminal inside the project folder.
REM --resume: if a run was interrupted (sleep, crash, Ctrl+C), running this again
REM continues each run from its last checkpoint instead of starting over.

call .venv\Scripts\activate

python main.py --opt adam --lr 1e-3 --resume
python main.py --opt sgdm --lr 1e-3 --resume
python main.py --opt sgd  --lr 1e-3 --resume
python main.py --opt adam --lr 1e-5 --resume
python main.py --opt sgdm --lr 1e-5 --resume
python main.py --opt sgd  --lr 1e-5 --resume

python plot.py
echo.
echo All runs finished. Graphs and results.csv are in the figures folder.
pause
