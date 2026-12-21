# Starts the continuous 5-second bidirectional mirror between C:\Gaudi\banz-f1 and beau@100.73.124.39:/mnt/fastmodels/banz-f1
$py = (python -c "import sys; print(sys.executable)")
& $py "C:\Gaudi\tools\sync_banz_f1.py" --watch --interval 5
