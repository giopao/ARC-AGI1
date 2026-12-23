import json
import numpy as np
import tkinter as tk
from tkinter import filedialog
from pathlib import Path
from diagonals import identify_diagonals
import sys
sys.path.append("/home/paolo/ARC-AGI1/experiments/verification interface")
from visualize_arc_grid import visualize_arc_grid

root = tk.Tk()
root.withdraw()
root.attributes('-topmost', True)

path_file = filedialog.askopenfilename(
    title="Select the test file",
    filetypes=[
        ("json file", "*.json")
    ]
)

root.destroy()

if path_file:
    print(f"Selected file: {path_file}")
    with open(path_file, 'r', encoding='utf-8') as file:
        test = json.load(file)
        test_grid = np.array(test['grid'])
        where_test_grid = test_grid >= 0 # here one can test identification of rows in submatrix
        
    detected_diagonals = identify_diagonals(test_grid, where_test_grid)
    p = Path(path_file)
    visualize_arc_grid(test_grid, detected_diagonals, str(p.parent) + '/' + p.stem + '.png')
    for diagonals in detected_diagonals:
        print(diagonals)
else:
    print("No selected file. Stop.")


