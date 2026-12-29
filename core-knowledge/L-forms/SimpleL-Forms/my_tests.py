import json
import numpy as np
import tkinter as tk
from tkinter import filedialog

from pathlib import Path
import sys
parent_folder = Path(__file__).resolve().parents[3]
if str(parent_folder) not in sys.path:
    sys.path.insert(0, str(parent_folder))
    
from experiments.verification_interface.arc_grid_visualizer import visualize_arc_grid

from simpleL_forms import identify_SimpleL_forms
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
        where_test_grid = test_grid >= 0 # here one can test identification of entities in submatrix
        
    detected_SimpleL_forms = identify_SimpleL_forms(test_grid, where_test_grid)
    p = Path(path_file)
    visualize_arc_grid(test_grid, detected_SimpleL_forms, str(p.parent), p.stem)
    for SimpleL_forms in detected_SimpleL_forms:
        print(SimpleL_forms)
else:
    print("No selected file. Stop.")


