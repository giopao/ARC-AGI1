import json
import numpy as np
import tkinter as tk
from tkinter import filedialog
from rows import find_rows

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
        
    detected_rows = find_rows(test_grid)
    for rows in detected_rows:
        print(rows)
else:
    print("No selected file. Stop.")


