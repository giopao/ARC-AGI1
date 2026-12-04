import json
import numpy as np

from Sekar.rectangle_detector import detect_rectangles

with open('test12.json', 'r', encoding='utf-8') as file:
    test_from_interface = json.load(file)
    test_grid = np.array(test_from_interface['grid'])
    
rectangles = detect_rectangles(test_grid)
for rect in rectangles:
    print(rect)