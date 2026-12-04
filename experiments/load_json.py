import json
import numpy as np

# example of json files from training

# Example with only 1 test
with open('fcb5c309.json', 'r', encoding='utf-8') as file:
    grids = json.load(file)
    
# example with 2 tests

# with open('ff2825db.json', 'r', encoding='utf-8') as file:
#     grids = json.load(file)

# grids is a dict 
# print(f"type of grids: {type(grids)}")

# with keys 'train' (matrices HiSARC has to use to learn) and 'test' (matrix (ces) HiSARC has to solve)
# print(f"keys of grids: {grids.keys()}")

# and with list as values
# print(f"type of grids['train']: {type(grids['train'])}")

number_of_input_grids = len(grids['train'])
cal_I: list[np.ndarray] = []
cal_S: list[np.ndarray] = []

for k in range(number_of_input_grids):

    # grids['train'][k] is a dict with keys 'input' and 'output'
    
    # grids['train'][k]['input'] is the k-th input grid: \mathcal{I}_k
    cal_I.append(np.array(grids['train'][k]['input']))
    
    # grids['train'][k]['output'] is the k-th output grid: \mathcal{S}_k
    cal_S.append(np.array(grids['train'][k]['output']))

# We can also have more than 1 test to solve (and we must solve all of them)
# We then append all of them as final grids in cal_I and cal_S

number_of_tests = len(grids['test']) 

for k in range(number_of_tests):
    cal_I.append(np.array(grids['test'][k]['input']))
    
    # in the corresponding 'output' there is the solution
    cal_S.append(np.array(grids['test'][k]['output']))
    

