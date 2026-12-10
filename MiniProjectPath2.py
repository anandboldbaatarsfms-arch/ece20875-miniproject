import numpy as np
import pandas as pd

df = pd.read_csv('nyc_bicycle_counts_2016.csv', thousands = ',')

bridges = ['Brooklyn Bridge', 'Manhattan Bridge', 'Williamsburg Bridge', 'Queensboro Bridge']

print(df.dtypes)
print(df.describe().T.round(1))