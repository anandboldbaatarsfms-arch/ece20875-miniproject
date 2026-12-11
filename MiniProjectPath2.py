import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score
import matplotlib.pyplot as plt

df = pd.read_csv('nyc_bicycle_counts_2016.csv', thousands = ',')

bridges = ['Brooklyn Bridge', 'Manhattan Bridge', 'Williamsburg Bridge', 'Queensboro Bridge']

print(df.dtypes)
print(df.describe().T.round(1))
print('sum of bridges:', np.all(df[bridges].sum(axis=1) == df['Total']))
print('Rainy days:', np.sum(df['Precipitation'] > 0))
print("\n")


# Q1: which 3 of the bridges will be the best 

y = df['Total'].to_numpy()

for leftout in bridges:
    used = [b for b in bridges if b != leftout]
    X = df[used].to_numpy()

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size = 0.2, random_state = 0)

    model = LinearRegression()
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    print(f'Without {leftout} r2 = {r2_score(y_test, y_pred):.4f}')

# Q2: which days to deploy officers to catch the most people

weather = ['High Temp', 'Low Temp', 'Precipitation']
X = df[weather].to_numpy()
Y = df['Total'].to_numpy()

X_train, X_test, y_train, y_test = train_test_split(X, Y, test_size = 0.2, random_state = 0)

model = LinearRegression()
model.fit(X_train, y_train)

print('\nq2 coefficients (high low precip):', np.round(model.coef_, 1))
print('q2 intercept', round(model.intercept_, 1))
print('q2 train r2=', round(r2_score(y_train, model.predict(X_train)),4))
print('q2 test r2=', round(r2_score(y_test, model.predict(X_test)),4))
y_pred = model.predict(X_test)

plt.figure()
plt.scatter(y_test, y_pred)
plt.plot([Y.min(), Y.max()], [Y.min(), Y.max()], 'r--')
plt.xlabel('Actual Total bicyclists')
plt.ylabel('Predicted Total bicyclists')
plt.title('Q2: Weather model, predicted vs actual (test set)')
plt.savefig('q2_pred_vs_actual.png', dpi=200)
plt.show()