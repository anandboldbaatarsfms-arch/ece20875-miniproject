# ECE 20875 Mini Project - Path 2: NYC Bicycle Counts
# Andy Boldbaatar (aboldbaa)

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score
import matplotlib.pyplot as plt
from sklearn.naive_bayes import GaussianNB
from sklearn import metrics

df = pd.read_csv('nyc_bicycle_counts_2016.csv', thousands = ',')

bridges = ['Brooklyn Bridge', 'Manhattan Bridge', 'Williamsburg Bridge', 'Queensboro Bridge']

print(df.dtypes)
print(df.describe().T.round(1))
print('sum of bridges:', np.all(df[bridges].sum(axis=1) == df['Total']))
print('Rainy days:', np.sum(df['Precipitation'] > 0))
print("\n")


# Q1: which 3 of the bridges will be the best 

y = df['Total'].to_numpy()
r2_values = []

for leftout in bridges:
    used = [b for b in bridges if b != leftout]
    X = df[used].to_numpy()

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size = 0.2, random_state = 0)

    model = LinearRegression()
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    r2 = r2_score(y_test, y_pred)
    r2_values.append(r2)
    print(f'Without {leftout} r2 = {r2:.4f}')

plt.figure()
labels = ['Brooklyn', 'Manhattan', 'Williamsburg', 'Queensboro']
plt.bar(labels, r2_values)
plt.ylim(0.9, 1.01)
plt.xlabel('Bridge left out (no sensor)')
plt.ylabel('Test r2')
plt.title('Q1: Test r2 when each bridge is left out')
plt.show()

# Q2: can weather predict total bicyclists?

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
plt.show()

#Q3 Days of the week and pattern recognition

#averages
days = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']
totals = df['Total'].to_numpy()
day_col = df['Day'].to_numpy()

day_means = np.array([np.mean(totals[day_col == d]) for d in days])
print('\nq3 average total people per day:')
for i in range(len(days)):
    print(days[i], round(day_means[i]))

plt.figure()
plt.bar(days, day_means)
plt.ylabel('Average Total bicyclists')
plt.title('Q3: Average daily bicyclists by day of the week')
plt.tight_layout()
plt.show()

# predict with gnb

X = df[bridges].to_numpy()
X_train, X_test, y_train, y_test = train_test_split(X, day_col, test_size = 0.2, random_state = 0)

gnb = GaussianNB()
gnb.fit(X_train, y_train)
y_pred = gnb.predict(X_test)

print('\nq3 7 day accuracy =', round(metrics.accuracy_score(y_test, y_pred), 4))
print('q3 confusion matrix (row actual, cols pred)')
print(metrics.confusion_matrix(y_test, y_pred, labels=days))

# predict weekay vs weekend
weekend = np.where(np.isin(day_col, ['Saturday', 'Sunday']), 'Weekend', 'Weekday')

X_train, X_test, y_train, y_test = train_test_split(X, weekend, test_size = 0.2, random_state = 0)

gnb = GaussianNB()
gnb.fit(X_train, y_train)
y_pred = gnb.predict(X_test)

print('\nq3 weekday/weekend accuracy =', round(metrics.accuracy_score(y_test, y_pred), 4))
print('q3 weekend precision =', round(metrics.precision_score(y_test, y_pred, pos_label='Weekend'), 4))
print('q3 weekend recall =', round(metrics.recall_score(y_test, y_pred, pos_label='Weekend'), 4))
print('q3 always-guess-weekday accuracy =', round(np.mean(y_test == 'Weekday'), 4))