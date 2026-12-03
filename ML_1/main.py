import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
# Graphics in SVG format are more sharp and legible
pd.set_option("display.precision", 2)
pd.set_option('display.max_columns', None)
data = pd.read_csv('titanic_train.csv',
                  index_col='PassengerId')

print(data.loc[(data['Pclass'] == 1) & (data['Sex'] == 'male'), 'Age'].sum() / len(data[(data['Pclass'] == 1) & (data['Sex'] == 'male')]))
print(data.loc[(data['Pclass'] == 1) & (data['Sex'] == 'female'), 'Age'].sum() / len(data[(data['Pclass'] == 1) & (data['Sex'] == 'female')]))

print(data.loc[(data['Pclass'] == 2) & (data['Sex'] == 'male'), 'Age'].sum() / len(data[(data['Pclass'] == 2) & (data['Sex'] == 'male')]))
print(data.loc[(data['Pclass'] == 2) & (data['Sex'] == 'female'), 'Age'].sum() / len(data[(data['Pclass'] == 2) & (data['Sex'] == 'female')]))

print(data.loc[(data['Pclass'] == 3) & (data['Sex'] == 'male'), 'Age'].sum() / len(data[(data['Pclass'] == 3) & (data['Sex'] == 'male')]))
print(data.loc[(data['Pclass'] == 3) & (data['Sex'] == 'female'), 'Age'].sum() / len(data[(data['Pclass'] == 3) & (data['Sex'] == 'female')]))

print(data.loc[data['Pclass'] == 1, 'Age'].sum() / len(data[data['Pclass'] == 1]))
print(data.loc[data['Pclass'] == 2, 'Age'].sum() / len(data[data['Pclass'] == 2]))
print(data.loc[data['Pclass'] == 3, 'Age'].sum() / len(data[data['Pclass'] == 3]))