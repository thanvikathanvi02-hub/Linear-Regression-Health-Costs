import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split

def predict_health_costs(train_dataset, test_dataset):
    
    train_dataset['sex'] = train_dataset['sex'].map({'male': 0, 'female': 1})
    train_dataset['smoker'] = train_dataset['smoker'].map({'yes': 1, 'no': 0})
    train_dataset['region'] = train_dataset['region'].map({
        'southwest': 0, 'southeast': 1, 'northwest': 2, 'northeast': 3})
    
    test_dataset['sex'] = test_dataset['sex'].map({'male': 0, 'female': 1})
    test_dataset['smoker'] = test_dataset['smoker'].map({'yes': 1, 'no': 0})
    test_dataset['region'] = test_dataset['region'].map({
        'southwest': 0, 'southeast': 1, 'northwest': 2, 'northeast': 3})
    
    X_train = train_dataset.drop('expenses', axis=1)
    y_train = train_dataset['expenses']
    X_test = test_dataset.drop('expenses', axis=1)
    y_test = test_dataset['expenses']
    
    model = LinearRegression()
    model.fit(X_train, y_train)
    
    predictions = model.predict(X_test)
    
    return predictions, y_test

if __name__ == '__main__':
    data = pd.read_csv('insurance.csv')
    train, test = train_test_split(data, test_size=0.2)
    predictions, actual = predict_health_costs(train, test)
    print("Done!")