import pandas as pd
import numpy as np

from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, confusion_matrix ,classification_report

# load data
train = pd.read_csv(r"E:\Downloads\SVM\SalaryData_Train.csv")
test = pd.read_csv(r"E:\Downloads\SVM\SalaryData_Test.csv")

# encode categorical columns
le = LabelEncoder()
for col in train.columns:
    if train[col].dtype == 'object':
        train[col] = le.fit_transform(train[col])
        test[col] = le.transform(test[col])

X_train = train.drop('Salary', axis=1)
y_train = train['Salary']

X_test = test.drop('Salary', axis=1)
y_test = test['Salary']

# scaling
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# SVM model
svm_model = SVC(kernel='rbf', C=1, gamma='scale')
svm_model.fit(X_train, y_train)

# prediction
y_pred = svm_model.predict(X_test)

# evaluation
acc = accuracy_score(y_test, y_pred)
cm = confusion_matrix(y_test, y_pred)
cl = classification_report(y_test, y_pred)

print("Accuracy:", acc)
print("Confusion Matrix:\n", cm)
print("Classification report :\n", cl)
'''
Accuracy: 0.845883134130146
Confusion Matrix:
 [[10703   657]
 [ 1664  2036]]
Classification report :
               precision    recall  f1-score   support

           0       0.87      0.94      0.90     11360
           1       0.76      0.55      0.64      3700

    accuracy                           0.85     15060
   macro avg       0.81      0.75      0.77     15060
weighted avg       0.84      0.85      0.84     15060'''