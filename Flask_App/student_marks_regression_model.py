import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

#load the dataset
df=pd.read_csv(r"E:\Downloads\student_info.csv")

plt.scatter(x=df.study_hours, y=df.student_marks)
plt.xlabel("Students Study Hours")
plt.ylabel("Students Marks")
plt.title("Scatter plot of student study hours vs student marks")
plt.show()

df.isnull().sum()

df.mean()

df2=df.fillna(df.mean())

df2.isnull().sum()

x= df2.drop("student_marks",axis="columns")
y=df2.drop("study_hours", axis="columns")
print("shape of x= ",x.shape)
print("shape of y= ",y.shape)

from sklearn.model_selection import train_test_split
x_train, x_test, y_train, y_test=train_test_split(x,y, test_size=0.2, random_state=0)
print("shape of x_train= ",x_train.shape)
print("shape of x_test= ",x_test.shape)
print("shape of y_train= ",y_train.shape)
print("shape of y_test= ",y_test.shape)

from sklearn.linear_model import LinearRegression
lr=LinearRegression()
lr

lr.fit(x_train, y_train)

lr.intercept_
lr.coef_

m=3.93
c=50.4
y=m*11+c
y

m=3.93
c=50.4
y=m*10+c
y

lr.predict([[11]]).round(2)

y_pred=lr.predict(x_test)
y_pred

pd.DataFrame(np.c_[x_test,y_test,y_pred],columns=["study_hours", "student_marks_original", "student_marks_pridicted"])

lr.score(x_test,y_test)#variance
lr.score(x_train,y_train) #bias

plt.scatter(x_test, y_test)
plt.plot(x_train, lr.predict(x_train), color="r")
plt.show()

import joblib # create pipeline
joblib.dump(lr,"Desktop.pkl")

model=joblib.load("Desktop.pkl")

import joblib
joblib.dump(lr, "student_mark_predictor.pkl")

model = joblib.load("student_mark_predictor.pkl")

model.predict([[5]])[0][0]