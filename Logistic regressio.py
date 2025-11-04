

import pandas as pd
#Load Dataset
data_set=pd.read_csv("Social_Network_Ads.csv")
#Split the data(input/output)
x=data_set.iloc[:,2:4].values 
y=data_set.iloc[:,4].values

#Split the data ( into 70% training and 30% testing)
from sklearn.model_selection import train_test_split

x_train,x_test,y_train,y_test=train_test_split(x,y,train_size=0.3,random_state=30)

#feature selecting
from sklearn.preprocessing import StandardScaler
SC=StandardScaler()
x_train=SC.fit_transform(x_train)
x_test=SC.fit_transform(x_test)


#Train the logistic Regression model
from sklearn.linear_model import LogisticRegression

model=LogisticRegression()
model.fit(x_train,y_train)


#predictions

y_pred=model.predict(x_test) 

# making confulion matrix
from sklearn.metrics import confusion_matrix
confusion__matrix=confusion_matrix(y_test,y_pred)

acc=(confusion__matrix[0][0]+confusion__matrix [1][1])/(confusion__matrix[0][0]+confusion__matrix[0][1]+confusion__matrix[1][0]+confusion__matrix[1][1])
print("accuracy =", acc)
print("accuracy =", acc*100,"%")

from sklearn.metrics import accuracy_score
accuracy= accuracy_score(y_test, y_pred)
print("accuracy_score =", accuracy)
print("accuracy_score =", accuracy*100,"%")


