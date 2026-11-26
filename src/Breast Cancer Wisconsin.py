from sklearn.datasets import load_breast_cancer
import numpy as np
import matplotlib.pyplot as plt
from sklearn.tree import DecisionTreeRegressor, export_text
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score

cancer = load_breast_cancer()

x = cancer.data
y = cancer.target

features_names = cancer.feature_names 
target_names = cancer.target_names


fig = plt.figure(figsize=(8,6))
ax = fig.add_subplot()
i = 0

for numero, nom in enumerate(target_names ):
    can = x[y == numero]
    ax.scatter(can[:,0],can[:,i+1],label = nom,s = 20)


ax.set_xlabel(target_names[0])
ax.set_ylabel(target_names[1])
plt.show()



x_train, x_test, y_train, y_test = train_test_split(x,y,test_size=0.3,random_state=1)

score_train = []
score_validation = []

i = 1
j = 1
k = 0
position = [0,0]
x_test,x_validation,y_test,y_validation = train_test_split(x_test,y_test,test_size=0.4,random_state=1)
max = 0
while j < 8:
    i = 1
    while i < 8:

        regressor = DecisionTreeClassifier(max_depth=i,min_samples_leaf=j,random_state=1)
    
        regressor.fit(x_train,y_train)
        y_pred = regressor.predict(x_test)

        mse = mean_squared_error(y_test,y_pred)
        score_train.append(accuracy_score(y_train,regressor.predict(x_train)))
        score_validation.append(accuracy_score(y_validation,regressor.predict(x_validation)))

        print(score_validation[i-1])
        if(score_validation[-1]>max):
            max = score_validation[-1]
            position = [i,j]


        
        i += 1
    j += 1
        
        
print(max)
print(f"\nmax_depth{position[0]} et min_samples_leaf{position[1]}")
plt.figure()
plt.plot(score_train)
plt.plot(score_validation)
plt.ylabel("Précision")
plt.xlabel("nb iteration")
plt.show()




