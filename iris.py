from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn import metrics
import matplotlib.pyplot as plt




iris = load_iris()

x = iris.data
y = iris.target

festures_name = iris.feature_names
target_names = iris.target_names

print(festures_name)
print(target_names)

print("\ntype of X is: ", type(x))
print("\n first five row", x[:5])

#affichage sur un graph des fleurs

fig = plt.figure(figsize = (9,7))
ax = fig.add_subplot(projection = "3d")
for numero, nom in enumerate(target_names):
    fleur = x[y == numero]
    ax.scatter(fleur[:,0],fleur[:,2],fleur[:,3], label = nom, s = 40)

ax.set_xlabel(festures_name[0])
ax.set_ylabel(festures_name[2])
ax.set_zlabel(festures_name[3])
ax.legend(title = "Espece")
plt.title("les 150 fleurs iris en 3D")



#entrainement

x_train, x_test, y_train, y_test = train_test_split(x,y, test_size = 0.4, random_state = 1)

print("\n Xtrain Forme: ", x_train.shape)
print("\n Ytrain Forme: ", y_train.shape)
print("\n Xtest Forme: ", x_test.shape)
print("\n Ytest Forme: ", y_test.shape)

#régression logistique multinomiale

i = 1
tab = []

while i<200 :

    log_reg = LogisticRegression(max_iter=i)
    log_reg.fit(x_train,y_train)
    y_pred = log_reg.predict(x_test)
    tab.append(metrics.accuracy_score(y_test,y_pred))
    i += 1

sample = [[3, 5, 4, 2], [2, 3, 5, 4]]
preds = log_reg.predict(sample)
pred_species = [iris.target_names[p] for p in preds]
print("Predictions:", pred_species)

plt.figure()
plt.plot(tab)
plt.ylabel("Précision")
plt.xlabel("nb iteration")
plt.show()
