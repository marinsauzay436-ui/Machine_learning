from sklearn.datasets import fetch_california_housing
import torch
import matplotlib.pyplot as plt
import numpy as np
from sklearn.model_selection import train_test_split
import copy


housing = fetch_california_housing()

X = torch.tensor(housing.data, dtype=torch.float32)
Y = torch.tensor(housing.target, dtype=torch.float32)

xtrain,xtest,ytrain,ytest = train_test_split(X,Y,test_size=0.3,random_state=4)
xvalidation,xtest,yvalidation,ytest = train_test_split(xtest,ytest,test_size=0.3,random_state=4)
moyenne = xtrain.mean(dim=0)
ecart_type = xtrain.std(dim=0)
xvalidation = (xvalidation - moyenne) / ecart_type
yvalidation = yvalidation.reshape(-1, 1)
xtrain = (xtrain - moyenne) / ecart_type
xtest = (xtest - moyenne) / ecart_type
ytest = ytest.reshape(-1, 1)
ytrain = ytrain.reshape(-1, 1)
couche = torch.nn.ModuleList()
detail_couche = [32, 16, 8, 1]

def estimation_maison():
    X_maison = []
    X_maison.append(float(input("Revenu médian des ménages: ")))
    X_maison.append(float(input("Âge médian des logements: ")))
    X_maison.append(float(input("Nombre moyen de pièces par logement: ")))
    X_maison.append(float(input("Nombre moyen de chambres par logement: ")))
    X_maison.append(float(input("Population du secteur: ")))
    X_maison.append(float(input("Nombre moyen d'occupants par logement: ")))
    X_maison.append(float(input("Latitude: ")))
    X_maison.append(float(input("Longitude: ")))
    X_maison = torch.tensor(X_maison,dtype = torch.float32)
    X_maison = (X_maison - X.mean(dim=0)) / X.std(dim=0)
    return X_maison
    

def reseau_neurone():
    torch.manual_seed(42)
    epoch_ = 10000
    Graph = []
    learning_rate = 0.1
    T = []
    Tab_vali = []
    meilleur_mse = float("inf")
    couche_fin = None
    tempo = 0
    timer = 0
    couche = torch.nn.ModuleList()
    nb_entree = xtrain.shape[1]
    for i in range(len(detail_couche)):
        couche.append(torch.nn.Linear(nb_entree, detail_couche[i]))
        nb_entree = detail_couche[i]
    optimizer = torch.optim.SGD(couche.parameters(), lr=learning_rate)

    for j in range(epoch_):
            print(j)
            X_cou = xtrain
            optimizer.zero_grad()
            for i in range(len(couche)-1):
                z = couche[i](X_cou)
                z_sigmo = torch.relu(z)
                X_cou = z_sigmo
            z_sigmo = couche[-1](X_cou)
            mse = torch.mean((z_sigmo - ytrain)**2)
            mse.backward()
            T.append(mse.item())
            optimizer.step()
            Tab_vali.append(validation(couche))
            if(len(Tab_vali)>1):
                if(T[-1]>T[-2]):
                    if(timer == 10):
                        learning_rate = learning_rate/1.1
                        optimizer = torch.optim.SGD(couche.parameters(), lr=learning_rate)
                        timer = 0
                    else:
                        timer +=1

            if(Tab_vali[-1]>meilleur_mse):
                if(tempo == 100):
                    break
                else:
                    tempo+=1

            else:
                tempo = 0
                couche_fin = copy.deepcopy(couche)
                meilleur_mse = Tab_vali[-1]
                        
                    
    print("MSE finale :", T[-1])

    plt.plot(T, label="Train")
    plt.plot(Tab_vali, label="Validation")

    plt.axvline(np.argmin(Tab_vali),
            color="red",
            linestyle="--",
            label="Meilleur modèle")

    plt.legend()
    plt.xlabel("Epoch")
    plt.ylabel("MSE")
    plt.show()
    return couche_fin


def validation(couche):

    X_cou = xvalidation

    for i in range(len(couche)-1):
        z = couche[i](X_cou)
        z_relu = torch.relu(z)
        X_cou = z_relu

    z_relu = couche[-1](X_cou)
    mse = torch.mean((z_relu - yvalidation)**2)

    return mse.item()



def predition(couche):
    T = []
    for g in range(len(xtest)):
        X_cou = xtest[g]
        for i in range(len(couche)-1):
            z = couche[i](X_cou)
            z_relu = torch.relu(z)
            X_cou = z_relu
        z_relu = couche[-1](X_cou)
        mse = torch.mean((z_relu - ytest[g])**2)
        T.append(mse.item())
    print("MSE test :", np.mean(T))

couche = reseau_neurone()
predition(couche)