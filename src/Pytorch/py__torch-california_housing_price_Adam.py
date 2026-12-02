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
    plt.ion()

    fig, ax = plt.subplots()

    line_train, = ax.plot([], [], label="Train")
    line_val, = ax.plot([], [], label="Validation")

    ax.set_xlabel("Epoch")
    ax.set_ylabel("MSE")
    ax.legend()

    plt.show(block=False)
    torch.manual_seed(42)
    epoch_ = 100000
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
    optimizer = torch.optim.Adam(couche.parameters(),lr=0.001,betas=(0.9, 0.999),eps=1e-8)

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
            if j % 10 == 0:
                line_train.set_data(range(len(T)), T)
                line_val.set_data(range(len(Tab_vali)), Tab_vali)

                ax.relim()
                ax.autoscale_view()

                ax.set_title(f"Epoch {j} | Train : {T[-1]:.4f} | Val : {Tab_vali[-1]:.4f}")

                fig.canvas.draw_idle()
                fig.canvas.flush_events()

                plt.pause(0.001)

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
    line_train.set_data(range(len(T)), T)
    line_val.set_data(range(len(Tab_vali)), Tab_vali)

    ax.axvline(
    np.argmin(Tab_vali),
    color="red",
    linestyle="--",
    label="Meilleur modèle"
    )

    ax.relim()
    ax.autoscale_view()
    ax.legend()

    plt.ioff()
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