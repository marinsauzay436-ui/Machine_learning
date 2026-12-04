import torch
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
import copy
import numpy as np

transform = transforms.ToTensor()

train_data = datasets.MNIST(
    root="./data",
    train=True,
    download=True,
    transform=transform
)

X = train_data.data
Y = train_data.targets
X = train_data.data.float().reshape(-1, 784) / 255.0

test_data = datasets.MNIST(
    root="./data",
    train=False,
    download=True,
    transform=transform
)
xtest = test_data.data.float().reshape(-1, 784) / 255.0
ytest = test_data.targets
image, label = train_data[0]



xtrain,xvalidation,ytrain,yvalidation = train_test_split(X,Y,test_size=0.3,random_state=4)


def entrainement():
    reseau = [784,128,64,10]
    Tab_vali = []
    T = []
    couche = torch.nn.ModuleList()
    critere = torch.nn.CrossEntropyLoss()
    learning_rate = 0.7
    epoch_ = 300
    timer = 0
    tempo = 0
    meilleure_loss = float("inf")
    for i in range(len(reseau)-1):
        couche.append(torch.nn.Linear(reseau[i], reseau[i+1]))
    optimizer = torch.optim.SGD(couche.parameters(), lr=learning_rate)
    for i in range(epoch_):
        print(i)
        X_cou = xtrain
        optimizer.zero_grad()
        for i in range(len(couche)-1):
            z = couche[i](X_cou)
            z_relu = torch.relu(z)
            X_cou = z_relu
        z_relu = couche[-1](X_cou)
        loss = critere(z_relu, ytrain)
        loss.backward()
        T.append(loss.item())
        optimizer.step()
        Tab_vali.append(validation(couche))

        if(len(Tab_vali)>1):
            if(T[-1]>T[-2]):
                if(timer == 10):
                    learning_rate = learning_rate/1.4
                    optimizer = torch.optim.SGD(couche.parameters(), lr=learning_rate)
                    timer = 0
                else:
                    timer +=1
        
        if(Tab_vali[-1]>meilleure_loss):
            if(tempo == 100):
                break
            else:
                tempo+=1
        
        else:
            tempo = 0
            couche_fin = copy.deepcopy(couche)
            meilleure_loss = Tab_vali[-1]
                                
                            
    print("loss finale :", T[-1])
        
    plt.plot(T, label="Train")
    plt.plot(Tab_vali, label="Validation")
    plt.axvline(np.argmin(Tab_vali),color="red",linestyle="--",label="Meilleur modèle")
    plt.legend()
    plt.xlabel("Epoch")
    plt.ylabel("loss")
    plt.show()
    print(np.exp(-meilleure_loss))
    return couche_fin


def validation(couche):

    X_cou = xvalidation
    critere = torch.nn.CrossEntropyLoss()
    for i in range(len(couche)-1):
        z = couche[i](X_cou)
        z_relu = torch.relu(z)
        X_cou = z_relu

    z_relu = couche[-1](X_cou)
    loss = critere(z_relu, yvalidation)

    return loss.item()

def prediction(couche):
    T = []
    nb_correct = 0
    critere = torch.nn.CrossEntropyLoss()
    for g in range(len(xtest)):
        X_cou = xtest[g]
        for i in range(len(couche)-1):
            z = couche[i](X_cou)
            z_relu = torch.relu(z)
            X_cou = z_relu
        z_relu = couche[-1](X_cou)
        loss = critere(z_relu, ytest[g])
        T.append(loss.item())
        prediction = torch.argmax(z_relu, dim=0)
        if prediction == ytest[g]:
            nb_correct += 1

    accuracy =  accuracy = nb_correct / len(xtest) * 100

    print("Accuracy :", accuracy, "%")
    print("Loss test :", np.mean(T))
    prediction = torch.argmax(z_relu, dim=0)
    probabilites = torch.softmax(z_relu, dim=0)
    #print("la proba des nombres :",probabilites)
    #print("Prédiction :", prediction.item())
    #print("Valeur réelle :", ytest.item())
    prediction = torch.argmax(z_relu, dim=0)

    return prediction
    
    
    
    
couche = entrainement()
prediction(couche)
