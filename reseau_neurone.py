import numpy as np
import math as ma
import matplotlib.pyplot as plt

def sigmoid(X):
    return 1/(1+ma.exp(-X))

def derisigmoid(X):
    return ma.exp(-X)/(1+ma.exp(-X))**2

def MSE(y_pred,y_vrai,n):
    mse_value = 0
    for i in range(0,n):
        mse_value += (y_vrai[i]-y_pred[i])**2
    return mse_value/n

def calcul_dyred(w5,h1,w6,h2,b3):
    eq = w5*h1+w6*h2+b3
    result = derisigmoid(eq)
    return w5*result

def calcul_dh1(w1,x1,w2,x2,b1):
    eq = w1*x1+w2*x2+b1
    result = derisigmoid(eq)
    return x1*result

def calcul_dL(y_pred,y_vrai,n):
    som = 0
    for i in range(0,n):
        som += 2*(y_pred[i]-y_vrai[i])
    return som/n

def h1(w1,x1,x2,w2,b1):
    eq = w1*x1 + x2*w2 + b1
    return sigmoid(eq)

def h2(w3,x1,x2,w4,b2):
    eq = w3*x1 + x2*w4 + b2
    return sigmoid(eq)

def o1(w5,w6,h1,h2,b3):
    eq = w5*h1+w6*h2 +b3
    return sigmoid(eq)

def descente_gradiant(W,learning_rate,calcul_dl_value):
    w_new = W - learning_rate*calcul_dl_value
    return w_new


def main_neurone():
    X = [[0,0], [0,1], [1,0], [1,1]]
    Y = [0,1,1,0]
    y_pred = []
    w1,w2,w3,w4,w5,w6 = np.random.uniform(-1,1,6)
    b1 = 0
    b2 = 0
    b3 = 0
    n = 4
    epoch = 10000
    tab_mse = []
    learning_rate = 0.1
    for j in range(0,epoch):
        for i in range(0,n):
            h1_value = h1(w1,X[i][0],X[i][1],w2,b1)
            h2_value = h2(w3,X[i][0],X[i][1],w4,b2)
            y_pred = [o1(w5,w6,h1_value,h2_value,b3)]
            calcul_dL_value = calcul_dL(y_pred,[Y[i]],1)
            MSE_value = MSE(y_pred,[Y[i]],1)

            gradient_w1 = calcul_dL_value * w5 * derisigmoid(w5*h1_value+w6*h2_value+b3) * derisigmoid(w1*X[i][0]+w2*X[i][1]+b1) * X[i][0]

            gradient_w2 = calcul_dL_value * w5 * derisigmoid(w5*h1_value+w6*h2_value+b3) * derisigmoid(w1*X[i][0]+w2*X[i][1]+b1) * X[i][1]

            gradient_w3 = calcul_dL_value * w6 * derisigmoid(w5*h1_value+w6*h2_value+b3) * derisigmoid(w3*X[i][0]+w4*X[i][1]+b2) * X[i][0]

            gradient_w4 = calcul_dL_value * w6 * derisigmoid(w5*h1_value+w6*h2_value+b3) * derisigmoid(w3*X[i][0]+w4*X[i][1]+b2) * X[i][1]

            gradient_w5 = calcul_dL_value * derisigmoid(w5*h1_value+w6*h2_value+b3) * h1_value

            gradient_w6 = calcul_dL_value * derisigmoid(w5*h1_value+w6*h2_value+b3) * h2_value

            gradient_b1 = calcul_dL_value * w5 * derisigmoid(w5*h1_value+w6*h2_value+b3) * derisigmoid(w1*X[i][0]+w2*X[i][1]+b1)

            gradient_b2 = calcul_dL_value * w6 * derisigmoid(w5*h1_value+w6*h2_value+b3) * derisigmoid(w3*X[i][0]+w4*X[i][1]+b2)

            gradient_b3 = calcul_dL_value * derisigmoid(w5*h1_value+w6*h2_value+b3)

            w1 = descente_gradiant(w1,learning_rate,gradient_w1)
            w2 = descente_gradiant(w2,learning_rate,gradient_w2)
            w3 = descente_gradiant(w3,learning_rate,gradient_w3)
            w4 = descente_gradiant(w4,learning_rate,gradient_w4)
            w5 = descente_gradiant(w5,learning_rate,gradient_w5)
            w6 = descente_gradiant(w6,learning_rate,gradient_w6)
            b1 = descente_gradiant(b1,learning_rate,gradient_b1)
            b2 = descente_gradiant(b2,learning_rate,gradient_b2)
            b3 = descente_gradiant(b3,learning_rate,gradient_b3)

            y_pred_global = []

        for i in range(n):
            h1_value = h1(w1,X[i][0],X[i][1],w2,b1)
            h2_value = h2(w3,X[i][0],X[i][1],w4,b2)
            y_pred_global.append(o1(w5,w6,h1_value,h2_value,b3))

        MSE_value = MSE(y_pred_global,Y,n)
        tab_mse.append(MSE_value)
    plt.figure()
    plt.plot(tab_mse)
    plt.ylabel("MSE")
    plt.xlabel("Epoch")
    plt.title("Evolution de la fonction de coût")
    plt.grid()
    plt.show()
    return w1,w2,w3,w4,w5,w6,b1,b2,b3

w1,w2,w3,w4,w5,w6,b1,b2,b3 = main_neurone()

def prediction_valeur(w1,w2,w3,w4,w5,w6,b1,b2,b3):
    x1 = 1
    x2 = 0
    H1 = h1(w1,x1,x2,w2,b1)
    H2 = h2(w3,x1,x2,w4,b2)
    sortie = o1(w5,w6,H1,H2,b3)
    print(sortie)

prediction_valeur(w1,w2,w3,w4,w5,w6,b1,b2,b3)
