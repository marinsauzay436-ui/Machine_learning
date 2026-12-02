import torch
import matplotlib.pyplot as plt

print(torch.__version__)

X = torch.tensor([0.2, 0.4, 0.6, 0.8])
W = torch.tensor([0.1, 0.2, 0.3, 0.4],requires_grad=True)
biais = torch.tensor(0.1,requires_grad=True)

Y = torch.tensor(1.0)
def entrainement(X,Y,learning_rate,epoch):
    T = []
    optimizer = torch.optim.SGD([W, biais], learning_rate)
    for i in range(epoch):
        optimizer.zero_grad()
        z = torch.dot(X,W) + biais
        z_sigmo = torch.sigmoid(z)
        mse = (z_sigmo - Y)**2
        mse.backward()
        T.append(mse.item())
        print(mse)
        optimizer.step()
    plt.figure()
    plt.plot(T)
    plt.show()
entrainement(X,Y,0.1,1000)