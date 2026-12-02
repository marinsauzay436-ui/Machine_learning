import torch
import matplotlib.pyplot as plt

print(torch.__version__)

X = torch.tensor([[0.2, 0.4, 0.6, 0.8],[0.4, 0.9, 0.3, 0.15]])
W1 = torch.tensor([[0.1, 0.2, 0.3, 0.4],[0.63, 0.23, 0.39, 0.76]],requires_grad=True)
W2 = torch.tensor([0.3,0.87],requires_grad=True)
biais1 = torch.tensor([0.1,0.1],requires_grad=True)
biais2 = torch.tensor([0.1],requires_grad=True)

Y = torch.tensor([1.0,0.0])
def entrainement(X,Y,learning_rate,epoch):
    T = []
    optimizer = torch.optim.SGD([W1, biais1, W2, biais2],lr=learning_rate)
    for i in range(epoch):
        optimizer.zero_grad()
        z = torch.matmul(X,W1.T) + biais1
        z_sigmo = torch.sigmoid(z)
        z = torch.matmul(z_sigmo,W2) + biais2
        z_sigmo = torch.sigmoid(z)
        mse = torch.mean((z_sigmo - Y)**2)
        mse.backward()
        T.append(mse.item())
        print(mse)
        optimizer.step()
    plt.figure()
    plt.plot(T)
    plt.show()
entrainement(X,Y,0.1,1000)