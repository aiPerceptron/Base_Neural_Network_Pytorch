# Fully Connected Neural Network (My FIRST Neural Network in PyTorch)

#1: creating the data
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
import torch
from torch import nn, optim
from tqdm import tqdm

# Inspecting the hardware # preparation 1

isgpu = torch.cuda.is_available()
if isgpu is True:
    print("GPU is available")
else:
    print("GPU isn't available")

# Hyperparameters # preparation 2

n_epochs = 10
lr = 0.01
n_Neurons1 = 4

# Getting the data #1

# Random Data Set
N = 1000 # how many people(or samples) we have, or the rows
F = 2 # the features, or the columns

n_classes = 3
X, y = make_classification(n_samples=N, # relates to both X(features) and y (targets/class labels)
                           n_features=F, # number of different features (saved to X) but it's read by y
                           n_informative=2, # adds on to X(features)
                           n_redundant=0, # adds on to X(features)
                           n_classes=n_classes, # created because of the X(features) (saved to y(targets/class labels))
                           n_clusters_per_class = 1, # how many clusters are in 1 class (related to X(features))
                           class_sep=5) # how far apart each class is from each other (related to X(features))


X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25)

X_train = torch.tensor(X_train).to(torch.float32)
X_test = torch.tensor(X_test).to(torch.float32)
y_train = torch.tensor(y_train).to(torch.int64)
y_test = torch.tensor(y_test).to(torch.int64)

# Plotting the data
plt.scatter(X[:,0],X[:,1],c=y)

# Picking the model #2

model = nn.Sequential(nn.Linear(F,n_Neurons1), # the linear part
                      nn.Sigmoid(), # the activation part
                      nn.Linear(n_Neurons1,n_classes)) # you dont need the activation part for the last neuron, since we will do it after

# In scikitlearn you create this model by using this line of code
# model = sklearn.neural_network.MLPClassifier(hidden_layer_sizes=(n_Neurons1,))
# the comma is there because you need it to create tuple that has only a single item

# Training #3

loss_function = nn.CrossEntropyLoss()
optimizer = optim.SGD(model.parameters(), lr=lr)
for epoch in tqdm(range(n_epochs)):
    for i in range(len(X_train)):
        ml_out = model(X_train[i])
        loss = loss_function(ml_out,y_train[i]) # you're comparing out with y[i] here to see the loss
        optimizer.zero_grad() # sets gradient to 0 
        loss.backward() # compute the gradient
        optimizer.step() # goes down the gradient in little baby steps

# Testing #4
ml_out = model(X_test)

# Calculating the percent accuracy 
y_hat = ml_out.argmax(axis=1)
compare_y_test_y_hat = y_hat == y_test

percent_accuracy = (sum(compare_y_test_y_hat)/len(y_hat))*100
print(str(int(percent_accuracy))+"%")
