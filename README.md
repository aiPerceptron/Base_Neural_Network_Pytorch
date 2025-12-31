# Base Neural Network in Pytorch

## Introduction
I created my first neural network in Pytorch. What is a neural network? It is a bunch of artificial neurons connected together, like if your brain was on a computer. 

## Base Neural Network VS Multi Layered Perceptron
A base neural network is also known as a multi layered perceptron in the scikitlearn module. Scikitlearn named its neural network model multi layered perceptron because the perceptron is what someone named Frank Rosenblatt named his machine learning model that he created in 1960. The perceptron is a neuron, so the multilayered percentron is a neural network meaning a base neural network and a multi layered perceptron are the same thing.

## Summary of How the Code Works
We're not going to go into all the details here, instead we will just cover the basics of how this machine works. First we will use scikitlearns **make_classification** and **train_test_split** modules. These will be used to create and split up the data set that is randomly generated each time this code is ran. One that is done we will take from Pytorch.nn the **nn.Sequential** object in order to build our machine learning model. Then we will run this all through the training loops in order to train the model on the random data. Finally, we can test it and see its accuracy.

## Example of Accuracy
In the **make_classification** function from scikitlearn, we can change the seperation between the different types of data. When we raise the seperation, the machine learning model becomes accurate. Sequentially, when we lower the seperation the machine learning model becomes less accurate. We can see the percentage right and the data represented by circles on these two graphs.

![far_seperation](far_seperation.png)
![low_seperation](low_seperation.png)
