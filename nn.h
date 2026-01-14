#ifndef NN_H
#define NN_H

#include <stdlib.h>

typedef struct {
	float w1;
	float w2;
	float bias;
	float lr;
} Perceptron;

Perceptron* nn_create(float lr);

float nn_predict(Perceptron* p, float x1, float x2);

void nn_train(Perceptron* p, float x1, float x2, float target);

void nn_destroy(Perceptron* p);

float sigmoid(float x);
float sigmoid_derivative(float x);

#endif