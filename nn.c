#include <stdlib.h>
#include <math.h>
#include "nn.h"

float sigmoid(float x) {
	return 1.0f / (1.0f + expf(-x));
}

float sigmoid_derivative(float x) {
	return x * (1.0f - x);
}

Perceptron* nn_create(float lr) {
	Perceptron* p = (Perceptron*)malloc(sizeof(Perceptron));

	if (p == NULL) return NULL;

	p->w1 = (float)rand() / (float)RAND_MAX;
	p->w2 = (float)rand() / (float)RAND_MAX;
	p->bias = (float)rand() / (float)RAND_MAX;
	p->lr = lr;

	return p;
}

float nn_predict(Perceptron* p, float x1, float x2) {
	float sum = (x1 * p->w1) + (x2 * p->w2) + p->bias;
	return sigmoid(sum);
}

void nn_train(Perceptron* p, float x1, float x2, float target) {
	float prediction = nn_predict(p, x1, x2);

	float error = target - prediction;

	float gradient = error * sigmoid_derivative(prediction);

	p->w1 += gradient * x1 * p->lr;
	p->w2 += gradient * x2 * p->lr;
	p->bias += gradient * p->lr;
}

void nn_destroy(Perceptron* p) {
	free(p);
}