#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include "nn.h"

int main() {
	srand(time(NULL));

	Perceptron* model = nn_create(0.1f);

	if (model == NULL) {
		printf("Out of memory!\n");
		return 1;
	}

	float inputs[4][2] = {{0,0},{0,1},{1,0},{1,1}};
	float targets[4] = { 0,1,1,1 };

	printf("Starting training for 2000 iterations...\n");

	for (int i = 0; i < 2000; i++) {
		for (int j = 0; j < 4; j++) {
			nn_train(model, inputs[j][0], inputs[j][1], targets[j]);
		}
	}

	printf("\n--- Test results ---\n");

	for (int j = 0; j < 4; j++) {
		float result = nn_predict(model, inputs[j][0], inputs[j][1]);

		printf("Input: %.0f, %.0f | Result: %.4f | Output: %s\n",
			inputs[j][0], inputs[j][1], result, (result > 0.5f) ? "TRUE" : "FALSE");
	}

	int x = scanf("...");

	nn_destroy(model);

	return 0;
}