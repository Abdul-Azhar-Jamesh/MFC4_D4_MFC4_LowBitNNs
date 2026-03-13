#include "classify_mnist_int8.h"
#include "classify_mnist_int8_initialize.h"
#include "classify_mnist_int8_terminate.h"
#include <stdio.h>      
#include "my_image.h"   

// Forward declaration so the compiler knows this function exists
void main_classify_mnist_int8();

int main(int, char **)
{
  // Initialize the neural network application
  classify_mnist_int8_initialize();
  
  // Run our custom image prediction
  main_classify_mnist_int8();
  
  // Clean up
  classify_mnist_int8_terminate();
  return 0;
}

void main_classify_mnist_int8()
{
  float out[10];
  
  // Call the entry-point using our REAL image from my_image.h!
  classify_mnist_int8(real_image, out);
  
  // Print the results to the terminal
  printf("\n--- Neural Network Output ---\n");
  int best_class = 0;
  float max_prob = -1.0;
  
  for(int i = 0; i < 10; i++) {
      printf("Digit %d: %.4f\n", i, out[i]);
      if(out[i] > max_prob) {
          max_prob = out[i];
          best_class = i;
      }
  }
  
  printf("\nPrediction: This looks like a %d!\n", best_class);
  printf("-----------------------------\n\n");
}