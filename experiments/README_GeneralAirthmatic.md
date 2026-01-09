# General Arithmetic with Digit Tokenization

## Experiment
This notebook explores training a Transformer on modular arithmetic where numbers are represented as sequences of digits rather than atomic tokens. For example, the number `12` is tokenized as `[1, 2]`.

## Objective
The objective is to determine if the model can learn arithmetic operations using a digit-based representation. This is a step towards more general arithmetic capabilities compared to learning a lookup table for atomic tokens. It checks if the grokking phenomenon persists with this representation.

## Outcome
- The notebook sets up a `DigitModularDataset` and trains a Transformer.
- It monitors training and validation accuracy over 10,000 steps.
- It includes a manual inference section to verify that the model correctly predicts the result digits for given input digits.
