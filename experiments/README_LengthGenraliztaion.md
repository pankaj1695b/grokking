# Length Generalization in Addition

## Experiment
This notebook trains a Transformer model to perform standard integer addition on numbers of variable lengths.
- **Training**: Numbers with 1 to 4 digits.
- **Validation**: Numbers with 5 digits (out-of-distribution lengths).

## Objective
The goal is to test **Length Generalization** (or extrapolation). We want to see if a model trained on short sequences can generalize to longer sequences that it has never seen before. This is a known challenge for standard Transformers.

## Outcome
- Uses an `InfiniteAdditionDataset` to generate data on the fly, ensuring the model cannot simply memorize a fixed dataset.
- Evaluates the model's accuracy on longer sequences.
- Integrates **TransformerLens** and **CircuitsVis** to visualize attention patterns, helping to debug and understand how the model attends to digits (e.g., looking at the same position in the other operand).
