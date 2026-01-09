# Grokking on Modular Arithmetic

## Experiment
This notebook trains a small Transformer model on modular arithmetic tasks, specifically addition modulo $p=97$ (i.e., $a + b \equiv c \pmod{97}$). The input is a sequence like `a + b =` and the target is `c`.

## Objective
The primary objective is to reproduce and observe the **"Grokking"** phenomenon. Grokking describes a phase transition in training where the model initially memorizes the training data (achieving high training accuracy but low validation accuracy) and then, after a long period of further training, suddenly generalizes to the validation set (validation accuracy jumps to ~100%).

## Outcome
- **Training Dynamics**: The model quickly fits the training set (memorization).
- **Grokking**: After extended training (around 1000-2000 steps or more), the validation accuracy spikes, indicating the model has learned the general algorithm for modular addition.
- **Representation Learning**: Visualizations of the learned embeddings (using PCA and Cosine Similarity) reveal that the model organizes the number tokens into a circle, reflecting the underlying cyclic group structure of modular arithmetic.
