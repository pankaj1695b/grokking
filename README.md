# Grokking and Generalization Experiments

This project explores the **"Grokking"** phenomenon and **Length Generalization** capabilities in Transformer models trained on arithmetic tasks. It includes implementations of custom Transformer models, various arithmetic datasets, and a suite of experiments to analyze model behavior.

## Project Structure

*   **`model/`**: Contains the PyTorch implementation of the Transformer model (`GrokkingTransformer`).
*   **`data_loader/`**: Contains dataset implementations for modular arithmetic, digit-based arithmetic, and infinite addition tasks.
*   **`experiments/`**: Contains Jupyter notebooks for running experiments and analyzing results.

## Experiments

The `experiments/` folder contains the following investigations. Each experiment has its own detailed README.

### 1. [Grokking on Modular Arithmetic](experiments/README_Grokking.md)
*   **Notebook**: `experiments/Grokking.ipynb`
*   **Description**: Reproduces the classic Grokking phenomenon where a model trained on modular addition ($a + b \pmod{97}$) initially memorizes the data and later generalizes after extended training.
*   **Key Outcome**: Visualizes the transition from memorization to generalization and the emergence of circular embedding structures.

### 2. [General Arithmetic with Digit Tokenization](experiments/README_GeneralAirthmatic.md)
*   **Notebook**: `experiments/GeneralAirthmatic.ipynb`
*   **Description**: Investigates arithmetic learning using digit-level tokenization (e.g., `[1, 2]` for 12) instead of atomic tokens.
*   **Key Outcome**: Verifies if the model can learn arithmetic operations and exhibit grokking with a more general representation.

### 3. [Length Generalization in Addition](experiments/README_LengthGenraliztaion.md)
*   **Notebook**: `experiments/LengthGenraliztaion.ipynb`
*   **Description**: Tests the model's ability to generalize to sequence lengths longer than those seen during training (e.g., training on 4 digits, validating on 5).
*   **Key Outcome**: Highlights the challenges of length extrapolation in standard Transformers.

### 4. [Length Generalization with Chain-of-Thought (CoT)](experiments/README_LengthGenraliztaion-COT.md)
*   **Notebook**: `experiments/LengthGenraliztaion-COT.ipynb`
*   **Description**: Extends the length generalization experiment by using a Chain-of-Thought / scratchpad approach, where the model outputs intermediate steps.
*   **Key Outcome**: Evaluates if explicit reasoning steps improve the model's ability to generalize to unseen lengths.

## Getting Started

1.  Install dependencies (PyTorch, Matplotlib, Jupyter, etc.).
2.  Navigate to the `experiments/` directory.
3.  Run the desired Jupyter notebook to reproduce the results.
