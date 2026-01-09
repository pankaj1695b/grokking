# Length Generalization with Chain-of-Thought (CoT)

## Experiment
This notebook extends the length generalization experiment by using a **Chain-of-Thought (CoT)** or scratchpad approach. The model is trained to output intermediate steps or a specific format that aids computation before producing the final answer.

## Objective
The objective is to improve the model's ability to generalize to longer sequences by decomposing the addition problem into simpler steps (like carrying over digits), which the model outputs explicitly. This is hypothesized to be more robust than direct answer prediction for algorithmic tasks.

## Outcome
- Uses a `CoTAdditionDataset` which likely includes intermediate computation tokens.
- Trains for more steps (20,000) compared to the standard approach.
- Evaluates if the CoT approach yields better accuracy on unseen lengths (5 digits) compared to the direct prediction model.
- Includes attention visualization tools to analyze the internal mechanism of the CoT processing.
