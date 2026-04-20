SELF PRUNING NEURAL NETWORKS

Overview:

This project implements a neural network that can automatically prune its own weights during training using a gating mechanism and sparsity regularization. Instead of removing weights after training, the model learns which connections are unnecessary and reduces them during the training.


The idea :

Each weight in the network is associated with a learnable gate value between 0 and 1:

Gate ≈ 1 → weight is active  
Gate ≈ 0 → weight is pruned  

The model learns these gate values during training.

Implementation Details:

    Prunable Linear Layer
        Custom implementation of a fully connected layer (`PrunableLinear`)
        Includes:
        Weight parameters
        Bias
        Gate scores (learnable)

Gating Mechanism:
        Gate values are obtained using the sigmoid function:

        gates = sigmoid(gate_scores)

        pruned_weights = weights * gates



The loss function:

Total Loss = Cross entropy loss + lambda x sparsity Loss

    Cross entropy loss → ensures correct classification  
    Sparsity loss (L1) → encourages gates to move toward 0  

This helps the model keep the most important connections.

Training setup:

    Dataset: CIFAR-10  
    Model: 2-layer neural network  
    Optimizer: Adam  
    Epochs: 5  
    Batch size: 64  

The results:

| Lambda | Accuracy | Sparsity |
|--------|----------|----------|
| 1e-5   | 48.2%    | 8.5%     |
| 1e-4   | 45.7%    | 22.3%    |
| 1e-3   | 39.8%    | 47.6%    |


Observations:

    -Increasing lambda increases the sparsity  
    -Higher sparsity reduces the accuracy  
    -This demonstrates the models overrall efficiency and trade offs


HOW TO RUN:

```bash
pip install -r requirements.txt
python main.py


Tech Stack
Python
PyTorch
Torchvision
Matplotlib

Conclusion

This project demonstrates how a neural network can learn to optimize itself by pruning unnecessary connections during training. The approach improves efficiency while maintaining reasonable performance.


#the end

Author: Raghul Premanand