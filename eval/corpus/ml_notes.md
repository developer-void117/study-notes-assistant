# Week 1: Supervised Learning Basics

In supervised learning, a model learns a mapping from inputs to labelled outputs. Regression predicts continuous values, while classification predicts discrete classes.

The bias-variance trade-off describes two sources of error. High bias means the model is too simple and underfits the training data. High variance means the model is too sensitive to the training data and overfits, performing well on training data but poorly on unseen data.

Data is usually split into a training set, a validation set and a test set. The validation set is used to tune hyperparameters, and the test set is used only once, at the end, to estimate generalisation performance. k-fold cross-validation splits the data into k folds and trains k models, each time holding out a different fold for validation.

---

# Week 2: Gradient Descent and Regularization

Gradient descent minimises a loss function by repeatedly updating the parameters in the direction of the negative gradient. The learning rate controls the step size: if it is too large, training can diverge; if it is too small, training is very slow.

Stochastic gradient descent (SGD) estimates the gradient from a single example or a small mini-batch, which makes each update cheaper and adds noise that can help escape shallow local minima.

Regularization reduces overfitting by penalising large weights. L1 regularization (Lasso) adds the sum of absolute weights to the loss and tends to produce sparse models with many weights exactly zero. L2 regularization (Ridge) adds the sum of squared weights and shrinks all weights smoothly towards zero.

---

# Week 3: Evaluation Metrics

Precision is the fraction of predicted positives that are actually positive: TP / (TP + FP). Recall is the fraction of actual positives that the model finds: TP / (TP + FN). The F1 score is the harmonic mean of precision and recall.

Accuracy can be misleading on imbalanced datasets: a model that always predicts the majority class can reach 99 percent accuracy when only 1 percent of examples are positive.

The ROC curve plots the true positive rate against the false positive rate at different thresholds. The area under the ROC curve (AUC) equals the probability that the model ranks a random positive example above a random negative example.
