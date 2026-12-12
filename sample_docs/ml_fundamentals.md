# Machine Learning Fundamentals – Course Notes

## Supervised and unsupervised learning

In supervised learning the model is trained on examples that already have the correct answer, called labels. Regression predicts a continuous number, such as a house price, while classification predicts a category, such as whether an email is spam. In unsupervised learning there are no labels. The model looks for structure on its own, for example grouping customers into clusters with k-means.

## Train, validation and test sets

Data is usually split into three parts. The training set is used to fit the model's parameters. The validation set is used to choose hyperparameters and compare models. The test set is kept aside until the very end and is used only once, to estimate how the final model will perform on new data. A common split is 70% training, 15% validation and 15% test.

## Overfitting and underfitting

Overfitting happens when a model learns the noise in the training data instead of the general pattern. It shows up as very high training accuracy but much lower validation accuracy. Ways to reduce overfitting include collecting more data, regularization (L1 or L2), dropout in neural networks, data augmentation, and early stopping. Underfitting is the opposite problem: the model is too simple to capture the pattern, so both training and validation scores are low.

## Cross-validation

In k-fold cross-validation the training data is divided into k equal folds. The model is trained k times, each time holding out a different fold for validation, and the k scores are averaged. This gives a more reliable estimate than a single split, especially on small datasets. Five or ten folds are typical choices.

## Evaluation metrics for classification

Accuracy is the share of correct predictions, but it can be misleading on imbalanced data. Precision is the share of predicted positives that are truly positive. Recall is the share of actual positives that the model found. The F1 score is the harmonic mean of precision and recall. For a fraud detection model, recall is often more important, because missing a fraud case is more costly than a false alarm.

## Gradient descent

Gradient descent is the optimization method used to train most models. At each step it computes the gradient of the loss with respect to the parameters and moves the parameters a small step in the opposite direction. The size of the step is set by the learning rate. If the learning rate is too high, training can diverge; if it is too low, training is very slow. Mini-batch gradient descent computes the gradient on a small batch of examples at a time, which is the standard approach for deep learning.
