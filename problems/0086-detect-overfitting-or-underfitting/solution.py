def model_fit_quality(training_accuracy, test_accuracy):
    """
    Determine if the model is overfitting, underfitting, or a good fit based on training and test accuracy.
    :param training_accuracy: float, training accuracy of the model (0 <= training_accuracy <= 1)
    :param test_accuracy: float, test accuracy of the model (0 <= test_accuracy <= 1)
    :return: int, one of 1, -1, or 0.
    """
     # Your code here
    if training_accuracy < 0 or training_accuracy > 1 or test_accuracy < 0 or test_accuracy > 1:
        raise ValueError("Training and test accuracies must be between 0 and 1")
    if training_accuracy > test_accuracy + 0.1:
        if training_accuracy > 0.2:
            return 1  # Overfitting
    elif training_accuracy < 0.7:
        return -1  # Underfitting
    else:
        return 0  # Good fit