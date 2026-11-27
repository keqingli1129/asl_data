# Stop training when accuracy reaches a threshold (used by the PyTorch training loop)
class StopAtAccuracy:
    def __init__(self, target_accuracy):
        self.target_accuracy = target_accuracy

    def should_stop(self, accuracy):
        # Check if the accuracy has reached the target
        if accuracy is not None and accuracy >= self.target_accuracy:
            print(f"\nReached {self.target_accuracy*100}% accuracy, stopping training!")
            return True
        return False
