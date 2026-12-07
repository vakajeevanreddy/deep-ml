from typing import Tuple

def early_stopping(val_losses: list[float], patience: int, min_delta: float) -> Tuple[int, int]:
    # Your code here
    if not val_losses:
        raise ValueError("val_losses must not be Empty")
    if patience < 1:
        raise ValueError("patience must be atleast 1")
    if min_delta < 0:
        raise ValueError("min_delta must be non negative")
    best_loss = val_losses[0]
    best_epoch = 0
    epochs_with_improvement = 0
    for epoch in range(1, len(val_losses)):
        loss = val_losses[epoch]
        if loss < best_loss - min_delta:
            best_loss = loss
            best_epoch = epoch
            epochs_with_improvement = 0
        else:
            epochs_with_improvement += 1
            if epochs_with_improvement >= patience:
                return epoch,best_epoch
    return len(val_losses) - 1 , best_epoch
