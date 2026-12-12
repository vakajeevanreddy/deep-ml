import math
def bell_for_sum(dice, sides):
    # dice: how many dice are rolled and added up
    # sides: how many sides each die has, numbered 1 to sides
    # return [centre, width]: the mean of the total and its standard deviation
    if dice < 1 or sides < 1:
        raise ValueError("Both `dice` and `sides` must be positive integers")
    centre = dice * (sides + 1) / 2.0
    variance = dice * (sides ** 2 - 1) / 12.0
    width = math.sqrt(variance)
    return [centre,width]
