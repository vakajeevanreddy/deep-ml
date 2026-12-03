def chance_if_switch(doors, opened, host_knows):
    # doors: how many doors there are; the prize is behind one at random, and you picked door 1
    # opened: how many of the other doors the host opened, all of them empty
    # host_knows: True if the host knows where the prize is (he only opens empty doors), False if he opened doors at random and they happened to be empty
    # return the chance you win if you switch to one particular other door that's still closed
    if doors < 3:
        raise ValueError("doors must be at least 3")
    if opened < 0 or opened > doors - 2:
        raise ValueError("opened must be between 0 and doors - 2 inclusive")

    remaining_other_closed = doors - 1 - opened

    if host_knows:
        return (doors - 1) / (doors * remaining_other_closed)

    return 1 / (doors - opened)