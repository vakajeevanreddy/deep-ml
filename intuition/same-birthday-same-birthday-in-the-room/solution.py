def chance_shared(people, days):
    # people: how many people are in the room
    # days: how many equally likely birthdays there are (365 on Earth)
    # return the chance, from 0 to 1, that at least two of them share a birthday
    if people > days:
        return 1.0
    unique = 1.0
    for i in range(people):
        unique *= (days - i) / days
    return 1.0 - unique
