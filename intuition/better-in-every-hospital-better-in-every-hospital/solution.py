def treatment_effect(hospitals):
    total_patients = sum(t_total + u_total for _, t_total, _, u_total in hospitals)
    if total_patients == 0:
        return 0.0
    effect = 0.0
    for t_rec, t_total, u_rec, u_total in hospitals:
        weight = (t_total + u_total) / total_patients
        treated_rate = t_rec / t_total if t_total else 0.0
        untreated_rate = u_rec / u_total if u_total else 0.0
        effect += weight * (treated_rate - untreated_rate)
    return effect