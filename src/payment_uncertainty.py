import numpy as np
import pandas as pd


MIN_SUPPORT = 20


def conditional_payment_days(
    due_date,
    start_date,
    model_delay,
    residuals,
    min_support=MIN_SUPPORT
):
    due = pd.Timestamp(due_date).normalize()
    start = pd.Timestamp(start_date).normalize()

    residuals = np.asarray(residuals, dtype=float)
    residuals = residuals[np.isfinite(residuals)]

    if not np.isfinite(model_delay):
        raise ValueError("Model delay must be finite.")

    due_offset = (due - start).days

    candidate_days = due_offset + np.rint(
        model_delay + residuals
    ).astype(int)

    earliest_day = 1 if due < start else 0

    feasible = candidate_days[
        candidate_days >= earliest_day
    ]

    if len(feasible) < min_support:
        return np.array([], dtype=int)

    return feasible


if __name__ == "__main__":

    from src.simulation import get_residuals

    residuals = get_residuals()

    for due in [
        "2026-12-27",
        "2026-12-15",
        "2026-10-01"
    ]:
        candidates = conditional_payment_days(
            due_date=due,
            start_date="2026-12-20",
            model_delay=7,
            residuals=residuals
        )

        print("Due date:", due)
        print("Feasible observations:", len(candidates))

        if len(candidates):
            print("Median days until payment:",
                  np.median(candidates))
        else:
            print("Manual review required")

        print("-" * 40)
