import time
import numpy as np
import cv2
from app.a1_operator import A1Operator
from app.a5_n88_operator import A5N88Config, run_a5_n88


def timed(label):
    class Timer:
        def __enter__(self):
            self.start = time.perf_counter()

        def __exit__(self, exc_type, exc_value, traceback):
            print(f"{label}: {time.perf_counter() - self.start:.3f}s")

    return Timer()


def benchmark_page(observed, seed):
    with timed("A1 operator construction"):
        a1_operator = A1Operator()

    with timed("A1/V7.8/V8.9.1"):
        a1 = a1_operator.run_page(
            observed=observed,
            reviewed_seed=seed,
            page="benchmark",
        )

    routes = a1.routes
    mask = a1.authoritative_mask
    ambiguous = routes["ambiguous"]

    config = A5N88Config(
        clean_threshold=0.995,
        minimum_clean_run=2,
        ensemble_reducer="mean",
        batch_size=512,
    )

    with timed("A5-N88"):
        result = run_a5_n88(
            observed=observed,
            a1_output=a1.a1,
            authoritative_mask=mask,
            ambiguous_mask=ambiguous,
            paper_estimate=a1.paper,
            horizontal_support=routes["horizontal"],
            vertical_support=routes["vertical"],
            compact_support=routes["compact"],
            p_annotation=np.zeros(observed.shape, np.float32),
            eligible_mask=mask & ambiguous,
            config=config,
        )

    print("A1 changed pixels:", int(np.count_nonzero(a1.a1 != observed)))
    print("A5 clean pixels:", int(np.count_nonzero(result.clean_mask)))
