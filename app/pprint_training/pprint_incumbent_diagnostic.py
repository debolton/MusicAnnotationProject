import inspect
import numpy as np

from . import pprint_assessment_adaptors as adapters


def diagnose_page(dataset_id, page, challenger_rows):
    """
    Compare the incumbent adapter with the frozen operator.

    challenger_rows:
        DataFrame containing dataset_id, page, y, x.
    """

    operator = adapters._operator

    if operator is None:
        raise RuntimeError(
            "Frozen V8.2f operator has not been initialised"
        )

    # Retrieve identical original inputs
    observed, seed = adapters._page_loader(
        dataset_id,
        page,
    )

    # Run the incumbent adapter
    adapter_result = adapters.incumbent_adapter(
        challenger_rows
    )

    # Establish the actual frozen run_page interface
    signature = str(
        inspect.signature(operator.run_page)
    )

    return {
        "dataset_id": dataset_id,
        "page": page,
        "image_shape": list(observed.shape),
        "run_page_signature": signature,
        "adapter_print_pixels": int(
            adapter_result.incumbent_print.sum()
        ),
        "adapter_coordinates": len(adapter_result),
    }