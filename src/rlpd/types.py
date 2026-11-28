from typing import Any, Dict, Union

import numpy as np
import torch

# A (possibly nested) dictionary of arrays/tensors, as returned by datasets and
# replay buffers.
DataType = Union[np.ndarray, torch.Tensor, Dict[str, "DataType"]]
DatasetDict = Dict[str, DataType]

PRNGKey = Any
Params = Dict[str, torch.Tensor]

__all__ = ["DataType", "DatasetDict", "PRNGKey", "Params"]
