# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from typing import Any, Dict, Optional
from torch.utils.data import Dataset


class ClassDatasetWrapper(Dataset):
    """
    A wrapper dataset that adds a class label to each sample from the underlying dataset.
    
    This is useful for MoLoRA training where each dataset represents a different class,
    and you want to assign a consistent class label to all samples from that dataset.
    
    Args:
        dataset (Dataset): The underlying dataset to wrap
        class_label (int): The class label to assign to all samples from this dataset
        
    Example:
        >>> base_dataset = alpaca_cleaned_dataset(tokenizer)
        >>> class_dataset = ClassLabelDatasetWrapper(base_dataset, class_label=0)
        >>> sample = class_dataset[0]
        >>> print(sample)  # {'tokens': [...], 'labels': [...], 'class': 0}
    """
    
    def __init__(self, dataset: Dataset, class_label: int):
        self.dataset = dataset
        self.class_label = class_label
        
    def __len__(self) -> int:
        return len(self.dataset)
        
    def __getitem__(self, index: int) -> Dict[str, Any]:
        sample = self.dataset[index]
        # Add class label to the sample
        sample['class'] = self.class_label
        return sample