import numpy as np
import torch
from torch.utils.data import DataLoader, WeightedRandomSampler
from torch.utils.data.dataloader import default_collate

from constants.h2o_constants import h2o_obj_name
from constants.grab_constants import grab_obj_name
from lib.utils.file import read_pkl
from lib.datasets.h2o import (
    SequenceH2O, ContactH2O, MotionH2O
)
from lib.datasets.grab import (
    SequenceGRAB, ContactGRAB, MotionGRAB
)
from lib.datasets.arctic import (
    SequenceARCTIC, ContactARCTIC, MotionARCTIC
)

DIST_MAPS = ("ldist_map", "rdist_map")

def collate_sparse_dist_map(items):
    """default_collate, with the sparse distance maps joined into one (row, flat index, value) list per batch."""
    maps = {k: [item.pop(k) for item in items] for k in DIST_MAPS}
    batch = default_collate(items)
    for k, entries in maps.items():
        batch[k] = (
            torch.from_numpy(np.repeat(np.arange(len(entries)), [len(idx) for idx, _ in entries])), 
            torch.from_numpy(np.concatenate([idx for idx, _ in entries])), 
            torch.from_numpy(np.concatenate([value for _, value in entries])), 
        )
    return batch

class DistMapLoader:
    """DataLoader whose hand-object distance maps ([B, T, 1024, 21], almost all zeros, 1.6 GB per batch of 64)
    travel as their nonzero entries and are filled in on the GPU. Opt-in: dataset.sparse_dist_map=True.
    Batches are identical to the dense loader's."""
    def __init__(self, dataloader, max_nframes):
        self.dataloader = dataloader
        self.max_nframes = max_nframes

    def __len__(self):
        return len(self.dataloader)

    def __iter__(self):
        for batch in self.dataloader:
            bs = len(batch["text"])
            for k in DIST_MAPS:
                row, idx, value = (x.cuda() for x in batch[k])
                dense = torch.zeros((bs, self.max_nframes*1024*21), device="cuda")
                dense[row, idx] = value
                batch[k] = dense.view(bs, self.max_nframes, 1024, 21)
            yield batch

def get_dataset(dataset_name, dataset_config, test=False):
    assert dataset_name in [
        "Sequenceh2o", "Contacth2o", "Motionh2o", 
        "Sequencegrab", "Contactgrab", "Motiongrab", 
        "Sequencearctic", "Contactarctic", "Motionarctic", 
    ]
    if dataset_name == "Sequenceh2o":
        dataset = SequenceH2O(**dataset_config)
    elif dataset_name == "Contacth2o":
        dataset = ContactH2O(obj_name=h2o_obj_name, **dataset_config)
    elif dataset_name == "Motionh2o":
        dataset = MotionH2O(obj_name=h2o_obj_name, **dataset_config)
        
    elif dataset_name == "Sequencegrab":
        dataset = SequenceGRAB(**dataset_config)
    elif dataset_name == "Contactgrab":
        dataset = ContactGRAB(obj_name=grab_obj_name, **dataset_config)
    elif dataset_name == "Motiongrab":
        dataset = MotionGRAB(obj_name=grab_obj_name, **dataset_config)
    
    elif dataset_name == "Sequencearctic":
        dataset = SequenceARCTIC(**dataset_config)
    elif dataset_name == "Contactarctic":
        dataset = ContactARCTIC(**dataset_config)
    elif dataset_name == "Motionarctic":
        dataset = MotionARCTIC(**dataset_config)
    return dataset

def get_dataloader(dataset_name, config, data_config, test=False):
    dataset = get_dataset(
        dataset_name, 
        data_config, 
        test, 
    )
    sparse = "Motion" in dataset_name and data_config.get("sparse_dist_map", False)
    collate_fn = collate_sparse_dist_map if sparse else None
    if config.balance_weights and not test:
        if "Action" in dataset_name:
            balance_weights_path = data_config.action_balance_weights_path
        else:
            balance_weights_path = data_config.balance_weights_path
        print(f"Balance weights: {balance_weights_path}")
        balance_weights = read_pkl(balance_weights_path)
        sampler = WeightedRandomSampler(torch.FloatTensor(balance_weights), len(dataset))
        dataloader = DataLoader(
            dataset, 
            batch_size=config.batch_size, 
            sampler=sampler,
            num_workers=config.num_workers,
            drop_last=config.drop_last, 
            collate_fn=collate_fn, 
        )
    else:
        dataloader = DataLoader(
            dataset, 
            batch_size=config.batch_size, 
            shuffle=False,
            num_workers=config.num_workers,
            collate_fn=collate_fn, 
        )
    if sparse:
        dataloader = DistMapLoader(dataloader, data_config.max_nframes)
    return dataloader