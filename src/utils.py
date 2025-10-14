import numpy as np
from tensorboardX import SummaryWriter
import torch
import os

class Recorder():
    def __init__(self, id, log=True):
        self.log = log
        self.dir = f"./cache_eval/{id}"
        if self.log:
            os.makedirs(self.dir, exist_ok=True)
            self.f = open(os.path.join(self.dir, "log.txt"), "w", encoding="utf-8")
            self.writer = SummaryWriter(os.path.join(self.dir, "log"), flush_secs=60)

    def write_config(self, args, models, name):
        if self.log:
            with open(os.path.join(self.dir, "config.txt"), "w", encoding="utf-8") as f:
                print(name, file=f)
                print(args, file=f)
                for x in models:
                    print(x, file=f)
        print(args)

    def print(self, x=None):
        if x is not None:
            print(x)
        else:
            print()
        if self.log:
            if x is not None:
                print(x, file=self.f)
            else:
                print(file=self.f)

    def plot(self, tag, values, step):
        if self.log:
            self.writer.add_scalars(tag, values, step)

    def __del__(self):
        if self.log:
            self.f.close()
            self.writer.close()

    def save(self, model, name):
        if self.log:
            torch.save(model.state_dict(), os.path.join(self.dir, name))

def generate_vocabs(datasets):
    event_type_set = set()
    role_type_set = set()

    for dataset in datasets:
        if hasattr(dataset, "event_type_set"):
            event_type_set.update(dataset.event_type_set)
        if hasattr(dataset, "role_type_set"):
            role_type_set.update(dataset.role_type_set)

    event_type_itos = sorted(event_type_set)
    role_type_itos = sorted(role_type_set)

    event_type_stoi = {k: i for i, k in enumerate(event_type_itos)}
    role_type_stoi = {k: i for i, k in enumerate(role_type_itos)}

    return {
        'event_type_itos': event_type_itos,
        'event_type_stoi': event_type_stoi,
        'role_type_itos': role_type_itos,
        'role_type_stoi': role_type_stoi,
    }
