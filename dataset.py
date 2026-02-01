import os
import numpy as np
from torch.utils.data import Dataset


class LDataset(Dataset):
    def __init__(self, anno, preload=False, sample_ratio=1, file_size=500,
                 transform_data=None, transform_source=None, transform_label=None):
        if not os.path.exists(anno):
            print(f'Annotation file {anno} does not exists')
        self.preload = preload
        self.sample_ratio = sample_ratio
        self.file_size = file_size
        self.transform_data = transform_data
        self.transform_source = transform_source
        self.transform_label = transform_label
        with open(anno, 'r') as f:
            self.batches = f.readlines()
        if preload:
            self.data_list, self.source_list, self.label_list = [], [], []
            for batch in self.batches:
                if batch == '\n':
                    break
                data, source, label = self.load_every(batch)
                self.data_list.append(data)
                self.source_list.append(source)
                self.label_list.append(label)

    # Load from one line
    def load_every(self, batch):
        batch = batch.split('\t')
        data_path = batch[0]
        data = np.load(data_path)[:, :, ::self.sample_ratio, :]
        data = data.astype('float32')

        source_path = batch[1]
        source = np.load(source_path)
        source = source.astype('float32')

        label_path = batch[2][:-1]
        label = np.load(label_path)
        label = label.astype('float32')

        return data, source, label

    def __getitem__(self, idx):
        batch_idx, sample_idx = idx // self.file_size, idx % self.file_size
        if self.preload:
            data = self.data_list[batch_idx][sample_idx]
            source = self.source_list[batch_idx][sample_idx]
            label = self.label_list[batch_idx][sample_idx]
        else:
            data, source, label = self.load_every(self.batches[batch_idx])
            data = data[sample_idx]
            source = source[sample_idx]
            label = label[sample_idx]
        if self.transform_data:
            data = self.transform_data(data)
        if self.transform_source:
            source = self.transform_source(source)
        if self.transform_label and label is not None:
            label = self.transform_label(label)
        return data, source, label if label is not None else np.array([])

    def __len__(self):
        return len(self.batches) * self.file_size

class FLDataset(Dataset):
    def __init__(self, anno, preload=False, sample_ratio=1, file_size=500,
                 transform_data=None, transform_frequency=None, transform_location=None, transform_label=None, data_url=''):
        if not os.path.exists(anno):
            print(f'Annotation file {anno} does not exists')
        self.preload = preload
        self.sample_ratio = sample_ratio
        self.file_size = file_size
        self.transform_data = transform_data
        self.transform_frequency = transform_frequency
        self.transform_location = transform_location
        self.transform_label = transform_label
        self.data_url = data_url
        with open(anno, 'r') as f:
            self.batches = f.readlines()
        if preload:
            self.data_list, self.frequency_list, self.location_list, self.label_list = [], [], [], []
            for batch in self.batches:
                if batch == '\n':
                    break
                data, frequency, location, label = self.load_every(batch)
                self.data_list.append(data)
                self.frequency_list.append(frequency)
                self.location_list.append(location)
                self.label_list.append(label)

    # Load from one line
    def load_every(self, batch):
        batch = batch.split('\t')
        data_path = batch[0]
        data = np.load(os.path.join(self.data_url, data_path))[:, :, ::self.sample_ratio, :]
        data = data.astype('float32')

        frequency_path = batch[1]
        frequency = np.load(os.path.join(self.data_url, frequency_path))
        frequency.astype('float32')

        location_path = batch[2]
        location = np.load(os.path.join(self.data_url, location_path))
        location = location.astype('float32')

        label_path = batch[3][:-1]
        label = np.load(os.path.join(self.data_url, label_path))
        label = label.astype('float32')

        return data, frequency, location, label

    def __getitem__(self, idx):
        batch_idx, sample_idx = idx // self.file_size, idx % self.file_size
        if self.preload:
            data = self.data_list[batch_idx][sample_idx]
            frequency = self.frequency_list[batch_idx][sample_idx]
            location = self.location_list[batch_idx][sample_idx]
            label = self.label_list[batch_idx][sample_idx]
        else:
            data, frequency, location, label = self.load_every(self.batches[batch_idx])
            data = data[sample_idx]
            frequency = frequency[sample_idx]
            location = location[sample_idx]
            label = label[sample_idx]
        if self.transform_data:
            data = self.transform_data(data)
        if self.transform_frequency:
            frequency = self.transform_frequency(frequency)
        if self.transform_location:
            location = self.transform_location(location)
        if self.transform_label and label is not None:
            label = self.transform_label(label)
        return data, frequency, location, label if label is not None else np.array([])

    def __len__(self):
        return len(self.batches) * self.file_size

