import torch.nn as nn

class TeacherModel(nn.Module):
    def __init__(self):
        super(TeacherModel, self).__init__()
        self.name : str = None
        
    def forward(self):

        raise NotImplementedError