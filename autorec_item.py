import torch
import Rdata
import matrix
from torch import nn
from d2l import torch as d2l

class AutoRec_Item(nn.Module):
    def __init__(self, num_hidden, num_users, dropout=0.05):
        super(AutoRec_Item, self).__init__()

        self.encoder = nn.Linear(num_users, num_hidden, bias=True)
        self.sigmoid = nn.Sigmoid()
        self.decoder = nn.Linear(num_hidden, num_users, bias=True)
        self.dropout = nn.Dropout(dropout)

    def forward(self, input):
        pred = self.decoder(self.dropout(self.sigmoid(self.encoder(input))))

        if self.training:
            return pred * torch.sign(input)
        else:
            return pred

class AutoRec_User(nn.Module):
    def __init__(self, num_hidden, num_items, dropout=0.05):
        super(AutoRec_User, self).__init__()

        self.encoder = nn.Linear(num_items, num_hidden, bias=True)
        self.sigmoid = nn.Sigmoid()
        self.decoder = nn.Linear(num_hidden, num_items, bias=True)
        self.dropout = nn.Dropout(dropout)

    def forward(self, input):
        pred = self.decoder(self.dropout(self.sigmoid(self.encoder(input))))

        if self.training:
            return pred * torch.sign(input)
        else:
            return pred

def evaluator(net, inter_matrix, test_data, device):
    net.eval()  
    scores = []
    
    with torch.no_grad(): 
        for feat in inter_matrix:
            feat = feat.to(device)
            scores.append(net(feat).cpu())
            
    recons = torch.cat(scores, dim=0)
    test_data_tensor = torch.tensor(test_data, dtype=torch.float32)
    
    mask = torch.sign(test_data_tensor)
    rmse = torch.sqrt(torch.sum(torch.square(test_data_tensor - mask * recons))
                   / torch.sum(mask))
    return float(rmse)

devices = d2l.try_all_gpus()

df, num_users, num_items = Rdata.read_data_ml100k()
train_data, test_data = Rdata.split_data_ml100k(df, num_users, num_items)
_, _, _, train_inter_mat = Rdata.load_data_ml100k(train_data, num_users, num_items)
_, _, _, test_inter_mat = Rdata.load_data_ml100k(test_data, num_users, num_items)

train_inter_mat_tensor = torch.tensor(train_inter_mat, dtype=torch.float32)

train_iter = torch.utils.data.DataLoader( 
    train_inter_mat_tensor, shuffle=True, # type: ignore
    batch_size=256, drop_last=False, 
    num_workers=d2l.get_dataloader_workers()
)
test_iter = torch.utils.data.DataLoader(
    train_inter_mat_tensor, shuffle=False, # type: ignore
    batch_size=1024, drop_last=False, 
    num_workers=d2l.get_dataloader_workers()
)

net = AutoRec_Item(500, num_users)
def init_weights(m):
    if type(m) == nn.Linear:
        nn.init.normal_(m.weight, std=0.01)
        if m.bias is not None:
            nn.init.zeros_(m.bias)

net.apply(init_weights)
net.to(devices[0])
lr, num_epochs, wd = 0.002, 25, 1e-5

loss = nn.MSELoss(reduction='none')
optimizer = torch.optim.Adam(net.parameters(), lr=lr, weight_decay=wd)

matrix.train_recsys_rating(net, train_iter, test_iter, loss, optimizer, num_epochs,
                        devices[0], evaluator, inter_mat=test_inter_mat)
