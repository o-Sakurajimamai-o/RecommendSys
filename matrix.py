import math
import Rdata
import torch
import torch.nn as nn
from d2l import torch as d2l

class MF(nn.Module):
    def __init__(self, num_factors, num_users, num_items, **kwargs):
        super(MF, self).__init__(**kwargs)
    
        self.P = nn.Embedding(num_users, num_factors)
        self.Q = nn.Embedding(num_items, num_factors)

        self.u_bias = nn.Embedding(num_users, 1)
        self.i_bias = nn.Embedding(num_items, 1)

    def forward(self, user_id, item_id):
        P_u = self.P(user_id)
        Q_i = self.Q(item_id)
        b_u = self.u_bias(user_id)
        b_i = self.i_bias(item_id)

        outputs = (P_u * Q_i).sum(axis=1) + b_u.squeeze() + b_u.squeeze()
        return outputs.flatten()
    
def evaluator(net, test_iter, device):
    """计算测试集上的 RMSE (均方根误差)"""
    net.eval() 
    metric = d2l.Accumulator(2) 
    with torch.no_grad():
        for users, items, ratings in test_iter:
            users = users.to(device)
            items = items.to(device)
            ratings = ratings.to(device)
            
            preds = net(users, items)
            mse_sum = torch.sum((preds - ratings) ** 2)
            metric.add(mse_sum, ratings.numel())

    return math.sqrt(metric[0] / metric[1])

def train_recsys_rating(net, train_iter, test_iter, loss, optimizer, num_epochs,
                        device=d2l.try_all_gpus(), evaluator=None, **kwargs):
    timer = d2l.Timer()
    animator = d2l.Animator(xlabel='epoch', xlim=[1, num_epochs], 
                            legend=['train loss', 'test RMSE'])
    
    net.to(device)
    for epoch in range(num_epochs):
        metric = d2l.Accumulator(3)
        
        net.train()
        for i, values in enumerate(train_iter):
            timer.start()
            optimizer.zero_grad()

            values = values if isinstance(values, list) else [values]
            input_data = [v.to(device) for v in values]
            train_feat = input_data[:-1] if len(values) > 1 else input_data
            train_label = input_data[-1]

            # users, items, ratings = [v.to(device) for v in values]
            # preds = net(users, items)
            # l = loss(preds, ratings)

            preds = net(*train_feat)

            ls_none = loss(preds, train_label) 
            batch_size = values[0].shape[0]

            l_backward = ls_none.sum() / batch_size
            l_backward.backward()
            optimizer.step()

            metric.add(ls_none.mean().item(), 1, values[0].shape[0])
            timer.stop()

        if len(kwargs) > 0:
            test_rmse = evaluator(net, test_iter, kwargs['inter_mat'], device) #type: ignore
        else:
            test_rmse = evaluator(net, test_iter, device) #type: ignore

        train_l = metric[0] / metric[1]
        animator.add(epoch + 1, (train_l, test_rmse))

        print(f'Epoch {epoch + 1:02d}: Train Loss {train_l:.3f}, Test RMSE {test_rmse:.3f}')

    d2l.plt.show()

    print(f'train loss {metric[0] / metric[1]:.3f}, '
          f'test RMSE {test_rmse:.3f}')
    print(f'{metric[2] * num_epochs / timer.sum():.1f} examples/sec '
          f'on {str(device)}')


if __name__ == '__main__':
    device = d2l.try_gpu()
    num_users, num_items, train_iter, test_iter = Rdata.split_and_load_ml100k(test_ratio=0.1, batch_size=512)

    net = MF(30, num_users, num_items)

    def init_weight(m):
        if type(m) == nn.Embedding:
            nn.init.normal_(m.weight, std=0.01)

    net.apply(init_weight)

    lr, num_epochs, wd = 0.002, 20, 1e-5

    optimizer = torch.optim.Adam(net.parameters(), lr=lr, weight_decay=wd)
    loss = nn.MSELoss(reduction='none')

    train_recsys_rating(net, train_iter, test_iter, loss, optimizer, num_epochs, device, evaluator)

    net.eval()
    scores = net(torch.tensor([20], dtype=torch.long, device=device),
                 torch.tensor([30], dtype=torch.long, device=device))
    print(scores)