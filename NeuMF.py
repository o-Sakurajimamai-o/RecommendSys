import Rdata
import torch
import random
import numpy as np
from torch import nn
from d2l import torch as d2l
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

class NeuMF(nn.Module):
    def __init__(self, num_factors, num_users, num_items, num_hiddens, **kwargs):
        super(NeuMF, self).__init__(**kwargs)
        self.P = nn.Embedding(num_users, num_factors)
        self.Q = nn.Embedding(num_items, num_factors)

        self.V = nn.Embedding(num_items, num_factors)
        self.U = nn.Embedding(num_users, num_factors)

        blks = []
        features = num_factors * 2
        for num_hidden in num_hiddens:
            blks.append(nn.Linear(features, num_hidden, bias=True))
            blks.append(nn.ReLU())
            features = num_hidden
        
        self.mlp = nn.Sequential(*blks)

        self.output = nn.Linear(features + num_factors, 1, bias=False)
        
    def forward(self, user_id, item_id):
        p_mf = self.P(user_id)
        q_mf = self.Q(item_id)
        mf = p_mf * q_mf

        p_mlp = self.U(user_id)
        q_mlp = self.V(item_id)
        mlp = self.mlp(torch.cat([p_mlp, q_mlp], dim=1))

        # 注意：这里输出 logits (不加 Sigmoid)，Sigmoid 留在 BPRLoss 中计算以保证数值稳定
        return self.output(torch.cat([mf, mlp], dim=1)).squeeze()

class BPRLoss(nn.Module):
    def __init__(self, **kwargs):
        super(BPRLoss, self).__init__(**kwargs)
    
    def forward(self, positive, negative):
        dis = positive - negative
        loss = -F.logsigmoid(dis)
        return loss.mean()
    
class HingeLossbRec(nn.Module):
    def __init__(self, margin=1.0):
        super(HingeLossbRec, self).__init__()
        self.margin = margin

    def forward(self, positive, negative, margin=None):
        if margin is None:
            margin = self.margin
        # 计算 hinge loss: max(0, negative - positive + margin)
        loss = torch.mean(torch.clamp(negative - positive + margin, min=0))
        return loss

class PRDataset(Dataset):
    def __init__(self, users, items, candidates, num_items):
        self.users = users
        self.items = items
        self.cand = candidates
        self.all = set([i for i in range(num_items)])

    def __len__(self):
        return len(self.users)
    
    def __getitem__(self, idx):
        neg_items = list(self.all - set(self.cand[int(self.users[idx])]))
        indices = random.randint(0, len(neg_items) - 1)

        return self.users[idx], self.items[idx], neg_items[indices]
    
def hit_and_auc(rankedlist, test_matrix, k):
    hits_k = [(idx, val) for idx, val in enumerate(rankedlist[:k])
              if val in set(test_matrix)]
    hits_all = [(idx, val) for idx, val in enumerate(rankedlist)
                if val in set(test_matrix)]
    
    max_len = len(rankedlist) - 1
    auc = 1.0 * (max_len - hits_all[0][0]) / max_len if len(hits_all) > 0 else 0

    return len(hits_k), auc

def evaluate_ranking(net, test_input, seq, candidates, num_users, num_items, device):
    net.eval()
    ranked_list, ranked_items, hit_rate, auc = {}, {}, [], []
    all_items = set([i for i in range(num_items)])

    with torch.no_grad():
        for u in range(num_users):
            neg_items = list(all_items - set(candidates[int(u)]))
            item_ids = neg_items + []
            user_ids = [u] * len(neg_items)

            u_tensor = torch.tensor(user_ids, dtype=torch.long, device=device)
            i_tensor = torch.tensor(item_ids, dtype=torch.long, device=device)

            if seq is not None:
                user_seq = torch.tensor(seq[u], dtype=torch.long, device=device).unsqueeze(0).repeat(len(neg_items), 1)
                scores = net(u_tensor, user_seq, i_tensor).cpu().numpy().tolist()
            else:
                scores = net(u_tensor, i_tensor).cpu().numpy().tolist()
                
            item_scores = list(zip(item_ids, scores))
            ranked_list[u] = sorted(item_scores, key=lambda t: t[1], reverse=True)
            ranked_items[u] = [r[0] for r in ranked_list[u]]
            
            temp = hit_and_auc(ranked_items[u], test_input[u], 50)
            hit_rate.append(temp[0])
            auc.append(temp[1])
            
    return np.mean(np.array(hit_rate)), np.mean(np.array(auc))


def train_ranking(net, train_iter, test_iter, loss_fn, optimizer, test_seq_iter,
                  num_users, num_items, num_epochs, device, evaluator,
                  candidates, eval_step=1):
    timer = d2l.Timer()
    animator = d2l.Animator(xlabel='epoch', xlim=[1, num_epochs], ylim=[0, 1],
                            legend=['test hit rate', 'test AUC'])
    net.to(device)
    
    for epoch in range(num_epochs):
        metric = d2l.Accumulator(3)
        net.train()
        
        for i, values in enumerate(train_iter):
            timer.start()
            users, pos_items, neg_items = [v.to(device) for v in values]
            
            optimizer.zero_grad()
            # 分别对正负样本进行前向传播
            p_pos = net(users, pos_items)
            p_neg = net(users, neg_items)
            
            # 计算 BPR 损失
            l = loss_fn(p_pos, p_neg)
            l.backward()
            optimizer.step()
            
            # 记录指标
            metric.add(l.item() * users.shape[0], users.shape[0], users.numel())
            timer.stop()

        train_l = metric[0] / metric[1]
        print(f'Epoch {epoch + 1:02d}: Train Loss {train_l:.3f}')

        if (epoch + 1) % eval_step == 0:
            hit_rate, auc = evaluator(net, test_iter, test_seq_iter,
                                      candidates, num_users, num_items, device)
            animator.add(epoch + 1, (hit_rate, auc))
            
    print(f'train loss {metric[0] / metric[1]:.3f}, '
          f'test hit rate {float(hit_rate):.3f}, test AUC {float(auc):.3f}')
    print(f'{metric[2] * num_epochs / timer.sum():.1f} examples/sec '
          f'on {str(device)}')
    d2l.plt.show()
    
if __name__ == '__main__':
    batch_size = 1024
    df, num_users, num_items = Rdata.read_data_ml100k()
    train_data, test_data = Rdata.split_data_ml100k(df, num_users, num_items, 'seq-aware')
    
    users_train, items_train, ratings_train, candidates = Rdata.load_data_ml100k(
        train_data, num_users, num_items, feedback="implicit")
    users_test, items_test, ratings_test, test_iter = Rdata.load_data_ml100k(
        test_data, num_users, num_items, feedback="implicit")
    
    train_dataset = PRDataset(users_train, items_train, candidates, num_items)
    train_iter = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, 
                            num_workers=0)

    devices = d2l.try_all_gpus()
    device = devices[0] if devices else torch.device('cpu')
    
    net = NeuMF(10, num_users, num_items, num_hiddens=[10, 10, 10])
    
    # 权重初始化
    def init_weights(m):
        if type(m) == nn.Embedding:
            nn.init.normal_(m.weight, std=0.01)
        elif type(m) == nn.Linear:
            nn.init.normal_(m.weight, std=0.01)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
    net.apply(init_weights)

    lr, num_epochs, wd = 0.01, 15, 1e-5
    optimizer = torch.optim.Adam(net.parameters(), lr=lr, weight_decay=wd)
    # loss_fn = BPRLoss()
    loss_fn = HingeLossbRec()
    
    train_ranking(net, train_iter, test_iter, loss_fn, optimizer, None, num_users,
                  num_items, num_epochs, device, evaluate_ranking, candidates)