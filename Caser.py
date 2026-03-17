import NeuMF
import torch
import Rdata
import random
import numpy as np
from torch import nn
from d2l import torch as d2l
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

class Caser(nn.Module):
    def __init__(self, num_factors, num_user, num_items, L=5, 
                 d=16, d_=4, dropout=0.05, **kwargs):
        super(Caser, self).__init__(**kwargs)

        self.P = nn.Embedding(num_user, num_factors)
        self.Q = nn.Embedding(num_items, num_factors)
        self.d, self.d_ = d, d_

        self.conv_v = nn.Conv2d(1, d_, kernel_size=(L, 1))
        h_size = [i + 1 for i in range(L)]
        self.conv_h = nn.ModuleList()
        self.max_pool = nn.ModuleList()

        for h in h_size:
            self.conv_h.append(nn.Conv2d(1, d, kernel_size=(h, num_factors)))
            self.max_pool.append(nn.MaxPool1d(L - h + 1))
        
        # size 疑问，不应该是 d x 1 吗？水平卷积输出应该是 b，d，L-h+1，1
        self.fc1_h = d * len(h_size)
        self.fc1_v = d_ * num_factors
        fc_in_features = self.fc1_h + self.fc1_v

        self.fc = nn.Sequential(
            nn.Linear(fc_in_features, num_factors),
            nn.ReLU()
        )

        self.Q_ = nn.Embedding(num_items, num_factors * 2)
        self.b = nn.Embedding(num_items, 1)
        self.dropout = nn.Dropout(dropout)

    def forward(self, user_id, seq, item_id):
        item = self.Q(seq).unsqueeze(1)
        user = self.P(user_id)
        out_v, out_hs = None, []

        if self.d_:
            # conv_v 输出形状: [B, d_prime, 1, num_factors]
            out_v = self.conv_v(item)
            # 展平: [B, d_prime * num_factors]
            out_v = out_v.view(out_v.size(0), -1)
        
        if self.d:
            for conv, maxp in zip(self.conv_h, self.max_pool):
                # conv(item_embs) 输出形状: [B, d, L-h+1, 1]
                # squeeze(3) 去掉最后的 1 维，变成 [B, d, L-h+1] 以适配 1D Pool
                conv_out = F.relu(conv(item)).squeeze(3)
                # t 形状: [B, d, 1]
                t = maxp(conv_out)
                # squeeze(2) 去掉池化后的 1 维，变成 [B, d]
                pool_out = t.squeeze(2)
                out_hs.append(pool_out)
            # 将多个尺寸卷积核的结果在特征维度拼接: [B, d * len(h_sizes)]
            out_h = torch.cat(out_hs, dim=1)

        out = torch.cat([out_v, out_h], dim=1) # type: ignore
        z = self.fc(self.dropout(out))

        # x 形状: [B, 2 * num_factors]
        x = torch.cat([z, user], dim=1)
        # q_prime_i 形状: [B, 2 * num_factors]
        q_prime_i = self.Q_(item_id).squeeze(1) if item_id.dim() > 1 else self.Q_(item_id)
        b = self.b(item_id).squeeze()
        
        # 内积打分 + 偏置
        res = (x * q_prime_i).sum(dim=1) + b
        return res
        



class SeqDataset(Dataset):
    def __init__(self, user_ids, item_ids, L, num_users, num_items, candidates):
        user_ids = np.array(user_ids)
        item_ids = np.array(item_ids)
        
        sort_idx = np.argsort(user_ids)
        u_ids = user_ids[sort_idx]
        i_ids = item_ids[sort_idx]
        
        temp = {}
        self.cand = candidates
        self.all_items = set(range(num_items))
        
        for i, uid in enumerate(u_ids):
            temp.setdefault(uid, []).append(i)
        
        self.ns = sum([len(indices) - L if len(indices) >= L + 1 else 1 
                       for indices in temp.values()])
        
        self.seq_items = np.zeros((self.ns, L), dtype=np.int64)
        self.seq_users = np.zeros(self.ns, dtype=np.int64)
        self.seq_tgt = np.zeros((self.ns, 1), dtype=np.int64)
        
        self.test_seq = np.zeros((num_users, L), dtype=np.int64)
        
        idx_starts = np.array([indices[0] for indices in temp.values()])
        unique_uids = np.array(list(temp.keys()))
        
        _uid = None
        for i, (uid, i_seq) in enumerate(self._seq(unique_uids, i_ids, idx_starts, L + 1)):
            if uid != _uid:
                self.test_seq[uid][:] = i_seq[-L:]
                _uid = uid
            self.seq_tgt[i][:] = i_seq[-1:]
            self.seq_items[i][:] = i_seq[:L]
            self.seq_users[i] = uid

    def _win(self, tensor, window_size, step_size=1):
        if len(tensor) - window_size >= 0:
            for i in range(len(tensor), 0, -step_size):
                if i - window_size >= 0:
                    yield tensor[i - window_size:i]
                else:
                    break
        else:
            yield tensor

    def _seq(self, u_ids, i_ids, idx, max_len):
        for i in range(len(idx)):
            stop_idx = None if i >= len(idx) - 1 else int(idx[i + 1])
            for s in self._win(i_ids[int(idx[i]):stop_idx], max_len):
                yield (int(u_ids[i]), s)

    def __len__(self):
        return self.ns

    def __getitem__(self, idx):
        # 动态负采样
        user = int(self.seq_users[idx])
        neg = list(self.all_items - set(self.cand.get(user, [])))
        # 防御性编程：万一该用户交互了所有物品（极其罕见）
        if not neg:
            neg_item = 0 
        else:
            neg_item = random.choice(neg)
            
        return (torch.tensor(self.seq_users[idx], dtype=torch.long),
                torch.tensor(self.seq_items[idx], dtype=torch.long),
                torch.tensor(self.seq_tgt[idx].squeeze(), dtype=torch.long),
                torch.tensor(neg_item, dtype=torch.long))

def train_ranking(net, train_iter, test_iter, loss, optimizer, test_seq_iter,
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
            users, seqs, pos_items, neg_items = [v.to(device) for v in values]

            optimizer.zero_grad()

            p_pos = net(users, seqs, pos_items)
            p_neg = net(users, seqs, neg_items)

            l = loss(p_pos, p_neg)
            l.backward()
            optimizer.step()

            metric.add(l.item() * users.shape[0], users.shape[0], users.numel())
            timer.stop()
            
        train_l = metric[0] / metric[1]
        print(f'Epoch {epoch + 1:02d}: Train Loss {train_l:.3f}')

        if (epoch + 1) % eval_step == 0:
            hit_rate, auc = evaluator(net, test_iter, test_seq_iter,
                                      candidates, num_users, num_items, device)
            animator.add(epoch + 1, (hit_rate, auc))
            
    print(f'train loss {train_l:.3f}, test hit rate {float(hit_rate):.3f}, test AUC {float(auc):.3f}')
    print(f'{metric[2] * num_epochs / timer.sum():.1f} examples/sec on {str(device)}')
    d2l.plt.show()


if __name__ == '__main__':
    TARGET_NUM, L, batch_size = 1, 5, 4096
    
    df, num_users, num_items = Rdata.read_data_ml100k()
    train_data, test_data = Rdata.split_data_ml100k(df, num_users, num_items, 'seq-aware')
    
    users_train, items_train, ratings_train, candidates = Rdata.load_data_ml100k(
        train_data, num_users, num_items, feedback="implicit")
    users_test, items_test, ratings_test, test_iter = Rdata.load_data_ml100k(
        test_data, num_users, num_items, feedback="implicit")
        
    train_seq_data = SeqDataset(users_train, items_train, L, num_users, num_items, candidates)
    
    train_iter = DataLoader(train_seq_data, batch_size=batch_size, shuffle=True, 
                            num_workers=0, drop_last=True)
                            
    test_seq_iter = train_seq_data.test_seq

    devices = d2l.try_all_gpus()
    device = devices[0] if devices else torch.device('cpu')
    
    net = Caser(10, num_users, num_items, L)
    
    # 权重初始化
    def init_weights(m):
        if type(m) == nn.Embedding:
            nn.init.normal_(m.weight, std=0.01)
        elif type(m) == nn.Linear or type(m) == nn.Conv2d:
            nn.init.normal_(m.weight, std=0.01)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
    net.apply(init_weights)

    lr, num_epochs, wd = 0.04, 15, 1e-5
    optimizer = torch.optim.Adam(net.parameters(), lr=lr, weight_decay=wd)
    loss_fn = NeuMF.BPRLoss()
    
    # 注：Caser 训练速度较慢，请耐心等待或调小 num_epochs 进行测试
    train_ranking(net, train_iter, test_iter, loss_fn, optimizer, test_seq_iter, 
                  num_users, num_items, num_epochs, device, NeuMF.evaluate_ranking, candidates, eval_step=1)
