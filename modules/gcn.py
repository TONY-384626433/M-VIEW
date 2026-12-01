import torch
import torch.nn as nn
from torch.nn import Transformer
import numpy as np


##############################################
# 这个模块是图神经网络层，我们这个模型是训练GCN层，
# 然后把数据通过GCN层得到嵌入表示，再用线性模型进行分类
# 对应论文里的f()#
##############################################

class GCNLayer(nn.Module):

    def __init__(self, in_ft, out_ft, act='prelu', bias=True, mlp_encoder=False, nhead=1, nlayers=1):
        '''因为GCNLayer继承了nn.Module，要想在forward中调用该类的所有方法，
        必须要找到这些方法，因此要super(GCNLayer)来找到上一级'''
        super(GCNLayer, self).__init__()
        self.mlp_encoder = mlp_encoder
        if self.mlp_encoder:
            self.fc = nn.Linear(in_ft, out_ft, bias=False)  ## 输入和输出，默认不使用偏置
        else:
            self.fc = MyTransformer(in_ft, nhead, nlayers, out_ft)

        self.act = nn.PReLU() if act == 'prelu' else nn.ReLU()  ##激活函数

        if bias:
            self.bias = nn.Parameter(torch.FloatTensor(out_ft))
            self.bias.data.fill_(0.0)  ##用0来初始化参数
        else:
            self.register_parameter('bias', None)

        for m in self.modules():
            self.weights_init(m)

    def weights_init(self, m):
        if isinstance(m, nn.Linear):  ##判断m是否为nn.Linear类型
            torch.nn.init.xavier_uniform_(m.weight.data)
            if m.bias is not None:
                m.bias.data.fill_(0.0)

    def forward(self, seq, adj, sparse=False):
        '''seq:属性
            adj:邻接矩阵
        '''
        if self.mlp_encoder:
            seq_fts = self.fc(seq)  ##先把seq转换为另一种维度的向量
        else:
            seq_fts = self.fc(seq, adj)
        if sparse:
            out = torch.unsqueeze(torch.spmm(adj, torch.squeeze(seq_fts, 0)), 0)
            '''torch.unsqueeze将矩阵相乘的结果升维'''
        else:
            out = torch.bmm(adj, seq_fts)
        if self.bias is not None:
            out += self.bias
        return self.act(out)


class MyTransformer(nn.Module):
    def __init__(self, d_model, nhead, num_layers, dim_feedforward):
        super(MyTransformer, self).__init__()
        self.fc1 = nn.Linear(d_model+2, int(d_model/600)*nhead)
        self.transformer = Transformer(int(d_model/600)*nhead, nhead, 1, 1, dim_feedforward)
        self.fc = nn.Linear(int(d_model/600)*nhead, dim_feedforward)
        self.PE = None

    def forward(self, x, adj):
        if self.PE == None:
            # print(111)
            self.PE = self.built_pe(adj.to_dense().cpu().numpy())
        # self.PE = x
        # print(x.device)
        # self.PE = self.PE.to(x.device)
        # print(self.PE.device)
        x = self.fc1(torch.cat([x, self.PE], 1)).unsqueeze(0)
        # x = self.fc1(x).unsqueeze(0)
        x = self.transformer(x,x).squeeze(0)
        x = self.fc(x)
        return x

    def floyd_warshall(self, adj_matrix):
        n = len(adj_matrix)
        dist_matrix = np.array(adj_matrix, dtype=float)
        for k in range(n):
            for i in range(n):
                for j in range(n):
                    dist_matrix[i][j] = min(dist_matrix[i][j], dist_matrix[i][k] + dist_matrix[k][j])
        # print(dist_matrix.shape)
        return dist_matrix

    def degree(self, adj_matrix):
        return np.sum(adj_matrix, axis=1)

    def pagerank(self, adj_matrix, alpha=0.85, tol=1e-6, max_iter=100):
        n = len(adj_matrix)
        M = np.zeros((n, n))
        for i in range(n):
            row_sum = np.sum(adj_matrix[i])
            if row_sum != 0:
                M[:, i] = adj_matrix[i] / row_sum
        M = alpha * M + (1 - alpha) / n
        v = np.ones(n) / n
        for _ in range(max_iter):
            v_new = np.dot(M, v)
            if np.linalg.norm(v_new - v) < tol:
                break
            v = v_new
        # print(v.shape)
        return v

    def built_pe(self, adj_matrix):
        # 计算两两最短路径
        # dist_matrix = self.floyd_warshall(adj_matrix)     # 太慢了！！！

        # 计算度数
        degrees = self.degree(adj_matrix)

        # 计算PageRank值
        pageranks = self.pagerank(adj_matrix)

        # 拼接结果
        # result = np.column_stack((dist_matrix, degrees, pageranks))
        result = np.column_stack((degrees, pageranks))

        result = torch.tensor(result).float().cuda()

        return result