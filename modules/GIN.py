import torch
import torch.nn as nn
import torch.nn.functional as F
from dgl.nn.pytorch.glob import SumPooling, AvgPooling, MaxPooling
from dgl import function as fn
from dgl.utils import expand_as_pair
import dgl.sparse as dglsp
import dgl


# 自定义节点更新特征的方式，这里是mlp+bn+relu，实际是对应原文公式4.1第一项
class ApplyNodeFunc(nn.Module):
    """Update the node feature hv with MLP, BN and ReLU."""

    def __init__(self, mlp):
        super(ApplyNodeFunc, self).__init__()
        self.mlp = mlp
        self.bn = nn.BatchNorm1d(self.mlp.output_dim)

    def forward(self, h):
        h = self.mlp(h)
        h = self.bn(h)
        h = F.relu(h)
        return h


class MLP(nn.Module):
    """MLP with linear output"""

    # num_layers:共有多少层
    # input_dim：输入维度
    # hidden_dim：隐藏层维度，所有隐藏层维度都一样
    # hidden_dim：输出维度
    def __init__(self, num_layers, input_dim, hidden_dim, output_dim):
        """MLP layers construction
        Paramters
        ---------
        num_layers: int
            The number of linear layers
        input_dim: int
            The dimensionality of input features
        hidden_dim: int
            The dimensionality of hidden units at ALL layers
        output_dim: int
            The number of classes for prediction
        """
        super(MLP, self).__init__()
        self.linear_or_not = True  # default is linear model这个时候只有一层MLP
        self.num_layers = num_layers
        self.output_dim = output_dim

        # 层数合法性判断
        if num_layers < 1:
            raise ValueError("number of layers should be positive!")
        elif num_layers == 1:  # 只有一层则按线性变换来玩，输入就是输出
            # Linear model
            self.linear = nn.Linear(input_dim, output_dim)
        else:  # 有多层则按下面代码处理
            # Multi-layer model
            self.linear_or_not = False
            self.linears = torch.nn.ModuleList()
            self.batch_norms = torch.nn.ModuleList()

            self.linears.append(nn.Linear(input_dim, hidden_dim))  # 第一层比较特殊，输入维度到隐藏层维度
            for layer in range(num_layers - 2):  # 中间隐藏层可以循环来玩，隐藏层维度到隐藏层维度
                self.linears.append(nn.Linear(hidden_dim, hidden_dim))
            self.linears.append(nn.Linear(hidden_dim, output_dim))  # 最后一层，隐藏层维度到输出维度

            for layer in range(num_layers - 1):  # 除了最后一层都加BN
                self.batch_norms.append(nn.BatchNorm1d((hidden_dim)))

    def forward(self, x):  # 前向传播
        if self.linear_or_not:  # 只有单层MLP
            # If linear model
            return self.linear(x)
        else:  # 多层MLP
            # If MLP
            h = x
            for i in range(self.num_layers - 1):  # 除最后一层外都加一个relu
                h = F.relu(self.batch_norms[i](self.linears[i](h)))
            return self.linears[-1](h)  # 最后一层用线性变换把维度转到输出维度


class GINConv(nn.Module):
    r"""Graph Isomorphism Network layer from `How Powerful are Graph
    Neural Networks? <https://arxiv.org/pdf/1810.00826.pdf>`__

    .. math::
        h_i^{(l+1)} = f_\Theta \left((1 + \epsilon) h_i^{l} +
        \mathrm{aggregate}\left(\left\{h_j^{l}, j\in\mathcal{N}(i)
        \right\}\right)\right)

    If a weight tensor on each edge is provided, the weighted graph convolution is defined as:

    .. math::
        h_i^{(l+1)} = f_\Theta \left((1 + \epsilon) h_i^{l} +
        \mathrm{aggregate}\left(\left\{e_{ji} h_j^{l}, j\in\mathcal{N}(i)
        \right\}\right)\right)

    where :math:`e_{ji}` is the weight on the edge from node :math:`j` to node :math:`i`.
    Please make sure that `e_{ji}` is broadcastable with `h_j^{l}`.

    Parameters
    ----------
    apply_func : callable activation function/layer or None
        If not None, apply this function to the updated node feature,
        the :math:`f_\Theta` in the formula, default: None.
    aggregator_type : str
        Aggregator type to use (``sum``, ``max`` or ``mean``), default: 'sum'.
    init_eps : float, optional
        Initial :math:`\epsilon` value, default: ``0``.
    learn_eps : bool, optional
        If True, :math:`\epsilon` will be a learnable parameter. Default: ``False``.
    activation : callable activation function/layer or None, optional
        If not None, applies an activation function to the updated node features.
        Default: ``None``.

    Examples
    --------
    tensor([[-0.4821,  0.0207, -0.7665,  0.5721, -0.4682, -0.2134, -0.5236,  1.2855,
            0.8843, -0.8764],
            [-0.4821,  0.0207, -0.7665,  0.5721, -0.4682, -0.2134, -0.5236,  1.2855,
            0.8843, -0.8764],
            [-0.4821,  0.0207, -0.7665,  0.5721, -0.4682, -0.2134, -0.5236,  1.2855,
            0.8843, -0.8764],
            [-0.4821,  0.0207, -0.7665,  0.5721, -0.4682, -0.2134, -0.5236,  1.2855,
            0.8843, -0.8764],
            [-0.4821,  0.0207, -0.7665,  0.5721, -0.4682, -0.2134, -0.5236,  1.2855,
            0.8843, -0.8764],
            [-0.1804,  0.0758, -0.5159,  0.3569, -0.1408, -0.1395, -0.2387,  0.7773,
            0.5266, -0.4465]], grad_fn=<AddmmBackward>)

    tensor([[5.0118, 0.0000, 0.0000, 3.9091, 1.3371, 0.0000, 0.0000, 0.0000, 0.0000,
             0.0000],
            [5.0118, 0.0000, 0.0000, 3.9091, 1.3371, 0.0000, 0.0000, 0.0000, 0.0000,
             0.0000],
            [5.0118, 0.0000, 0.0000, 3.9091, 1.3371, 0.0000, 0.0000, 0.0000, 0.0000,
             0.0000],
            [5.0118, 0.0000, 0.0000, 3.9091, 1.3371, 0.0000, 0.0000, 0.0000, 0.0000,
             0.0000],
            [5.0118, 0.0000, 0.0000, 3.9091, 1.3371, 0.0000, 0.0000, 0.0000, 0.0000,
             0.0000],
            [2.5011, 0.0000, 0.0089, 2.0541, 0.8262, 0.0000, 0.0000, 0.1371, 0.0000,
             0.0000]], grad_fn=<ReluBackward0>)
    """
    def __init__(self,
                 apply_func=None,
                 aggregator_type='sum',
                 init_eps=0,
                 learn_eps=False,
                 activation=None):
        super(GINConv, self).__init__()
        self.apply_func = apply_func
        self._aggregator_type = aggregator_type
        self.activation = activation
        if aggregator_type not in ('sum', 'max', 'mean'):
            raise KeyError(
                'Aggregator type {} not recognized.'.format(aggregator_type))
        # to specify whether eps is trainable or not.
        if learn_eps:
            self.eps = torch.nn.Parameter(torch.FloatTensor([init_eps]))
        else:
            self.register_buffer('eps', torch.FloatTensor([init_eps]))

    def forward(self, graph, feat, edge_weight=None):
        r"""

        Description
        -----------
        Compute Graph Isomorphism Network layer.

        Parameters
        ----------
        graph : DGLGraph
            The graph.
        feat : torch.Tensor or pair of torch.Tensor
            If a torch.Tensor is given, the input feature of shape :math:`(N, D_{in})` where
            :math:`D_{in}` is size of input feature, :math:`N` is the number of nodes.
            If a pair of torch.Tensor is given, the pair must contain two tensors of shape
            :math:`(N_{in}, D_{in})` and :math:`(N_{out}, D_{in})`.
            If ``apply_func`` is not None, :math:`D_{in}` should
            fit the input dimensionality requirement of ``apply_func``.
        edge_weight : torch.Tensor, optional
            Optional tensor on the edge. If given, the convolution will weight
            with regard to the message.

        Returns
        -------
        torch.Tensor
            The output feature of shape :math:`(N, D_{out})` where
            :math:`D_{out}` is the output dimensionality of ``apply_func``.
            If ``apply_func`` is None, :math:`D_{out}` should be the same
            as input dimensionality.
        """
        _reducer = getattr(fn, self._aggregator_type)
        with graph.local_scope():
            aggregate_fn = fn.copy_src('h', 'm')
            if edge_weight is not None:
                assert edge_weight.shape[0] == graph.number_of_edges()
                graph.edata['_edge_weight'] = edge_weight
                aggregate_fn = fn.u_mul_e('h', '_edge_weight', 'm')

            feat_src, feat_dst = expand_as_pair(feat, graph)
            graph.srcdata['h'] = feat_src
            graph.update_all(aggregate_fn, _reducer('m', 'neigh'))
            rst = (1 + self.eps) * feat_dst + graph.dstdata['neigh']
            if self.apply_func is not None:
                rst = self.apply_func(rst)
            # activation
            if self.activation is not None:
                rst = self.activation(rst)
            return rst


class GIN(nn.Module):
    """GIN model初始化"""

    def __init__(self, input_dim, output_dim, hidden_dim=1024, num_layers=1, num_mlp_layers=1,
                 final_dropout=0.2, learn_eps=0.1, graph_pooling_type='mean',
                 neighbor_pooling_type='sum', mlp_encoder=False, nhead=3):
        """model parameters setting
        Paramters
        ---------
        num_layers: int这个是GIN的层数
            The number of linear layers in the neural network
        num_mlp_layers: intMLP的层数
            The number of linear layers in mlps
        input_dim: int
            The dimensionality of input features
        hidden_dim: int
            The dimensionality of hidden units at ALL layers
        output_dim: int
            The number of classes for prediction
        final_dropout: float最后一层的抓爆率
            dropout ratio on the final linear layer
        learn_eps: boolean在学习epsilon参数时是否区分节点本身和邻居节点
            If True, learn epsilon to distinguish center nodes from neighbors
            If False, aggregate neighbors and center nodes altogether.
        neighbor_pooling_type: str邻居汇聚方式，原文公式4.1的后半部分
            how to aggregate neighbors (sum, mean, or max)
        graph_pooling_type: str全图汇聚方式，和上面的邻居汇聚方式可以不一样
            how to aggregate entire nodes in a graph (sum, mean or max)
        """
        super(GIN, self).__init__()
        self.num_layers = num_layers
        self.learn_eps = learn_eps

        # List of MLPs
        self.ginlayers = torch.nn.ModuleList()
        self.batch_norms = torch.nn.ModuleList()
        self.mlp_encoder = mlp_encoder

        for layer in range(self.num_layers - 1):  # GIN有几层，除了最后一层每层都定义一个MLP（num_mlp_layers层）来进行COMBINE
            if layer == 0:  # 第一层GIN，注意输入维度，
                if self.mlp_encoder:
                    mlp = MLP(num_mlp_layers, input_dim, hidden_dim, hidden_dim)
                else:
                    mlp = MyTransformer(input_dim, nhead, num_mlp_layers, hidden_dim)
            else:
                if self.mlp_encoder:
                    mlp = MLP(num_mlp_layers, hidden_dim, hidden_dim, hidden_dim)
                else:
                    mlp = MyTransformer(hidden_dim, nhead, num_mlp_layers, hidden_dim)

            # 更新特征的方式是ApplyNodeFunc，邻居汇聚方式为neighbor_pooling_type
            self.ginlayers.append(
                GINConv(ApplyNodeFunc(mlp), neighbor_pooling_type, 0, self.learn_eps))
            self.batch_norms.append(nn.BatchNorm1d(hidden_dim))

        # Linear function for graph poolings of output of each layer
        # which maps the output of different layers into a prediction score
        self.linears_prediction = torch.nn.ModuleList()

        # 以下代码是将每一层点的表征保存下来，然后作为最后的图的表征计算
        for layer in range(num_layers):
            if layer == 0:
                self.linears_prediction.append(
                    nn.Linear(input_dim, output_dim))
            else:
                self.linears_prediction.append(
                    nn.Linear(hidden_dim, output_dim))

        self.drop = nn.Dropout(final_dropout)

        # 图表征消息汇聚的方式
        if graph_pooling_type == 'sum':
            self.pool = SumPooling()
        elif graph_pooling_type == 'mean':
            self.pool = AvgPooling()
        elif graph_pooling_type == 'max':
            self.pool = MaxPooling()
        else:
            raise NotImplementedError

    def forward(self, h, g, sparse):  # 前向传播
        new_g = dgl.graph((g._indices()[0], g._indices()[1]))
        new_g.edata['_edge_weight'] = g._values()
        g = new_g
        # list of hidden representation at each layer (including input)
        hidden_rep = [h]

        for i in range(self.num_layers - 1):  # 根据GIN层数做循环
            h = self.ginlayers[i](g, h)  # 做原文公式4.1的操作
            h = self.batch_norms[i](h)  # 接BN
            h = F.PReLU(h)  # 接RELU
            hidden_rep.append(h)  # 保存每一层的输出，作为最后图表征的计算

        out_layer = 0
        for i, h in enumerate(hidden_rep):
            out_layer += self.drop(self.linears_prediction[i](h))
            # out_layer += self.linears_prediction[i](h)

        out_layer = out_layer / len(hidden_rep)     # mean out

        return out_layer

import torch
import torch.nn as nn
from torch.nn import Transformer
import numpy as np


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