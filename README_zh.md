# Network Estimation（中文说明）

`netens`：**可复现的随机网络集合（ensemble），用于网络理论结果的模拟与检验。**

网络理论论文常用模拟来支撑命题：“闭式解在 240 个随机网络上与暴力解一致”“两种靶向标准在 20% 的网络上不一致”“溢出效应趋于零时 key player 位于最短路上”。`netens` 让这类证据可复现、可核查：

- 集合是一个**定义**（图族、条件化、角色放置、参数、N、种子），图、角色、参数使用**相互独立的随机子流**，每个实例有**指纹**，结果文件保存 **manifest**，后续脚本可以证明自己用的是同一批网络；
- 每个闭式中心性都有一个**暴力求解的对照版本**；
- 定理检验把不匹配**归类为精确平局**，启发式规则**随机打破平局**，近似指标给出**可认证的 argmax**；
- 比例报告 **Wilson 区间**，不同处理在同一批图上用**精确 McNemar 检验**比较，每个核心数字都配**可断点续跑的敏感性网格**。

## 模块

| 模块 | 内容 |
|---|---|
| `graphs` | ER（连通、固定平均度）、优先连接、小世界、随机分块、两部门、核心–边缘、随机层级、随机几何、随机正则；星形、环、线、完全图、杠铃、网格；描述统计 |
| `roles` | 放置两类源节点：随机、重合、按社区 / 核心 / 层级深度、相距最远 |
| `ensemble` | `Ensemble`（子流、指纹、manifest、`describe`）、配对设计 `paired`、`union` |
| `centrality` | Katz–Bonacich、中介指标 `(Sa)_i (Sb)_i`、特征向量、度、接近度、Brandes 介数、key player，以及对应的暴力版本 |
| `checks` | 恒等式最大相对误差、带平局识别的定理检验、随机打破平局、认证 argmax、不一致率、价值占比 |
| `stats` | Wilson 区间、bootstrap 区间、精确 McNemar 检验 |
| `limits` | 弱溢出极限（`lam^d` × 最短路计数）与强溢出极限（Perron 向量），检验收敛速度 |
| `sensitivity` | 围绕基准的单因素敏感性网格，可续跑 |
| `io` | JSON 输出（numpy 类型、元数据）、命令行分节 |

## 运行

```
bash examples/run_all.sh     # 全部示例约 15 秒
pytest -q
```

## 文档

- [`docs/ensemble_design.md`](docs/ensemble_design.md)：集合的设计与报告原则
- [`docs/replication_checklist.md`](docs/replication_checklist.md)：理论论文中模拟证据的检查清单
- [`replication_template/`](replication_template/)：replication package 的 README 与脚本模板
