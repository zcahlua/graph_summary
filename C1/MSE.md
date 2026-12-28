# 同一张图上，平均平方损失为什么可以看不到分工收益

**论文可用的结论。** 对固定线性聚合、独立同分布的节点私有输入、所有节点相同的可选编码器类和普通总体平方误差，允许逐节点编码比完全共享一条规则所能改善的最优风险为零。若把目标换成逐输入逐坐标的最坏相对误差，相同 MSE 下的不同分配可以落在 1% 门槛两侧。这里同时改变了平均方式和误差度量，不能据此断言只有最坏误差才能诱导分工。

## 1　正文或附录可用的短命题

Let the rows of $X$ be i.i.d. with finite second moments. Fix $M$ and a public assignment $t$. Sender $v$ transmits $Z_v=e_{t(v)}(X_v)$ once. For ordinary squared loss and an unrestricted measurable decoder,
$$
\inf_D \mathbb E\|D(Z)-MX\|_F^2
=\sum_v \|M_{:v}\|_2^2
\,\mathbb E\|X_v-\mathbb E[X_v\mid Z_v]\|_2^2.
$$
Indeed, independence gives $\mathbb E[X_v\mid Z]=\mathbb E[X_v\mid Z_v]$. The conditional mean minimizes squared error, and the local residuals are independent and centered. If every sender can choose from the same class of encoders and there are no joint constraints, a common encoder approaches the same infimum as independent encoders.

**量词。** 对固定可测局部编码器，等式左侧能由条件均值解码达到。若局部最优值未必取得，上述比较用下确界。令 $d_*=\inf_e\mathbb E\|X_1-\mathbb E[X_1\mid e(X_1)]\|^2$，则共享和逐节点两边的最优风险均为 $\|M\|_F^2d_*$。下界逐项成立，任取逼近 $d_*$ 的同一编码器给出反向不等式。该推论也适用于一个共同的有限码本容量上限。若允许任意精度实数上的任意可测编码，维数本身可能不形成有意义的限制。该结论不要求所有训练得到的读出器都相同，也不假设神经网络实现了条件均值。

## 2　这次训练分布需要另外处理

候选 Sample 批次的 32 张图逐元素均匀采样，其余 32 张图逐元素取独立端点。随机抽一张图时，整张图共享一个分布指示 $S$，节点无条件不独立。例如某个节点出现严格内部值就表明全图来自连续分量。不能直接套用第 1 节的 i.i.d. 证明。

若给定 $S$ 后独立，设 $D_S^*=\mathbb E[Y\mid Z,S]$，$D^*=\mathbb E[Y\mid Z]$。则
$$
\mathbb E\|Y-D^*\|_F^2
=\mathbb E\|Y-D_S^*\|_F^2+\mathbb E\|D_S^*-D^*\|_F^2 .
$$
第一项可按 $S$ 分解，第二项一般不能丢掉。即使分量已知，也应对同一编码器优化各分量风险的加权和，不能默认编码器可以随分量改变。对本次仿射协议，更简单的办法是直接用二阶矩。

## 3　本次仿射模型的精确对照

令 $X=1.02+.02U$。每个节点的标准化向量均值为零、协方差为 $(2/3)I$，跨点协方差为零。设 $R_k=D_k E_k$、$E_k$ 有三行，$b_t$ 把各角色的重建偏置逐点排列。这里的 MSE 按 105 个标量平均。直接展开可得
$$
\mathrm{MSE}
=\frac{.02^2}{105}\left[
\frac23\sum_v \|M_{:v}\|_2^2\|R_{t(v)}-I\|_F^2
+\|M b_t\|_F^2\right].
$$
任一秩至多 3 的 $R$ 至少有两个正交单位核向量，在其上 $I-R$ 保持长度，故 $\|R-I\|_F^2\ge2$。秩三正交投影和零偏置同时取等。结论适用于任意固定硬分配，并且上轮提议的正交初始化一开始就达到了这个总体最小值。有限批梯度仍会波动，非零偏置也会造成跨点耦合。

[精确复算](verify_mse.py)用有理数得到 $\|M_3\|_F^2=1222393/165888$。所有下列方案的每标量最优仿射 MSE 都是 $1222393/32659200000\approx3.742875\times10^{-5}$。

| $Y_3$ 固定分配 | 中点填补下的全域最大相对误差 | 1% |
|---|---:|---|
| 原五环头 | $1/100$ | 达到 |
| 端点交换 | $1/60$ | 未达到 |
| 只改一片叶子 | $7/600$ | 未达到 |
| 完全共享 | $1/50$ | 未达到 |

取角色 $k$ 省略 $\{2k,2k+1\}\pmod5$，填 1.02。缺失质量为 $\alpha$ 时绝对误差至多 $.02\alpha$，真值至少为 1，在全低输入同时取等。这些值是**指定投影与填补规则**的精确最坏误差。比较证明相同最优 MSE 下，统一保证可以截然不同。下游重新优化后的最小宽度另由 [S 核验](checks/structure.json) 与稿件 J.5 判据给出。

三个常数分别服务于三个目的。1.02 对应零标准化偏置和总体 MSE 对照，$103/101$ 对应原稿的相对误差上界，1.0198 对应本次复核中最小化标准化绝对超差的投影。三者都不作为可学习 A3 的答案标签。

[复算输出](checks/mse.json) · 五维协议与假设（原稿资料）
