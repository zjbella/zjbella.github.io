---
layout: post
mathjax: true
title: 强化学习笔记：策略梯度、Actor-Critic 与蒸馏
categories: [Solution]
description: 强化学习算法与策略蒸馏学习笔记
keywords: 强化学习, PPO, SAC, DDPG, TD3, RMA
---

# RL learning

### 基于策略的方法（策略梯度REINFORCE,actor\-critic）

![image\.png]({{ '/images/2026-12-01/' | relative_url }}image%208.png)

策略梯度算法主要沿着  梯度方向迭代更新策略参数 。但是这种算法有一个明显的缺点：当策略网络是深度模型时，沿着策略梯度更新参数，很有可能由于步长太长，策略突然显著变差，进而影响训练效果。

针对以上问题，我们考虑在更新时找到一块**信任区域**（trust region）

- 参数化智能体的策略，并设计衡量策略好坏的目标函数 $$J(\theta) = E_{\pi_\theta}(\Sigma \gamma^t r(s_t,a_t))$$，通过梯度上升的方法来最大化这个目标函数，使得策略最优，这里的价值函数 $$r(s_t,a_t)$$可以由环境直接给出，也可以通过网络计算（ critic网络）

- 定义优势函数 $$A^{\pi_{\theta}}(s_t,a_t) = r(s_t,a_t)+\gamma V^{\pi_\theta}(s_{t+1})-V^{\pi_\theta}(s_t)$$ ，只要给出s\_t,a\_t就可以计算相对于 $$\pi_\theta$$的优势函数,而s\_t,a\_t的分布给出可以通过 $$\pi_{\theta '}$$得到，这样就可以计算新策略相对于旧策略的优势

- 延伸：优势函数可以改为广义优势函数GAE

- TRPO

    - 对于新策略做优势函数的期望，为了计算简便，做以下两点近似

        1. 状态分布概率（按照策略时间步t达到状态S的概率）沿用旧策略的状态分布概率,，通过KL散度约束新策略与旧策略偏离较少，该近似是合理的

        2. 动作分布概率（按照策略在状态S下采用的动作a）使用重要性采样 $${\frac{\pi_{\theta'}(a|s)}{\pi_\theta(a|s)}} A^{\pi_\theta}(s,a)$$

    kkt条件直接求解： $$\theta_{k+1}=\theta_k + \sqrt{\frac{2 \delta}{g^T H^{-1} g}} H^{-1}g$$ \(其中delta是KL散度的给定上界，g,H分别为目标函数 $$J(\theta)$$的梯度 和 KL  散度的二阶导数矩阵Hessel 矩阵\),共轭梯度法解决Hessek矩阵的巨大导致的问题，具体来说利用共轭梯度法计算x=H^\{\-1\} g ，在共轭梯度法计算x过程中，任何形如Ha的计算，我们不需要计算H而是直接利用 Ha=先点乘再计算梯度（即H的 \\grad 计算可以外移），得到x之后，\\theta 的更新公式可以完全消去H,利用g,x可以计算得到 \\theta' 

    事实上，由拉格朗日乘数法 求解 max G^T \(\\theta ' \- \\theta\) when 1/2\(\\theta ' \- \\theta\)^T H（\\theta ' \- \\theta） 可以得到 $$x'=\theta_{k+1}-\theta_k=\frac{1}{\alpha} H^{-1}g$$ , 其中alpha需要由KL散度确定， $$1/ {\alpha} = \sqrt{\frac{2 \delta}{g^T H^{-1} g}}$$ 

- PPO

    - 约束优化问题的求解过于复杂

        - 方法1：ppo\-惩罚 将 KL 散度的限制放进了目标函数中

        ![image\.png]({{ '/images/2026-12-01/' | relative_url }}image%209.png)

        - 方法2：ppo\-截断 

        ![image\.png]({{ '/images/2026-12-01/' | relative_url }}image%205.png)

            

    - PPO 可以对同一批 rollout 数据进行多个 epoch 的训练，是因为它通过概率比衡量当前策略与采样策略的偏离程度，策略可以在同一批由旧策略产生的数据上进行有限次梯度更新，每一次如果还有更新余地就继续update同时避免策略偏离采样策略过远，提高样本利用率。需要注意，PPO 仍属于 **on\-policy** 方法，这批 rollout 通常只使用有限个 epoch，更新完成后重新与环境交互采集数据。

- DDPG

    ![image\.png]({{ '/images/2026-12-01/' | relative_url }}image%202.png)

    **确定性策略梯度定理**（给出了Actor的更新公式）

    ![image\.png]({{ '/images/2026-12-01/' | relative_url }}image%206.png)

    ![image\.png]({{ '/images/2026-12-01/' | relative_url }}image%203.png)

    因此，**引入Target Network**延迟更新的“慢网络”\.

- SAC

    使用一个 Actor 表示策略函数，解决连续空间下求解策略函数 

    off\-policy的方法，区别于Q\-learning,DQN等off\-policy方法,通过估计值函数（基于值函数的方法）达到off policy的效果,而SAC是Actor\-Critic架构\.与DDPG相比较，**将熵直接加入了优化目标** $$H_{\pi}(X)=E_{x~p}[-log p(x)]=E_{a_t~\pi}[-\alpha log_{\pi}(a_t)]$$

    ![image\.png]({{ '/images/2026-12-01/' | relative_url }}image%2011.png)

    在 SAC 算法中，如何**选择熵正则项的系数**非常重要。在不同的状态下需要不同大小的熵：在最优动作不确定的某个状态下，熵的取值应该大一点；而在某个最优动作比较确定的状态下，熵的取值可以小一点。得到系数alpha的损失函数，约束熵的均值约为H0\. 

    ![image\.png]({{ '/images/2026-12-01/' | relative_url }}image%204.png)

- td3

    确定性动作策略， 相比较DDPG,为了解决Q值过高估计，引入双Q网络，取两者中较小的Q值作为目标，避免max操作高估自举，actor相比较critic延迟更新，使得critic得到的Q值梯度（用于更新actor）更加可靠。目标策略平滑:在计算目标动作 a′ 时，手动加入裁剪后的高斯噪声

- 对比ppo 与 sac

    - ppo是通过目标函数调整概率密度函数分布\(a \-\> Q \-\> A \-\> Loss的调用链路,因为PPO 只需要A的数值（作为固定的权重系数），不需要对 a 求导\),sac是确定性策略直接基于目标函数调整动作\.由于ppo的动作是从概率中采样,与Q无直接关系\(采样操作 `sample()` 不可导\),所以无法求导

    在PPO中，动作 a 是从分布中采样出来的,采样的动作 a是离散的随机变量，它和策略参数 θ之间不存在确定的函数关系,自然a不参与θ的梯度计算,PPO的梯度只通过概率密度传递, 这里的 a 是固定的（来自采样），不依赖 θ:   \-\> REINFORCE梯度

    ![image\.png]({{ '/images/2026-12-01/' | relative_url }}image%207.png)

    SAC的策略通常使用重参数化,随机性来源是外部的噪声 ϵ（固定种子后不变\),动作 a 现在是 *θ* 的确定性函数,用Deterministic Policy Gradient: 

    ![image\.png]({{ '/images/2026-12-01/' | relative_url }}image%2010.png)

    ![image\.png]({{ '/images/2026-12-01/' | relative_url }}image.png)

    ![image\.png]({{ '/images/2026-12-01/' | relative_url }}image%201.png)

### 蒸馏（Distillation）

- 对于RMA这篇工作而言, 适应模块学习的是如何从历史观测中得到未知obs的编码信息\.即obs如friction是teacher 特权观测, latent z\(t\) = \\nu \(priv obs\) 则适应模块 学习\\phi , s\.t\. \\phi\(h\_\{t\-T:t\},a\_\{t\-T:t\-1\}\) = \\nu \(priv obs\) = z\_\(t\) , 由此定义的蒸馏损失 = \[\\nu\(priv obs\) \- \\phi\(\.\.\.\)\] ^ 2

- 基础策略和蒸馏的适应模块是否能够同时训练？

    - 两者可以同时训练,学生同时受到两个信号

        - 教师：“像我一点” lamda\*L\_BC\(distill\)

        - 环境：“奖励高一点”\(L\_ppo\)

    - RMA

        第一阶段：利用环境的特权信息（摩擦、负载、地形高度），通过强化学习训练基础策略和特权编码器。此阶段不使用适应模块，真实环境参数直接提供给基础策略。

        第二阶段：通过监督学习训练适应模块，使其从机器人近期历史中预测环境外参向量。此阶段基础策略保持固定。

    - A\-RMA

        第三阶段：强化学习微调。训练适应模块后冻结其参数，再对基础策略进行一轮强化学习微调。此阶段策略不再接收模拟器提供的准确真值 $$z_t$$，而是接收冻结的适应模块 $$ϕ$$ 产生的估计值。



### 策略梯度与基于价值的方法更新价值函数的方式相同吗？

两类方法都可以使用时序差分（TD）或回报回归来学习价值函数，因此更新公式可能相似；区别主要在于价值函数的用途，以及策略如何更新。

**时序差分学习（TD）与动态规划（DP）**

**TD 学习（沿一条路径走）：** 亲自走一步，只看到眼前发生的一个结果，也就是一个采样得到的下一状态 $$s'$$，然后立即更新刚才那个状态的价值。可以把它想象成走一步摸一下：用实际采样到的转移，逐渐近似真实的期望。单次更新使用具体样本，而不是枚举所有可能结果。

**DP（把周围看一遍）：** 假设拥有环境模型，可以查看所有可能的下一状态以及相应概率，并计算加权平均，也就是期望。这是全宽度更新：把可能的分支都考虑进去。

**DP 需要模型：** 要计算所有分支，必须知道环境的转移概率和奖励。在复杂环境中，枚举所有可能性可能计算量很大。

**TD 不需要模型：** 不必事先知道转移概率，而是通过反复采样实际经验，逐渐逼近相应的期望。

---

## 1. 基于价值的方法（例如 DQN、SARSA）

**目标：** 学习价值函数，再从价值函数导出策略。

- **$$V(s)$$ 的更新：** 可以根据贝尔曼方程进行自举：

$$V(s)\leftarrow V(s)+\alpha[r+\gamma V(s')-V(s)].$$

这是时序差分学习：向一个通过自举构造的目标进行更新。具体算法也可能直接学习 $$Q$$，而不是 $$V$$。

- **$$A(s,a)$$ 的更新：** 通常由价值函数计算，而不是直接学习：

$$A(s,a)=Q(s,a)-V(s).$$

在 dueling DQN 中，$$A(s,a)$$ 可以由单独的网络分支输出，但这个分支仍然通过 $$Q$$ 的 TD 误差训练，而不是通过策略梯度训练。

- **策略：** 通常是隐式的，例如根据 $$Q$$ 使用 $$\epsilon$$-greedy 策略，不使用策略梯度。

---

## 2. 策略梯度方法（例如 REINFORCE、A2C、PPO）

**目标：** 直接优化策略 $$\pi_\theta(a|s)$$，对期望回报进行梯度上升。

- **$$V(s)$$ 的更新：** 在 Actor-Critic 中，价值函数作为 critic，可用于降低方差。它可以通过 TD 目标或蒙特卡洛回报进行回归，形式与基于价值的方法类似：

$$V_w(s)\leftarrow V_w(s)+\alpha[\hat R_t-V_w(s)].$$

其用途不同：在 PPO 等方法中，它作为基线辅助策略更新，而不是直接定义策略。REINFORCE 本身也可以不使用 critic。

- **$$A(s,a)$$ 的更新：** 通常计算优势估计，而不是作为独立函数学习：

$$A(s,a)\approx r+\gamma V(s')-V(s)\qquad\text{（TD 优势估计）},$$

或者

$$A(s,a)\approx G_t-V(s)\qquad\text{（蒙特卡洛优势估计）}.$$

然后使用优势更新策略：

$$\theta\leftarrow\theta+\alpha A(s,a)\nabla_\theta\log\pi_\theta(a|s).$$

**关键点：** 在策略梯度方法中，$$A(s,a)$$ 通常是用于为策略梯度加权的计算量，而不是主要优化对象。

---

## 对比总结

| | 基于价值的方法 | 策略梯度方法 |
|---|---|---|
| **主要目标** | 贝尔曼误差或 TD 误差 | 期望回报，即策略表现 |
| **$$V(s)$$ 的作用** | 价值函数是主要学习对象之一 | 基线或 critic，用于辅助策略更新 |
| **$$V(s)$$ 的更新** | TD 自举 | TD 或蒙特卡洛回归，形式相似但用途不同 |
| **$$A(s,a)$$ 的作用** | 可以由 $$Q$$ 和 $$V$$ 推导 | 优势估计为策略梯度加权 |
| **$$A(s,a)$$ 的更新** | 可通过 $$Q$$ 学习间接得到 | 通常计算得到，而非直接学习 |
| **策略** | 隐式，例如贪心策略 | 显式，通过梯度更新 |

---

## 一个重要的细节

两类方法更新 $$V(s)$$ 的公式在数学形式上可能相似，因为都经常使用 TD 学习；区别在于如何使用价值函数：

- 在基于价值的方法中，$$V$$ 或 $$Q$$ 用于导出策略。
- 在 PPO 等策略梯度方法中，$$V$$ 作为基线或 critic 辅助策略更新。

因此，$$V$$ 的更新方程可以相似，但价值函数的作用、优势的使用方式以及策略的更新方式不同。在 DDPG、SAC 等 Actor-Critic 方法中，critic 还会提供动作价值梯度，不仅仅充当基线。

## 图片中的文字与公式

以下内容按主题与上文对应，保留图片中的公式、表格和解释，便于检索和阅读。

### 策略梯度与重参数化

对于有限步数的环境，REINFORCE 算法中的策略梯度写作：

$$\nabla_\theta J(\theta)=\mathbb E_{\pi_\theta}\left[\sum_{t=0}^T\left(\sum_{t'=t}^T\gamma^{t'-t}r_{t'}\right)\nabla_\theta\log\pi_\theta(a_t\mid s_t)\right].$$

按目标的折扣约定，外层也可能需要相应的折扣权重。使用优势函数后，策略梯度可近似写为：

$$\nabla_\theta J\approx\mathbb E[\nabla_\theta\log\pi_\theta(a\mid s)\cdot A(s,a)].$$

对于通过可微动作函数优化价值的方式，其梯度路径可以写为：

$$\nabla_\theta J\approx\mathbb E[\nabla_a Q(s,a)\cdot\nabla_\theta f_\theta(s)].$$

| 对比维度 | 策略概率的梯度 | 通过动作的梯度 |
| :--- | :--- | :--- |
| 梯度传播路径 | $$L\rightarrow\log\pi_\theta\rightarrow\theta$$ | $$J\rightarrow Q\rightarrow a\rightarrow f_\phi\rightarrow\phi$$ |
| 优化的本质 | 改变概率分布的形状 | 直接移动动作向量的位置 |
| 是否可处理离散动作 | 可以 | 通常不可以，因为需要 $$Q$$ 对 $$a$$ 的导数 |

重参数化可以将随机动作表示为参数和外部噪声的函数：

$$a=f_\theta(\epsilon,s)=\mu_\theta(s)+\sigma_\theta(s)\odot\epsilon,\qquad\epsilon\sim\mathcal N(0,I).$$

### PPO 的两个目标

KL 惩罚形式：

$$\arg\max_\theta\mathbb E_{s\sim\nu^{\pi_{\theta_k}}}\mathbb E_{a\sim\pi_{\theta_k}(\cdot\mid s)}\left[\frac{\pi_\theta(a\mid s)}{\pi_{\theta_k}(a\mid s)}A^{\pi_{\theta_k}}(s,a)-\beta D_{KL}[\pi_{\theta_k}(\cdot\mid s),\pi_\theta(\cdot\mid s)]\right].$$

截断形式：

$$\arg\max_\theta\mathbb E_{s\sim\nu^{\pi_{\theta_k}}}\mathbb E_{a\sim\pi_{\theta_k}(\cdot\mid s)}\left[\min\left(\frac{\pi_\theta(a\mid s)}{\pi_{\theta_k}(a\mid s)}A^{\pi_{\theta_k}}(s,a),\operatorname{clip}\left(\frac{\pi_\theta(a\mid s)}{\pi_{\theta_k}(a\mid s)},1-\epsilon,1+\epsilon\right)A^{\pi_{\theta_k}}(s,a)\right)\right].$$

### DDPG：确定性策略梯度与网络分工

$$\nabla_\theta J(\pi_\theta)=\mathbb E_{s\sim\nu^{\pi_\beta}}\left[\nabla_\theta\mu_\theta(s)\nabla_aQ_\omega^\mu(s,a)\big|_{a=\mu_\theta(s)}\right].$$

其中，$$\pi_\beta$$ 是用来收集数据的行为策略。可以这样理解：假设现在已经有函数 $$Q$$，给定一个状态 $$s$$，由于动作空间是无限的，无法通过遍历所有动作得到 $$Q$$ 值最大的动作，因此希望用策略 $$\mu$$ 找到使 $$Q(s,a)$$ 值最大的动作，即理想情况下 $$\mu(s)=\arg\max_aQ(s,a)$$。此时，$$Q$$ 是 Critic，$$\mu$$ 是 Actor，这是一个 Actor-Critic 框架。实际梯度优化不保证找到全局最大值。

DDPG 的四个网络分工如下：

| 网络 | 作用 | 更新频率 |
| :--- | :--- | :--- |
| Actor（当前策略网络） | 输入状态 $$s$$，输出确定性动作 $$a=\mu(s)$$ | 每步更新，梯度上升 |
| Critic（当前 Q 网络） | 输入 $$(s,a)$$，输出 Q 值 $$Q(s,a)$$ | 每步更新，梯度下降，最小化 TD 误差 |
| Target Actor（目标策略网络） | 输入状态 $$s'$$，输出目标动作 $$a'=\mu'(s')$$ | 软更新，每步缓慢复制当前网络 |
| Target Critic（目标 Q 网络） | 输入 $$(s',a')$$，输出目标 Q 值 $$Q'(s',a')$$ | 软更新，每步缓慢复制当前网络 |

Critic 的更新依赖贝尔曼目标：

$$y=r+\gamma\max_{a'}Q(s',a').$$

如果直接用当前 Critic 网络计算目标 $$Q(s',a')$$，自举会使目标随网络更新而变化，可能造成恶性循环。因此引入更新较慢的目标网络。DDPG 实际使用目标 Actor 的输出近似目标动作，而不直接枚举最大值。

### DQN 与 SAC

| 对比维度 | DQN | SAC |
| :--- | :--- | :--- |
| 动作空间 | 离散，如上下左右按键 | 连续，如机器人关节力矩、油门角度 |
| 算法流派 | Value-based，纯值函数 | Actor-Critic，策略加值函数 |
| 输出形式 | 输出所有动作的 Q 值，选择最大的动作 | Actor 通常输出高斯策略的均值和方差，再采样动作 |
| 探索机制 | $$\epsilon$$-greedy，以概率 $$\epsilon$$ 随机选择动作 | 熵正则化，把动作随机性作为目标的一部分，鼓励探索 |
| 策略更新 | 策略隐式由 $$\max Q$$ 决定，无需显式策略网络 | 策略由 Actor 网络显式表示，更新时依赖 Critic 提供的 Q 值梯度 |
| 核心目标 | 最大化累计奖励 $$\sum\gamma^k r$$ | 最大化累计奖励与熵 $$\sum\gamma^k(r+\alpha H(\pi))$$ |

SAC 使用随机策略；确定性动作再加噪声更适合描述 DDPG 的常见探索方式。

### SAC 的更新步骤

对每个元组，用目标网络计算

$$y_i=r_i+\gamma\left[\min_{j=1,2}Q_{\omega_j^-}(s_{i+1},a_{i+1})-\alpha\log\pi_\theta(a_{i+1}\mid s_{i+1})\right],$$

其中 $$a_{i+1}\sim\pi_\theta(\cdot\mid s_{i+1})$$。遇到终止状态时，后续价值项应按终止条件屏蔽。

对两个 Critic 网络分别更新：对 $$j=1,2$$，最小化损失函数

$$L=\frac1N\sum_{i=1}^N(y_i-Q_{\omega_j}(s_i,a_i))^2.$$

用重参数化技巧采样动作 $$\tilde a_i$$，然后用以下损失函数更新当前 Actor 网络：

$$L_\pi(\theta)=\frac1N\sum_{i=1}^N\left(\alpha\log\pi_\theta(\tilde a_i\mid s_i)-\min_{j=1,2}Q_{\omega_j}(s_i,\tilde a_i)\right).$$

随后更新熵正则项系数 $$\alpha$$，并更新目标网络：

$$\omega_1^-\leftarrow\tau\omega_1+(1-\tau)\omega_1^-,\qquad\omega_2^-\leftarrow\tau\omega_2+(1-\tau)\omega_2^-.$$

### 解析梯度与策略梯度

**第一段：解析梯度（pathwise / reparameterization gradient）**

这里 reward 对参数 $$\theta$$ 的梯度是直接解析求导：

$$\nabla_\theta R(\tau_\theta)=\frac{\partial R}{\partial\tau}\frac{\partial\tau_\theta}{\partial\theta}.$$

这要求 $$R$$ 对轨迹 $$\tau$$ 可微，比如可微平滑项、目标位置误差；同时，轨迹生成对 $$\theta$$ 可微，例如保留 flow 的输入梯度并冻结参数。这是重参数化梯度，不是 score function 形式的策略梯度。它确实用到了 reward 的梯度，即 $$\partial R/\partial\tau$$。

**第二段：策略梯度（PPO 走的路）**

当 $$R$$ 来自普通仿真器，例如控制、接触、跌倒、成功判定时，$$\partial R/\partial\tau$$ 拿不到或不可靠：仿真器可能不可微，接触是离散事件，成功判定也可能是 0/1。这时不能走上述 pathwise 路径。可以把生成整段轨迹当作一次决策，在初始噪声或 flow 更新中引入具有明确概率密度的随机变量 $$z\sim p_\theta(z)$$，于是

$$\nabla_\theta\mathbb E_{z\sim p_\theta}[R(\tau(z))]=\mathbb E_{z\sim p_\theta}[R(\tau(z))\nabla_\theta\log p_\theta(z)].$$

这就是策略梯度，也称 score function 梯度。PPO 使用这一族估计量，通过 importance ratio 和 clipped surrogate 实现；它不需要 $$\partial R/\partial\tau$$，只需要标量回报 $$R$$ 和 $$\nabla_\theta\log p_\theta(z)$$。此表达式假定回报没有额外的显式参数依赖，否则还需要相应的直接导数项。