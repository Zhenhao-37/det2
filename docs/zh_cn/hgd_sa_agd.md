# SM3Det 中的光学 HGD 与 SAR SA-AGD

## 1. 插入位置

输入按 SAR、RGB 分开执行 HGD Stage-0。规则路径和形变路径共享
ConvNeXt patch embed、`downsample_layers[0]` 与 Stage-0 参数。两路特征在
C2 尺度完成 learned-flow registration 和 FRIF 融合，再按 batch 维合并，
进入共享 ConvNeXt Stage 1-3。SAR 检测头使用 HBB GFL，RGB 检测头使用
OBB two-stage 路线；红外模块不构建，也不进入 forward。

形变图固定为 `512 x 512`，密度图固定为 `256 x 256`，与 HGDNet 论文设定
一致。形变 C2 在 registration 内插值到规则 C2，
因此融合输出仍为 stride 4，后续四层主干输出保持 stride `[4, 8, 16, 32]`。

## 2. 光学高斯形变下采样

密度网络从 Normalize 前的 BGR `[0,1]` 图像预测非负密度：

\[
\rho(p)=\operatorname{softplus}(z(p))+\epsilon.
\]

密度监督按输入框面积分为小、中、大三档，阈值为 `32^2` 和 `96^2`，
在 `256 x 256` 密度图上分别使用标准差 `[20, 40, 60]` 的各向同性高斯。
高斯只在 HBB 或旋转 OBB 内生效，重叠目标的贡献相加。

采样聚合核严格使用 HGDNet 论文的混合高斯：

\[
K(q)=\frac{G_{100}(q)-0.2G_{20}(q)}
{\sum_q(G_{100}(q)-0.2G_{20}(q))+\epsilon}.
\]

其中 `100` 和 `20` 按论文协方差公式解释为标准差。核尺寸固定为
`65 x 65`，对应最大邻域距离 32。

对规则低分辨率位置 `p`，周围位置 `p'` 的密度通过核产生吸引力：

\[
g(p)=\frac{\sum_{p'}\rho(p')K_o(p-p')r(p')}
{\sum_{p'}\rho(p')K_o(p-p')+\epsilon},
\]

其中 `r` 是 `[0,1]` 相对坐标。最终 `grid_sample` 网格为：

\[
G=(1-\alpha)G_0+\alpha(2g-1), \qquad \alpha_{rgb}=0.02.
\]

实现使用三个分组卷积通道一次计算分母、横坐标分子和纵坐标分子，避免
HGDNet 发布代码中的坐标循环和硬编码 `.cuda()`。

## 3. SAR 感知自适应高斯下采样

SARDet-50K 发布的是未知显示映射后的 8-bit 图像，不具备可验证的线性
辐射关系。记 BGR 通道均值为 `J`，局部 7x7 统计量为：

\[
\mu=E[J],\qquad v=\max(E[J^2]-\mu^2,0).
\]

在线性强度、均匀区域假设成立时，`mu^2/v` 对应常见 ENL 估计。这里仅把
它作为显示域代理量。为避免 `mu=v=0` 被错误判断为强噪声，代码使用等价
且数值稳定的噪声分数：

\[
n=\frac{L_0v}{\mu^2+L_0v+\epsilon},\qquad L_0=4.
\]

为区分随机起伏和连续结构边缘，先对 `J` 做 3x3 均值平滑并计算 Sobel
梯度 `(g_x,g_y)`，再在 7x7 窗口构造结构张量：

\[
S=\begin{bmatrix}E[g_x^2]&E[g_xg_y]\\E[g_xg_y]&E[g_y^2]\end{bmatrix}.
\]

方向一致性和梯度强度分别为：

\[
c=\frac{\sqrt{(S_{xx}-S_{yy})^2+4S_{xy}^2+\epsilon}}
{S_{xx}+S_{yy}+\epsilon},\qquad
m=\sqrt{S_{xx}+S_{yy}+\epsilon}.
\]

边缘置信度使用：

\[
e_0=c\frac{m}{m+\tau_g(\mu+\epsilon)},\qquad
e=1-(1-e_0)^2,\qquad \tau_g=0.1.
\]

自适应尺度为：

\[
\sigma_{img}=0.5+1.5n(1-e).
\]

因此随机、高方差且缺少方向一致性的区域使用较大 sigma；强散射结构边缘
使用接近 0.5 的 sigma。代码预生成 sigma `[0.5, 1.25, 2.0]` 的三个可分离
高斯核，以三角权重对候选滤波结果逐像素插值。一次分组横向卷积和一次分组
纵向卷积完成全部候选，不使用逐像素 `unfold` 或 Python 循环。

预滤波后的 SAR 图像进入与光学分支相同的论文混合高斯采样核，
`alpha_sar=0.02`。SAR 自适应预滤波是本项目在论文 HGD 核心之前增加的扩展，
不属于原 HGDNet；它不能校正 layover、shadow 或 foreshortening。

## 4. 特征对齐与损失

形变 C2 先双线性插值到规则 C2 尺寸。registration head 预测特征图像素
位移：

\[
\Delta_{px}=d_{max}\tanh(z),\qquad d_{max}=2.
\]

在 `align_corners=True` 下转换为归一化坐标：

\[
\Delta_x=\frac{2\Delta_{px,x}}{W-1},\qquad
\Delta_y=\frac{2\Delta_{px,y}}{H-1}.
\]

registration 是 learned feature flow，不是采样网格的逆映射。FRIF 使用
局部和全局注意力在规则特征与对齐特征之间产生逐通道权重；归一化改用
GroupNorm，以支持每域 batch size 为 1。

辅助损失为：

\[
L_{aux}=0.1L_{map}+0.5\|\nabla G\|_2^2.
\]

registration 不使用额外 flow 正则，由下游检测损失训练，与论文设定一致。

## 5. 复杂度

光学网格生成在固定 `256 x 256` 单通道密度图上执行。SAR 自适应预滤波
使用 3 个可分离核，复杂度为 `O(N C K L H W)`，其中 `K=3`、`L` 为一维
核长；避免了逐位置展开所需的 `O(N K^2 H W)` 中间张量。形变 Stage-0 输入
固定为 `512 x 512`；在当前 `800 x 800` 输入下，其浅层面积约为规则分支的
41%。
