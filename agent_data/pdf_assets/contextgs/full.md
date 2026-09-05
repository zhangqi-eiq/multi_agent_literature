# ContextGS: Compact 3D Gaussian Splatting with Anchor Level Context Model

Yufei Wang<sup>1</sup> Zhihao Li<sup>1</sup> Lanqing Guo<sup>1</sup> Wenhan Yang<sup>2</sup> Alex C. Kot<sup>1</sup> Bihan Wen<sup>1</sup>

<sup>1</sup> Nanyang Technological University, Singapore

<sup>2</sup> PengCheng Laboratory, China

{yufei001, zhihao.li, lanqing.guo, eackot, bihan.wen}@ntu.edu.sg yangwh@pcl.ac.cn

Homepage: https://github.com/wyf0912/ContextGS

![](images/de5014009bf267a3e3a743d5628f957c8363a25017b4b350b690a1bd74f23996.jpg)  
Figure 1: An illustration of the necessity of using autoregressive model in the anchor level. While Scaffold-GS [20] greatly reduces the spatial redundancy among adjacent 3D neural Gaussians by grouping them and introducing a new data structure anchor to capture their common features, spatial redundancy still exists among anchors. Our method, ContextGS, first proposes to reduce the spatial redundancy among anchors using an autoregressive model. We divide anchors into levels as shown in Fig. (b) and the anchors from coarser levels are used to predict anchors in finer levels, i.e., • predicts • then •• together predict •. Fig. (c) verifies the spatial redundancy by calculating the cosine similarity between anchors in level 0 and their context anchors in levels 1 and 2. Fig. (d) displays the bit savings using the proposed anchor-level context model evaluated on our entropy coding based strong baseline built on Scaffold-GS [20]. Compared with Scaffold-GS, we achieve better rendering qualities, faster rendering speed, and great size reduction of up to 15 times averaged over all datasets we used.

## Abstract

Recently, 3D Gaussian Splatting (3DGS) has become a promising framework for novel view synthesis, offering fast rendering speeds and high fidelity. However, the large number of Gaussians and their associated attributes require effective compression techniques. Existing methods primarily compress neural Gaussians individually and independently, i.e., coding all the neural Gaussians at the same time, with little design for their interactions and spatial dependence. Inspired by the effectiveness of the context model in image compression, we propose the first autoregressive model at the anchor level for 3DGS compression in this work. We divide anchors into different levels and the anchors that are not coded yet can be predicted based on the already coded ones in all the coarser levels, leading to more accurate modeling and higher coding efficiency. To further improve the efficiency

of entropy coding, e.g., to code the coarsest level with no already coded anchors, we propose to introduce a low-dimensional quantized feature as the hyperprior for each anchor, which can be effectively compressed. Our work pioneers the context model in the anchor level for 3DGS representation, yielding an impressive size reduction of over 100 times compared to vanilla 3DGS and 15 times compared to the most recent state-of-the-art work Scaffold-GS, while achieving comparable or even higher rendering quality.

## 1 Introduction

Over the past few years, novel view synthetic has rapidly progressed. As a representative work, Neural Radiance Field (NeRF) [22] uses a Multilayer Perceptron (MLP) to predict the attributes of quired points in the 3D scene. While good rendering qualities are achieved, the dense querying process results in slow rendering, which greatly hinders their applications in practical scenarios. Significant efforts have been made to enhance training and rendering speeds, achieving notable progress through various techniques, such as factorization [4, 8, 10, 13] and hash grids [24, 12]. However, they still face challenges in the real-time rendering of large-scale scenes due to the intrinsic limitations of volumetric sampling. Recently, 3D Gaussian Splatting (3DGS) [15] has achieved state-of-the-art (SOTA) rendering quality and speed. As an emerging alternative strategy for representing 3D scenes, 3DGS represents a 3D scene using a set of neural Gaussians initiated from Structure-from-Motion (SfM) with learnable attributes such as color, shape, and opacity. The 2D images can be effectively rendered using differentiable rasterization and end-to-end training is enabled. Meanwhile, benefiting from efficient CUDA implementation, real-time rendering is achieved.

Despite its success, 3DGS still encounters limitations in storage efficiency. Representing large scenes requires millions of neural Gaussian points, which demand several GBs of storage, e.g., an average of 1.6 GB for each scene in the BungeeNerf [32] dataset. The huge storage overhead greatly hinders the applications of 3DGS [15], thus an efficient compression technique is required. However, the unorganized and sparse nature of these neural Gaussians makes it highly challenging to effectively reduce data redundancy. To address this issue, various techniques have been proposed to enhance the storage efficiency of 3D Gaussian models. For example, [7, 18, 25, 26] proposed to discretize continuous attributes of neural Gaussians to a cluster of attributes stored in the codebooks; [7, 18] proposed to prune neural Gaussians with little effect. Entropy coding is also used to reduce the storage overhead by further encoding neural Gaussian features into bitstream [11, 5, 18, 23]. Although space utilization has greatly improved, they focus more on individually compressing each Gaussian point and do not well explore the relationship and reduce the spatial redundancy among neural Gaussians. To further reduce the spatial redundancy, most recently, [20] proposed to divide anchors into voxels and introduced an anchor feature for each voxel to grasp the common attributes of neural Gaussians in the voxel, i.e., the neural Gaussians are predicted by the anchor features. While the spatial dependency has been significantly reduced, as shown in Fig. 1 (c), the similarity among anchors remains high in certain areas, indicating that spatial redundancy still exists.

To further enhance the coding efficiency of 3D scenes, we propose a novel framework named ContextGS for 3DGS compression. Inspired by the effectiveness of context models [31] in image compression [21], we introduce an autoregressive model at the anchor level into 3DGS. Specifically, building on Scaffold-GS [20], we divide anchors into hierarchical levels and encode them progressively. Coarser level anchors are encoded first, and their decoded values are used to predict the distribution of nearby anchors at finer levels. This approach leverages spatial dependencies among adjacent anchors, allowing already decoded anchors to better predict the distribution of subsequent anchors, leading to significant improvements in coding efficiency. Additionally, anchors decoded at coarser levels can be directly used in the final fine-grained level, reducing storage overhead. To further enhance coding efficiency, especially for encoding the coarsest level anchors without already decoded ones, we employ a quantized hyperprior feature as an additional prior for each anchor. Our contributions can be summarized as follows:

• We propose the first context model for 3DGS at the anchor level. By predicting the properties of anchors that are not coded yet given already coded ones, we greatly eliminate the spatial redundancy among channels.

• We propose a unified compressing framework with the factorized prior, enabling end-to-end entropy coding of anchor features. Besides, a strategy for anchor layering is proposed, which allows already decoded anchors to quickly locate adjacent anchors that are to be decoded. Meanwhile, the proposed method avoids redundant coding of anchors by the proposed anchor forward.

• The experimental results on real-world datasets demonstrate the effectiveness of the proposed method compared with SOTA and concurrent works. On average across all datasets, our model achieves a compression ratio of 15× compared to the Scaffold-GS model we used as the backbone and 100× compared to the standard 3DGS model, while maintaining comparable or even enhanced fidelity.

## 2 Related works

## 2.1 Neural radiance field and 3D Gaussian splatting

Early 3D scene modeling often employs the Neural Radiance Field (NeRF) [22] as a global approximator for 3D scene appearance and geometry. These approaches [2, 29, 30] use a multi-layer perceptron (MLP) to implicitly represent the 3D scene by predicting attributes of queried points. However, the dense querying process results in extremely slow rendering. Various methods have been developed to speed up the rendering process significantly [6, 9, 27], such as plane factorization-based techniques like K-Planes [8] and TensoRF [4], and the use of hash grid features in InstantNGP [24]. While these methods enable high-quality rendering with a much smaller MLP compared to the vanilla NeRF, rendering a single pixel still requires numerous queries. This can lead to increased storage requirements for the grid-based features and difficulties in efficiently rendering empty space or large-scale scenes. To achieve real-time and efficient rendering while maintaining high fidelity, 3DGS [15] introduces an innovative approach by representing the scene explicitly with numerous learnable 3D Gaussians. By employing differentiable splatting and tile-based rasterization [17], 3DGS [15] optimizes these Gaussians during training in an end-to-end manner.

## 2.2 Deep compression

Despite the effectiveness of 3DGS [15] in rendering speed and fidelity, the large number of Gaussians and their associated attributes result in significant storage overhead. Many techniques are proposed to reduce the storage requirements of 3DGS. For example, [7, 18] proposes to prune neural Guassians with minimal impact. [7, 18, 25, 26] propose to utilize codebooks to cluster Gaussian parameters. Entropy coding is also used in [11, 5, 18, 23] to encode neural Gaussians into bit streams by modeling their distributions. While remarkable performances are achieved, they mainly focus on improving the efficiency of a single neural Gaussian and neglect the spatial redundancy among neighbor neural Gaussians. Most recently, Scaffold-GS [20] proposes to introduce an anchor level to capture common features of nearby neural Gaussians in the same voxel, and successive work [5] demonstrates its effectiveness by further introducing hash-feature as a prior for entropy coding. However, [5] codes all the anchors at the same time, and its spatial redundancy can be further reduced. In the image compression task, an important category of methods to improve the coding efficiency is the context model [21, 31], which greatly reduces the spatial redundancy by predicting the distribution of latent pixels based on an already coded one. Inspired by the context models used in compression, we propose to encode the anchor features in an autoregressive way, i.e., predict the anchor points from already coded ones at coarser levels. As far as we know, we are the first to reduce the storage redundancy of 3DGS using a context model at the anchor level.

## 3 Preliminary

3DGS [15] utilizes a collection of anisotropic 3D neural Gaussians to depict the scene so that the scene can be efficiently rendered using a tile-based rasterization technique. Beginning from a set of Structure-from-Motion (SfM) points, each Gaussian point is represented as follows

$$
G ( \mathbf { x } ) = e ^ { - \frac { 1 } { 2 } ( \mathbf { x } - \pmb { \mu } ) ^ { T } \pmb { \Sigma } ^ { - 1 } ( \mathbf { x } - \pmb { \mu } ) } ,\tag{1}
$$

where $\mathbf { x }$ is the coordinates in the 3D scene, $\pmb { \mu }$ and $\pmb { \Sigma }$ are the mean position and covariance matrix of the Gaussian point, respectively. To ensure the positive semi-definite of Σ, Σ is represented as $\pmb { \Sigma } = \mathbf { R } \mathbf { S } \mathbf { S } ^ { T } \mathbf { R } ^ { T }$ , where R and S are scaling and rotation matrixes, respectively. Besides, each neural Gaussian has the attributes of opacity $\alpha \in \mathbb { R } ^ { 1 }$ and view-dependent color $\mathbf { c } \in \mathbb { R } ^ { \mathbf { \bar { 3 } } }$ modeled by spherical harmonic [34]. All the attributes, $i . e . , [ \pmb { \mu } , \mathbf { R } , \mathbf { S } , \alpha , \mathbf { c } ]$ , in neural Gaussian points are learnable and optimized by the reconstruction loss of images rendered by the tile-based rasterization.

![](images/4d4eff7b8982a23a536248618cf643aedfa2287f539261b9313c8743c601d170.jpg)  
Figure 2: (a): An illustration of the data structure we used following Scaffold-GS [20], where anchor points are used to extract common features of their associated neural Gaussians. (b): The proposed multi-level division of anchor points. The decoded anchors from higher (coarser) levels are directly forwarded to the lower (finer) level to avoid duplicate storage. Besides, taking decompression as an example, the already decoded anchors are used to predict anchors that are not decompressed yet, which greatly reduces the spatial redundancy among adjacent anchors. (Best zoom in for details.)

Scaffold-GS [20]. While representing scenes with neural Gaussians greatly accelerates the rendering speed, the large amount of 3D Gaussians leads to significant storage overhead. To reduce the redundancy among adjunct 3D Gaussians, the most recent work, Scaffold-GS [20], proposes to introduce anchor points to capture common attributes of local 3D Gaussians as shown in Fig. 2 (a). Specifically, the anchor points are initialized from neural Gaussians by voxelizing the 3D scenes. Each anchor point has a context feature $\textbf { f } \in \mathbb { R } ^ { 3 2 }$ , a location $\mathbf { x } \in \mathbb { R } ^ { 3 }$ , a scaling factor $1 \in \mathbb { R } ^ { 3 }$ and k learnable offset $\mathbf { O } \in \mathbb { R } ^ { k \times 3 }$ . Given a camera at $\mathbf { x } _ { c } ,$ anchor points are used to predict the view-dependent neural Gaussians in their corresponding voxels as follows,

$$
\{ \mathbf { c } ^ { i } , \mathbf { r } ^ { i } , \mathbf { s } ^ { i } , \alpha ^ { i } \} _ { i = 0 } ^ { k } = F ( \mathbf { f } , \pmb { \sigma } _ { c } , \vec { \mathbf { d } } _ { c } )\tag{2}
$$

where $\begin{array} { r } { \pmb { \sigma } _ { c } = | | \mathbf { x } - \mathbf { x } _ { c } | | _ { 2 } , \vec { \mathbf { d } } _ { c } = \frac { \mathbf { x } - \mathbf { x } _ { c } } { | | \mathbf { x } - \mathbf { x } _ { c } | | _ { 2 } } } \end{array}$ , the superscript i represents the index of neural Gaussian in the voxel, $\mathbf { s } ^ { i } , \mathbf { c } ^ { i } \in \mathbb { R } ^ { 3 }$ are the scaling and color respectively, and $\mathbf { r } ^ { i } \in \mathbb { R } ^ { 4 }$ is the quaternion for rotation. The positions of neural Gaussians are then calculated as

$$
\{ \pmb { \mu } ^ { 0 } , . . . , \pmb { \mu } ^ { k - 1 } \} = \mathbf { x } + \{ \mathbf { O } ^ { 0 } , . . . , \mathbf { O } ^ { k - 1 } \} \cdot \mathbf { l } ,\tag{3}
$$

where x is the learnable positions of the anchor and l is the base scaling of its associated neural Gaussians. After decoding the properties of neural Gaussians from anchor points, other processes are the same as the 3DGS [15]. By predicting the properties of neural Gaussians from the anchor features and saving the properties of anchor points only, Scaffold-GS [20] greatly eliminates the redundancy among 3D neural Gaussians and decreases the storage demand.

## 4 Methodology

The overall framework is shown in Fig. 3. We first introduce how to divide anchors into levels with traceable mapping relationships among adjacent levels in Sec 4.1. Based on that, we present the entropy coding in an autoregressive way in Sec 4.2, and the overall training objective in Sec 4.3.

## 4.1 Anchor partitioning strategy

We attempt to divide N anchors $\mathbf { V } = \{ \mathbf { v } _ { i } \} _ { i = 0 } ^ { N } = \{ ( \mathbf { x } _ { i } , \mathbf { f } _ { i } , \mathbf { l } _ { i } , \mathbf { O } _ { i } ) \} _ { i = 0 } ^ { N }$ into K disjoint levels, $i . e .$ $\mathbf { V } = \mathbf { V } ^ { 0 } \cup \mathbf { V } ^ { 1 } \cup \ldots \cup \mathbf { V } ^ { K - 1 }$ and $\mathbf { V } ^ { i } \cap \mathbf { V } ^ { j } = \emptyset , \forall i \neq j .$ . For each anchor set $\mathbf { V } ^ { i }$ , it is expected to spawn over the whole scene, and be a relatively uniform downsampling of a finer set $\mathbf { V } ^ { i - 1 }$ . Assume that we encode/decode the scene using the order from level $K - 1$ to level 0 where level $K - 1$ is the coarsest level, we expect the mapping from $\mathbf { V } ^ { i } \tan \mathbf { V } ^ { i - 1 }$ is traceable and easy to obtain. In other words, given an anchor $\mathbf { \dot { v } } _ { i } ^ { k } = ( \mathbf { x } _ { i } ^ { k } , \mathbf { \dot { f } } _ { i } ^ { \ k } , \mathbf { l } _ { i } ^ { k } , \mathbf { O } _ { i } ^ { k } )$ from a coarser level $k ,$ we expect to quickly locate $\mathbf { v } _ { i } ^ { k } \mathbf { \bar { s } }$ adjacent anchor set $\{ \mathbf { v } _ { i } ^ { k - 1 } \} _ { i = 0 } ^ { N _ { i } ^ { k - 1 } }$ in level $k - 1$ , where $N _ { i } ^ { k - 1 }$ is the number of adjacent anchors, i.e., the anchors in the same voxel of level $k - 1$ with $\mathbf { v } _ { i } ^ { k } .$ As such, after decoding anchors at a coarser level, we can scatter the already decoded features to to-be-processed anchors as the prior for better coding efficiency.

![](images/a6dc19d880e5c7f9cb04b37b5fc07e703962461773a76dfbaa4f30619fb9be67.jpg)  
Figure 3: The overall framework of the proposed method includes three levels, $i . e . , K = 3 ,$ , to encode the anchors. The decoded anchors from a coarser level $i + 1$ are used to encode the anchors in level i. Besides, hyperprior features are used to predict the properties of anchors at all levels. For training, after finishing the coding of all levels, the anchor features after adaptive quantization are used to predict properties of neural Gaussians. The rendering loss is calculated and optimized together with the entropy coding loss $\mathcal { L } _ { e n t r o p y }$ . For testing, after we decode anchor features from the bit stream, the rendering is exactly the same with Scaffold-GS [20] without introducing overhead.

To achieve the requirements above, we propose to utilize a simple yet effective way to divide anchors into levels using a “bottom-up” method. As shown in Fig. 2 (b), given a set of anchors of the scene, we partition them into different fine-grained sets based on different voxel sizes $\epsilon _ { i }$ as follows

$$
{ \hat { \mathbf { V } } } ^ { k } = \left\{ M ( \{ \mathbf { v } _ { i } ^ { k - 1 } : { \hat { \mathbf { x } } } _ { i } ^ { k } = { \hat { \mathbf { x } } } \} ) : { \hat { \mathbf { x } } } \in \left\{ { \hat { \mathbf { x } } } _ { i } ^ { k } : i = 1 , 2 , . . . , | { \hat { \mathbf { V } } } ^ { k - 1 } | \right\} \right\} ,\tag{4}
$$

where $| \cdot |$ is the counting operation, $\hat { \mathbf { x } } _ { i } ^ { k }$ is the anchor position after quantization using the voxel size of level k, and $M : \mathcal { P } ( \hat { \mathbf { V } } ^ { k - 1 } )  \hat { \mathbf { V } } ^ { k - 1 }$ (where $\mathcal { P }$ is the power set) is a mapping function that selects a representative anchor to level $k - 1$ from a set of anchors $\{ \mathbf { v } _ { i } ^ { k - 1 } : \hat { \mathbf { x } } _ { i } ^ { k } = \bar { \mathbf { x } } \}$ that has the same position after quantization. The definition of $\hat { \mathbf { x } } _ { i } ^ { k }$ and M are as follows

$$
\begin{array} { c } { \displaystyle \hat { \mathbf { x } } _ { i } ^ { k } = \left\lfloor \frac { \mathbf { x } _ { i } ^ { k - 1 } } { \epsilon ^ { k } } \right\rceil \epsilon ^ { k } , \quad \mathbf { x } _ { i } ^ { k - 1 } \in \hat { \mathbf { V } } ^ { k - 1 } } \\ { \displaystyle M ( \{ \mathbf { v } _ { i } ^ { k - 1 } : \hat { \mathbf { x } } _ { i } ^ { k } = \hat { \mathbf { x } } \} ) = \mathbf { v } _ { j } ^ { k - 1 } \mathrm { ~ s . t . ~ } j = \operatorname* { m i n } \{ i : \hat { \mathbf { x } } _ { i } ^ { k } = \hat { \mathbf { x } } \} , } \end{array}\tag{5}
$$

where ${ \hat { \mathbf { V } } } ^ { 0 }$ is initialized as the whole anchor set V. We select the anchor with the minimum index min $\{ i : \hat { \mathbf { x } } _ { i } ^ { k } = \hat { \mathbf { x } } \}$ among a set of anchors in level $k - 1$ that are in the same voxel. Besides, we filter out the repeated anchors among different levels as follows

$$
\mathbf { V } ^ { 2 } = { \hat { \mathbf { V } } } ^ { 2 } , \mathbf { V } ^ { 1 } = { \hat { \mathbf { V } } } ^ { 1 } \backslash { \hat { \mathbf { V } } } ^ { 2 } , \mathbf { V } ^ { 0 } = { \hat { \mathbf { V } } } ^ { 0 } \backslash { \hat { \mathbf { V } } } ^ { 1 }\tag{6}
$$

where $\backslash$ is the set difference operation. We keep the voxel size $\epsilon _ { \mathrm { 0 } }$ of the finest level (level 0) the same as the initial value ϵ, and set the voxel size of level i to $\epsilon _ { i } = \kappa _ { i } \cdot \epsilon .$ . Since different scenes have different initial voxel sizes and anchor point distributions, using a fixed set of voxel scaling parameters $\{ \kappa _ { i } \} _ { i = 1 } ^ { K }$ leads to a suboptimal performance. To avoid finetuning hyper-parameters for each scene, we propose to conduct a one-time parameter search after initializing anchors. Instead of directly setting the scale $\kappa _ { i }$ , we set a target ratio between level i and $i + 1$ and expect $\frac { | \mathbf { V } ^ { i + 1 } | } { | \mathbf { V } ^ { i } | } \approx \tau$

Since $| \mathbf { V } ^ { i } |$ decreases monotonically with $\kappa _ { i }$ , we can easily and efficiently determine the values of $\{ \kappa _ { i } \} _ { i = 1 } ^ { K }$ using a binary search. We empirically find that the performance of models among different senses is relatively robust to the selection of $\tau$ (refer to Fig. 6).

## 4.2 Coding with entropy models

After dividing the anchors into multi-levels, in this section, we discuss how we use the already decoded anchors to predict ones that are not decompressed yet and how to encode attributes of anchors to improve the coding efficiency.

Context modeling in anchor levels. To encode an anchor point $\mathbf { v } _ { i } = ( \mathbf { x } _ { i } , \mathbf { f } _ { i } , \mathbf { l } _ { i } , \mathbf { O } _ { i } )$ into bitstreams efficiently using entropy coding, we need to estimate its distributions accurately. The core idea of the proposed method is to predict the properties of anchors additionally conditioned on already decompressed anchors. Taking the modeling of anchor feature $\mathbf { f } _ { i } ^ { k }$ from the anchor $\mathbf { v } _ { i } ^ { k }$ as an example, the details are as follows

$$
p _ { \mathbf { f } ^ { k } } ( \mathbf { f } _ { i } ^ { k } | \psi _ { i } ^ { k } ) = ( \mathcal { N } ( \mu _ { i } ^ { k } , \pmb { \sigma } _ { i } ^ { k } ) * \mathcal { U } ( - \frac { 1 } { 2 } \Delta _ { i } ^ { k } , \frac { 1 } { 2 } \Delta _ { i } ^ { k } ) ) ( \mathbf { f } _ { i } ^ { k } ) , \quad \mu _ { i } ^ { k } , \pmb { \sigma } _ { i } ^ { k } , \Delta _ { i } ^ { k } = F _ { \mathbf { f } _ { i } } ^ { k } ( \psi _ { i } ^ { k } ) ,\tag{7}
$$

where $F _ { \mathbf { f } _ { i } } ^ { k }$ is a MLP belonging to the level $k ,$ and $\psi _ { i } ^ { k }$ is the prior of the anchor $\mathbf { v } _ { i } ^ { k }$ as follows

$$
\begin{array} { r } { \boldsymbol { \psi } _ { i } ^ { k } = \left\{ \begin{array} { c c } { [ \mathbf { x } _ { i } ^ { k } ] } & { k = K - 1 } \\ { [ \mathbf { f } _ { j } ^ { k + 1 } ; \mathbf { l } _ { j } ^ { k + 1 } ; \mathbf { x } _ { i } ^ { k } ] , } & { k < K - 1 } \end{array} , \right. } \end{array}\tag{8}
$$

where $[ \cdot ]$ is the concatenation operation among the channel dimension, $\mathbf f _ { j } ^ { k + 1 } , \mathbf l _ { j } ^ { k + 1 }$ are the feature and scaling from the adjacent anchor $\mathbf { v } _ { j } ^ { k + 1 }$ in level $k + 1$ that are already decoded as shown in Fig. 2 (b).

Hyperprior feature for anchor. While introducing the position $\mathbf { x } _ { i } ^ { k }$ contributes to predicting the distribution of anchor features, it still lacks enough freedom to eliminate spatial redundancy. Therefore, we introduce a learnable hyperprior vector $\mathbf { z } _ { i } \in \mathbb { R } ^ { 5 0 / / h _ { c } }$ for each anchor $\mathbf { v } _ { i }$ where $h _ { c }$ is a hyper-parameter to control the length of the hyperprior features. The hyperprior $\mathbf { z } _ { i }$ is modeled using the non-parametric, fully factorized density model [1] as follows:

$$
p _ { \tilde { \mathbf { z } } | \Theta } ( \tilde { \mathbf { z } } _ { i } | \Theta ) = \prod _ { j = 0 } ^ { 5 0 / / h _ { c } - 1 } \left( p _ { z _ { i } ^ { j } | \Theta ^ { ( j ) } } ( \Theta ^ { ( j ) } ) * \mathcal { U } \left( - \frac { 1 } { 2 } , \frac { 1 } { 2 } \right) \right) ( \tilde { z } _ { i } ^ { j } ) ,\tag{9}
$$

where $\tilde { \mathbf { z } } _ { i }$ represents $\mathbf { z } _ { i }$ with quantization noise, j is the channel index and Θ is the network parameters for modeling the hyperprior. Since the hyperprior feature $\mathbf { z } _ { i }$ is quantized into integers zˆ and jointly optimized to reduce the size of the bitstream, it only occupies a small portion of storage as shown in Table 4. The final prior for coding features of the anchor $\mathbf { v } _ { i } ^ { k }$ is $\hat { \psi } _ { i } ^ { k } = [ \hat { \mathbf { z } } _ { i } ^ { k } ; \psi _ { i } ^ { k } ]$

## 4.3 Training objective

The training objective of the proposed method is to jointly optimize the bitrate of coded anchor features and rendering loss measured by SSIM and L1 loss. The final training loss is

$$
\mathcal { L } = \mathcal { L } _ { s c a f f o l d } + \lambda _ { e } \mathcal { L } _ { e n t r o p y } + \lambda _ { m } \mathcal { L } _ { m }\tag{10}
$$

where $\mathcal { L } _ { s c a f f o l d }$ is the training loss of [20], ${ \mathcal { L } } _ { m }$ is the masking loss from [18] to regularize the masking loss of offsets of neural Gaussians $\mathbf { O } _ { v }$ , and $\mathcal { L } _ { e n t r o p y }$ is the overall entropy loss that measures the cost of storing anchor properties defined as follows,

$$
\mathcal { L } _ { e n t r o p y } = \mathbb { E } [ - \log _ { 2 } p _ { \bar { z } | \Theta } ( \tilde { \mathbf { z } } _ { i } | \Theta ) ] + \sum _ { i = 0 } ^ { K - 1 } \left[ - \log _ { 2 } \left[ \prod _ { \mathbf { f } \in \{ \mathbf { f } ^ { k } , \mathbf { l } ^ { k } , \mathbf { O } ^ { k } \} } p _ { \mathbf { f } } ( \mathbf { f } _ { i } | \hat { \psi } _ { i } ^ { k } ) \right] \right]\tag{11}
$$

where the first term measures the cost of coding the hyperprior feature while the second term is the cost of coding features of anchor points in all the levels, and $\hat { \psi } _ { i } ^ { k }$ is the context feature that includes both the hyperprior feature $\mathbf { z } _ { i } ^ { k }$ and the feature from already coded nearby anchor in level $k + 1$ as illustrated in Eq. 8.

Table 1: The quantitative results obtained from the proposed method ContextGS and other competitors. Baseline methods, namely 3DGS [15] and Scaffold-GS [20], are included for reference. The intermediary approaches are specifically designed for 3DGS compression. Our methodology showcases two results representing varying size and fidelity tradeoffs, achieved through adjustment of $\lambda _ { e } .$ . Highlighted in red and yellow cells are the best and second-best results, respectively. Size measurements are expressed in megabytes (MB).
<table><tr><td>Datasets methods</td><td>Mip-NeRF360 [3] psnr↑ ssim↑ lpips↓ size↓</td><td>Tank&amp;Temples [16] psnr↑ ssim↑</td><td>lpips↓ size↓</td><td>DeepBlending [14] psnr↑ ssim↑</td><td>lpips↓ size↓</td><td>BungeeNeRF [32] psnr↑ ssim↑</td></tr><tr><td>3DGS [15] (SIGGRAPH&#x27;23)</td><td>27.49 0.813 0.222 744.7</td><td>23.69 0.844</td><td>0.178 431.0</td><td>29.42 0.899 0.247</td><td>663.9 24.87</td><td>lpips↓ size↓ 0.841 0.205</td></tr><tr><td>Scaffold-GS [20] (CVPR&#x27;24)</td><td>27.50 0.806 0.252 253.9</td><td>23.96 0.853</td><td>0.177 86.50</td><td>30.21 0.906 0.254</td><td>66.00</td><td>1616 0.865 0.241 183.0</td></tr><tr><td>EAGLES [11]</td><td>27.15 0.808 0.238</td><td>23.41 0.840</td><td>0.200</td><td></td><td>26.62 62.00</td><td>0.843</td></tr><tr><td>LightGaussian [7]</td><td>68.89 27.00 0.799 0.249 44.54</td><td></td><td>34.00 29.91</td><td>0.910 0.250</td><td>25.24</td><td>0.221 117.1 0.825</td></tr><tr><td>Compact3DGS [18] (CVPR&#x27;24)</td><td>27.08 48.80</td><td>22.83 0.822 0.242</td><td>22.43 27.01</td><td>0.872 0.308</td><td>33.94 24.52</td><td>0.255 87.28</td></tr><tr><td>Compressed3D [26] (CVPR&#x27;24)</td><td>0.798 0.247 26.98</td><td>23.32 0.831 0.201</td><td>39.43 29.79</td><td>0.901 0.258</td><td>43.21 23.36</td><td>0.788 0.251 82.60</td></tr><tr><td>Morgenstern et al. [23]</td><td>0.801 0.238 28.80 26.01</td><td>23.32 0.832 0.194</td><td>17.28 29.38</td><td>0.898 0.253</td><td>25.30 24.13</td><td>0.802 0.245 55.79</td></tr><tr><td>Navaneet et al. [25]</td><td>0.772 0.259 23.90 27.160.808 0.228 50.30</td><td>22.78 0.817 0.211 0.840 0.188</td><td>13.05 28.92 29.75</td><td>0.891 0.276</td><td>8.40 24.63</td><td></td></tr><tr><td>HAC [5]</td><td>27.53 0.807 0.238 15.26</td><td>23.47 0.846 0.187</td><td>27.97 8.10</td><td>0.903 0.247 0.269</td><td>42.77 26.48</td><td>0.823 0.239 104.3 18.49</td></tr><tr><td>Ours (low-rate)</td><td>27.62 0.808 0.237 12.68</td><td>24.04 24.20 0.852 0.184</td><td>7.05</td><td>29.98 0.902 0.907 0.265</td><td>4.35</td><td>0.845 0.250</td></tr><tr><td>Ours (high-rate)</td><td>0.811 0.23118.41</td><td></td><td>11.80</td><td>30.11 0.909</td><td>3.45</td><td>26.90 0.866 0.222 14.00 21.80</td></tr><tr><td></td><td>27.75</td><td>24.29 0.855</td><td>0.176</td><td>30.39</td><td>0.258 6.60</td><td>27.15 0.875 0.205</td></tr></table>

![](images/409aa476d253e321874bebfb75585b92e1c25060f16139d98a83044362acdf2e.jpg)

![](images/e69852f62a893b5a06464fdb2b369a14e15d73bc691eac70959e152f0ad32e30.jpg)

![](images/bc8e09df12868644178cf92ecc30fe76db3b68063d0c931a04f90fbb16e857da.jpg)  
Figure 4: The Rate-Distortion (RD) curves for quantitative comparison between our method with most recent SOTA competitors. It is worth noting that the x-axis is in log scale for better visualization.

## 5 Experiments

## 5.1 Implementation details

We build our method based on Scaffold-GS [20]. The number of levels is set to 3 for all experiments and the target ratio among two adjacent iterations is 0.2. $h _ { c }$ is set to 4, i.e., the dimension of the hyper-prior feature is a fourth of the anchor feature dimension. For a fair comparison, the dimension of the anchor feature f is set to 50 following [5] and we set the same $\lambda _ { m } = 5 e - 4$ . The setting of $\lambda _ { e }$ is discussed in Appendix A.3 since different values are used to evaluate different rate-distortion tradeoffs. For a fair comparison, we use the same training iterations with Scaffold-GS [20] and HAC [5], i.e., 30000 iterations. Besides, we use the same hyperparameters for anchor growing as Scaffold-GS [20] so that the final model has a similar or even smaller number of anchors, leading to faster rendering speed. More implementation details are in the supplementary materials.

## 5.2 Comparison with baselines

Baseline, metric, and benchmark. We compare our method with 3DGS [15], Scaffold-GS [20] and some representative 3DGS compression works, including Compact3DGS [18], Compressed3D [26], EAGLES [11], LightGaussian [7], Morgenstern et al. [23], Navaneet et al. [25], and HAC [5]. The baseline methods include existing mainstream techniques, e.g., pruning [7, 18], codebooks [7, 18, 25, 26], and entropy coding [11, 5, 18, 23], and includes the most recent works. We utilize PSNR, SSIM, and LPIPS [35] to evaluate the rendering qualities of different methods and report the storage size measured in MB. We evaluate the performance of the models on several real-scene datasets, including BungeeNeRF [32], DeepBlending [14], Mip-NeRF360 [3], and Tanks&Temples [16]. To more comprehensively evaluate the performance of our method, following the previous prototype [5], we use all 9 scenes in Mip-NeRF360 [3]. The detailed results of each scene are reported in the Appendix A.3. To further evaluate the performance models among a wide range of compression ratios, we use Rate-Dsitoration (RD) curves as an additional metric.

Results. As shown in Table 1, the proposed method achieves significant improvement compared to our backbone method Scaffold-GS [20] in terms of the size of the model, with a size reduction of 15× in average. Besides, the proposed method also achieves higher storage efficiency compared to the most recent competitors for the 3DGS compression, e.g., HAC [5], Compressed3D [26], and Compact3DGS [18]. It is worth noting that the proposed method also significantly improves rendering quality, even compared with the backbone model we use, i.e., Scaffold-GS [20]. This further verifies the observation from previous works that appropriate constraints on neural Gaussians can contribute to the rendering quality, e.g., entropy constraints [5] and pruning [33]. Visual comparisons between the proposed method and other competitors are shown in Fig. 5. As shown in the figure, the proposed method achieves better rending quality with greatly reduced size compared with most recent 3D compression works and also the backbone model. Besides, a comparison of the RD curves among the proposed method and most recent competitors is shown in Fig. 4, where the proposed method achieves better performance in a wide range of compression ratios.

![](images/38037a1e9f49d5165b9c39b838f08eeb189eaad4e756a3ddd5155a064ed9a2ba.jpg)  
(a) Reference image (The scene train from Tank&Temples dataset)

![](images/51b9313bfa67d897074d97b56c39aa5c82ab87e036ed3f8df5e4a79c70e941bc.jpg)

![](images/f6eb08a4fe41d903c18ad4258bbfc09034fe515310c8de60e1c510d9b9ad953e.jpg)

![](images/81f158adb251dcef3c2ea3e21f4a37cbf3ef107a952b975823e079847cd5a46f.jpg)

![](images/32de2d21b49d203239ed65af8404632b1a64aec5ce750a7e01a5e801ea6db678.jpg)

![](images/1375e12f8442d2b2feb3986f154b5e32edc4500de1b8145df1a44b436880714d.jpg)  
(a) Reference image (The scene train from Tank&Temples dataset)

![](images/639689ee21ae99e4142b086be34a336035664ff8fda929c7ab30f8e444af4162.jpg)

![](images/c8471da6a2990f5ebd41fba705f1ddae69576ea59f988eec5e053b0bc6a5e6f3.jpg)

![](images/35858ec6c9d5db073116fe3e7714405b5eda38cdc4db67f3332e47755302e9a0.jpg)

![](images/4afdcdbd6e6b53298719bb415b0f7d05d93583cd869bd173e0dc9155ad42b3ea.jpg)

Figure 5: Visual comparisons between our method and baselines including Scaffold-GS [20], HAC [5], and Compact3DGS [18] on Bungeenerf [32] and Tank&Temples [16]. We report the PSNR (dB) of the image and the size of the 3D scene. (Best zoom in for details.)  
![](images/edba76b0c70af2af07ea6e638a8755650b5204f599db6601a04c4a7e1767dd9a.jpg)  
Figure 6: The ablation of different target ratio τ among different scenes. The PSNR remains relatively stable while the size of the scenes keeps increasing when increasing the τ, which demonstrates the effectiveness.

Table 2: The ablation study of each component we proposed measured on BungeeNerf [32] dataset. “HP” and “CM” represent the hyperprior and anchor level context model respectively. Ours w/o HP w/o CM can be roughly regarded as a Scaffold-GS [20] model with entropy coding and masking loss [18].
<table><tr><td></td><td>Size (MB)</td><td>PSNR</td><td>SSIM</td><td>LPIPS</td></tr><tr><td>Scaffold-GS [20]</td><td>183.0</td><td>26.62</td><td>0.865</td><td>0.241</td></tr><tr><td>Ours w/o HP w/o CM</td><td>18.67</td><td>26.93</td><td>0.867</td><td>0.222</td></tr><tr><td>Ours w/o CM</td><td>15.03</td><td>26.91</td><td>0.866</td><td>0.223</td></tr><tr><td>Ours w/o HP</td><td>15.41</td><td>26.92</td><td>0.867</td><td>0.221</td></tr><tr><td>Ours</td><td>14.00</td><td>26.90</td><td>0.866</td><td>0.222</td></tr></table>

## 5.3 Ablation studies and discussions

Evaluation of target ratio τ among adjacent levels. To evaluate the performance of the proposed strategy that encodes anchors in a progressive way, we evaluate the performance of models trained under different ratios among adjacent levels. We disable the hyperprior feature to better explore the effect of different target ratios τ. As shown in Fig. 6, the PSNR remains relatively stable and the size gets relatively converged at the low ratio area. We select τ = 0.2 for all experiments.

Ablation of each component. We verify the effectiveness of two main components in our methods, i.e., anchor level context model and hyperprior features, and the results are shown in Table 2. We build all the models on Scaffold-GS [20] and set the model with the entropy constraint and the masking loss [18] as our baseline model, i.e., “Ours w/o HP w/o CM”. It is worth noting that our baseline model significantly improves the storage efficiency compared with Scaffold-GS [20] and even the latest SOTA methods. Both the proposed anchor-level context model and hyperprior feature for anchors significantly improve the compression rate compared with our strong baseline model, reducing the file size by 21% and 10.17%, respectively. Besides, using them together can further boost the performance with storage savings of 26.1% and 92.5% compared with the baseline we introduced above and Scaffold-GS [20] respectively.

Table 3: The ablation study of our method w/ and w/o reusing anchors from coarser levels, i.e., anchor forward technique, measured on BungeeNerf [32] dataset.
<table><tr><td></td><td>Size (MB)</td><td>PSNR</td><td>SSIM</td><td>LPIPS</td></tr><tr><td>Ours w/o dividing into levels</td><td>14.73</td><td>26.91</td><td>0.867</td><td>0.222</td></tr><tr><td>Ours w/o reusing anchors</td><td>15.54</td><td>26.91</td><td>0.862</td><td>0.230</td></tr><tr><td>Ours</td><td>13.80</td><td>26.89</td><td>0.867</td><td>0.222</td></tr></table>

Table 4: The storage cost of each component and rending qualities of our method and baselines evaluated on the scene rome in BungeeNeRF [32] dataset. “w/ APC” represents using anchor position coding, i.e., using the hyperprior features to code the anchor positions. (The encoding/decoding time is measured on an RTX3090.)
<table><tr><td rowspan="2"></td><td rowspan="2">Number of Anchors (K)</td><td colspan="7">Storage Cost (MB)</td><td colspan="2">Fidelity</td><td colspan="2">Speed (s)</td></tr><tr><td>Hyper</td><td>Position</td><td>Feature</td><td>Scaling</td><td>Offset</td><td>Mask</td><td>MLPs</td><td>Total</td><td>PSNR SSIM</td><td></td><td>Encode Decode</td></tr><tr><td>Scaffold-GS [20]</td><td>61.9</td><td>N/A</td><td>7.08</td><td>75.16</td><td>14.18</td><td>70.88</td><td>2.362</td><td>0.047</td><td>186.7</td><td>26.25 0.872</td><td>N/A</td><td>N/A</td></tr><tr><td>Ours (w/ APC)</td><td>52.3</td><td>1.026</td><td>1.954</td><td>5.708</td><td>1.603</td><td>2.556</td><td>0.452</td><td>0.320</td><td>13.62</td><td>26.38 0.871</td><td>41.33</td><td>51.58</td></tr><tr><td>Ours</td><td>52.5</td><td>0.778</td><td>2.543</td><td>5.808</td><td>1.586</td><td>2.563</td><td>0.452</td><td>0.316</td><td>14.06</td><td>26.38 0.871</td><td>20.40</td><td>17.85</td></tr></table>

Ablation of anchor forward. A main difference between the proposed method and existing works for Level-of-Detail (LOD) techniques [28] is that the proposed method can reuse the anchors of different levels, i.e., anchor forward in Fig. 2 (b). For example, the anchors from different levels in [28] are stored separately. In contrast, the anchors from coarser levels are used in the final level (level 0) in our method, i.e., in an autoregressive manner. To verify the effectiveness of the proposed method that reuses the anchors in coarser levels, we do an ablation study in Table 3. As shown in the table, the model w/o reusing anchors of coarser levels to the finest level leads to serious redundancy, even slightly worse than the model w/o dividing anchors into different levels. This demonstrates the effectiveness of the proposed anchor forward technique for the anchor-level context model.

Discussion on compressing anchor positions. One can utilize the hyperprior feature z to predict the distribution of anchor positions and the anchor position can thereby be compressed using entropy coding. However, we find that the precision of the anchor position is essential to the performance of the model and an adaptive quantization strategy leads to serious performance degradation. While a fixed quantization width is feasible and can retain the fidelity performance while effectively compressing the size of anchors, it leads to a greatly increased number of symbols that greatly decreases the coding speed. Since the anchor position only occupies a small portion of bitstreams as shown in Table 4, we do not encode anchors into bitstreams in all the experiments.

Analysis of inference and decoding time. The rendering speed after decompression is the same as or even faster than Scaffold-GS [20] when the number of anchors is the same since we use the same data structure. However, as shown in Table 4, we can achieve higher rendering quality with fewer anchors due to the use of masking loss [18] therefore achieving faster rendering speed. For the decoding time, while the proposed method involves autoregressive coding, which is usually very slow in image compression tasks [21] due to its serial characteristics, it adds neglectable overhead to our method in both training and decompression compared to other entropy-coding-based 3DGS compression methods, such as HAC [5]. This is because, unlike autoregressive coding in image compression that predicts pixels/latent features one by one, introducing a loop of at least thousands of operations, we perform autoregressive coding group by group, introducing only a loop of 3 iterations. Additionally, there is no overlap of anchors among the coding of different levels, so the overall number of anchors to be processed remains the same as without dividing into levels.

## 6 Conclusion

In this work, we introduce a pioneer study into utilizing the anchor-level context model in the compression of 3D Gaussian splatting models. We divide anchors into different levels and the anchors from coarser levels are first coded and then used to predict anchors that are not coded yet. Additionally, a hyperprior feature is used for each anchor that further reduces the channel-wised redundancy. Besides, we demonstrate that utilizing the proposed anchor forward technique, i.e., directly reusing the anchors from coarse levels to the final level, can achieve better performance than just using anchors of coarse levels as a prior. Extensive experiments demonstrate that the proposed methods achieve better performance than SOTA and concurrent works.

## References

[1] J. Ballé, D. Minnen, S. Singh, S. J. Hwang, and N. Johnston. Variational image compression with a scale hyperprior. In International Conference on Learning Representations, 2018.

[2] J. T. Barron, B. Mildenhall, M. Tancik, P. Hedman, R. Martin-Brualla, and P. P. Srinivasan. Mip-nerf: A multiscale representation for anti-aliasing neural radiance fields. In Proceedings of the IEEE/CVF International Conference on Computer Vision, pages 5855–5864, 2021.

[3] J. T. Barron, B. Mildenhall, D. Verbin, P. P. Srinivasan, and P. Hedman. Mip-nerf 360: Unbounded anti-aliased neural radiance fields. In Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition, pages 5470–5479, 2022.

[4] A. Chen, Z. Xu, A. Geiger, J. Yu, and H. Su. Tensorf: Tensorial radiance fields. In European Conference on Computer Vision, pages 333–350. Springer, 2022.

[5] Y. Chen, Q. Wu, J. Cai, M. Harandi, and W. Lin. Hac: Hash-grid assisted context for 3d gaussian splatting compression. arXiv preprint arXiv:2403.14530, 2024.

[6] K. Deng, A. Liu, J.-Y. Zhu, and D. Ramanan. Depth-supervised nerf: Fewer views and faster training for free. In Proceedings ofthe IEEE/CVF Conference on Computer Vision and Pattern Recognition, pages 12882–12891, 2022.

[7] Z. Fan, K. Wang, K. Wen, Z. Zhu, D. Xu, and Z. Wang. Lightgaussian: Unbounded 3d gaussian compression with 15x reduction and 200+ fps. arXiv preprint arXiv:2311.17245, 2023.

[8] S. Fridovich-Keil, G. Meanti, F. R. Warburg, B. Recht, and A. Kanazawa. K-planes: Explicit radiance fields in space, time, and appearance. In Proceedings ofthe IEEE/CVF Conference on Computer Vision and Pattern Recognition, pages 12479–12488, 2023.

[9] S. Fridovich-Keil, A. Yu, M. Tancik, Q. Chen, B. Recht, and A. Kanazawa. Plenoxels: Radiance fields without neural networks. In Proceedings ofthe IEEE/CVF Conference on Computer Vision and Pattern Recognition, pages 5501–5510, 2022.

[10] Q. Gao, Q. Xu, H. Su, U. Neumann, and Z. Xu. Strivec: Sparse tri-vector radiance fields. In Proceedings of the IEEE/CVF International Conference on Computer Vision, pages 17569–17579, 2023.

[11] S. Girish, K. Gupta, and A. Shrivastava. Eagles: Efficient accelerated 3d gaussians with lightweight encodings. arXiv preprint arXiv:2312.04564, 2023.

[12] S. Girish, A. Shrivastava, and K. Gupta. Shacira: Scalable hash-grid compression for implicit neural representations. In Proceedings of the IEEE/CVF International Conference on Computer Vision, pages 17513–17524, 2023.

[13] K. Han and W. Xiang. Multiscale tensor decomposition and rendering equation encoding for view synthesis. In Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition, pages 4232–4241, 2023.

[14] P. Hedman, J. Philip, T. Price, J.-M. Frahm, G. Drettakis, and G. Brostow. Deep blending for free-viewpoint image-based rendering. ACM Transactions on Graphics (ToG), 37(6):1–15, 2018.

[15] B. Kerbl, G. Kopanas, T. Leimkühler, and G. Drettakis. 3d gaussian splatting for real-time radiance field rendering. ACM Transactions on Graphics, 42(4):1–14, 2023.

[16] A. Knapitsch, J. Park, Q.-Y. Zhou, and V. Koltun. Tanks and temples: Benchmarking large-scale scene reconstruction. ACM Transactions on Graphics (ToG), 36(4):1–13, 2017.

[17] C. Lassner and M. Zollhofer. Pulsar: Efficient sphere-based neural rendering. In Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition, pages 1440–1449, 2021.

[18] J. C. Lee, D. Rho, X. Sun, J. H. Ko, and E. Park. Compact 3d gaussian representation for radiance field. In Proceedings ofthe IEEE/CVF Conference on Computer Vision and Pattern Recognition, 2024.

[19] T. Lu, M. Yu, L. Xu, Y. Xiangli, L. Wang, D. Lin, and B. Dai. Scaffold-gs: Structured 3d gaussians for view-adaptive rendering. arXiv preprint arXiv:2312.00109, 2023.

[20] T. Lu, M. Yu, L. Xu, Y. Xiangli, L. Wang, D. Lin, and B. Dai. Scaffold-gs: Structured 3d gaussians for view-adaptive rendering. In Proceedings ofthe IEEE/CVF Conference on Computer Vision and Pattern Recognition, 2024.

[21] F. Mentzer, E. Agustsson, M. Tschannen, R. Timofte, and L. Van Gool. Conditional probability models for deep image compression. In Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition, pages 4394–4402, 2018.

[22] B. Mildenhall, P. P. Srinivasan, M. Tancik, J. T. Barron, R. Ramamoorthi, and R. Ng. Nerf: Representing scenes as neural radiance fields for view synthesis. Communications ofthe ACM, 65(1):99–106, 2021.

[23] W. Morgenstern, F. Barthel, A. Hilsmann, and P. Eisert. Compact 3d scene representation via self-organizing gaussian grids. arXiv preprint arXiv:2312.13299, 2023.

[24] T. Müller, A. Evans, C. Schied, and A. Keller. Instant neural graphics primitives with a multiresolution hash encoding. ACM Transactions on Graphics (ToG), 41(4):1–15, 2022.

[25] K. Navaneet, K. P. Meibodi, S. A. Koohpayegani, and H. Pirsiavash. Compact3d: Compressing gaussian splat radiance field models with vector quantization. arXiv preprint arXiv:2311.18159, 2023.

[26] S. Niedermayr, J. Stumpfegger, and R. Westermann. Compressed 3d gaussian splatting for accelerated novel view synthesis. Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition, 2024.

[27] C. Reiser, S. Peng, Y. Liao, and A. Geiger. Kilonerf: Speeding up neural radiance fields with thousands of tiny mlps. In Proceedings of the IEEE/CVF international conference on computer vision, pages 14335–14345, 2021.

[28] K. Ren, L. Jiang, T. Lu, M. Yu, L. Xu, Z. Ni, and B. Dai. Octree-gs: Towards consistent real-time rendering with lod-structured 3d gaussians. arXiv preprint arXiv:2403.17898, 2024.

[29] D. Rho, B. Lee, S. Nam, J. C. Lee, J. H. Ko, and E. Park. Masked wavelet representation for compact neural radiance fields. In Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition, pages 20680–20690, 2023.

[30] T. Takikawa, A. Evans, J. Tremblay, T. Müller, M. McGuire, A. Jacobson, and S. Fidler. Variable bitrate neural fields. In ACM SIGGRAPH 2022 Conference Proceedings, pages 1–9, 2022.

[31] A. Van den Oord, N. Kalchbrenner, L. Espeholt, O. Vinyals, A. Graves, et al. Conditional image generation with pixelcnn decoders. Advances in neural information processing systems, 29, 2016.

[32] Y. Xiangli, L. Xu, X. Pan, N. Zhao, A. Rao, C. Theobalt, B. Dai, and D. Lin. Bungeenerf: Progressive neural radiance field for extreme multi-scale scene rendering. In European conference on computer vision, pages 106–122. Springer, 2022.

[33] R. Yang, Z. Zhu, Z. Jiang, B. Ye, X. Chen, Y. Zhang, Y. Chen, J. Zhao, and H. Zhao. Spectrally pruned gaussian fields with neural compensation. arXiv preprint arXiv:2405.00676, 2024.

[34] Q. Zhang, S.-H. Baek, S. Rusinkiewicz, and F. Heide. Differentiable point-based radiance fields for efficient view synthesis. In SIGGRAPH Asia 2022 Conference Papers, pages 1–12, 2022.

[35] R. Zhang, P. Isola, A. A. Efros, E. Shechtman, and O. Wang. The unreasonable effectiveness of deep features as a perceptual metric. In CVPR, 2018.

## A Appendix / supplemental material

## A.1 Broader impacts

The social impacts of our work are mainly in three folds:

1. Accessibility: This work contributes to making advanced 3DGS [15, 20] models more accessible to a wider audience. The reduced size of the 3DGS representation means that it can be more easily stored, transmitted, and processed on various devices, potentially democratizing access to high-quality rendering capabilities.

2. Applications: Improved compression techniques for 3DGS could enhance various applications across industries, including virtual reality, gaming, medical imaging, and architectural visualization. These advancements may lead to more immersive experiences, better medical diagnostics, and more efficient design workflows.

3. Open Access: The commitment to releasing the code fosters transparency and collaboration within the research community. Open access to the code allows other researchers and practitioners to build upon this work, accelerating innovation in the field of view synthesis and compression.

We do not find serious negative impacts since our work is only for compression. There is no concerns regarding the misuse of our models or generating fake data.

## A.2 Limitations

A main and inevitable limitation of the proposed method is that the entropy coding process introduces extra computational costs to estimate the entropy of the anchor features during training encoding/decoding when saving/loading the 3D scene. For example, it requires extra time to decode the data of 3D scenes from the bitstream, making it challenging to start rendering at once when clicking the file.

## A.3 More experimental details and results

We report the detailed comparison of our method w/ and w/o using the coding of anchor position in Table 5. To evaluate the performance among different rate-distortion (RD) tradeoffs, we utilize different $\lambda _ { e } ,$ i.e., a larger λ leads to a smaller model size. For a fair comparison, we use the same normalization of the hyper-parameter $\lambda _ { e }$ as [5] by additionally utilizing the dimension of anchor features as the divisor so that the same $\lambda _ { e }$ can lead to the similar bias towards the RD tradeoffs. The detailed results of each scene with different $\lambda _ { e }$ are reported in Table 6, Table 8, Table 7, and Table 9.

Table 5: Quantitative results of the effect of anchor positon coding on our method. For our approach, we give two results of different size and fidelity tradeoffs by adjusting $\lambda _ { e } .$ A smaller $\lambda _ { e }$ results in a larger size but improved fidelity, and vice versa.
<table><tr><td>Datasets methods</td><td>Mip-NeRF360 [3] psnr↑ ssim↑ lpips↓ size↓</td><td></td><td>Tank&amp;Temples [16] psnr↑ ssim↑ lpips↓ size↓ |psnr↑ ssim↑ lpips↓ size↓</td><td>DeepBlending [14]</td><td></td><td>BungeeNeRF [32] psnr↑ ssim↑ lpips↓ size↓</td><td></td></tr><tr><td colspan="8">w/ encoding anchors</td></tr><tr><td>Ours (low-rate) Ours (high-rate)</td><td>27.61 0.809</td><td>0.23611.32</td><td>24.16 0.851 0.185 6.91</td><td>30.11 0.907</td><td>0.269 3.31</td><td>26.890.867</td><td>0.222 13.80</td></tr><tr><td></td><td>27.860.813 0.23021.07</td><td>24.290.8550.17811.47</td><td></td><td>30.42 0.910</td><td>0.261 6.40</td><td>27.150.876</td><td>0.202 25.23</td></tr><tr><td colspan="8"></td></tr><tr><td>Ours (low-rate)</td><td>27.62 0.808 0.237 12.68|24.20 0.852 0.184 7.05 |30.11 0.907 0.265 3.45</td><td></td><td>w/o encoding anchors</td><td></td><td></td><td></td><td></td></tr><tr><td>Ours (high-rate)</td><td>27.75 0.811 0.23118.41</td><td></td><td></td><td>24.29 0.855 0.176 11.80|30.39 0.909 0.258 6.60</td><td></td><td>26.90 0.866 0.222 14.00 27.150.8750.20521.80</td><td></td></tr></table>

Table 6: Per-scene results of our method on BungeeNerf [32] dataset.
<table><tr><td></td><td>Scene</td><td>Size</td><td>PSNR</td><td>SSIM</td><td>LPIPS</td></tr><tr><td rowspan="7">low-rate  $( \lambda = 0 . 0 0 4 )$ </td><td>rome</td><td>13.9631</td><td>25.9751</td><td>0.8669</td><td>0.2143</td></tr><tr><td>quebec</td><td>11.5909</td><td>30.1941</td><td>0.9337</td><td>0.1669</td></tr><tr><td>pompidou</td><td>15.2258</td><td>25.4676</td><td>0.8469</td><td>0.2446</td></tr><tr><td>hollywood</td><td>13.5183</td><td>24.5154</td><td>0.7772</td><td>0.3164</td></tr><tr><td>bilbao</td><td>13.1537</td><td>28.0842</td><td>0.8877</td><td>0.1932</td></tr><tr><td>amsterdam</td><td>16.5549</td><td>27.1694</td><td>0.8842</td><td>0.1956</td></tr><tr><td>Average</td><td>14.0011</td><td>26.9010</td><td>0.8661</td><td>0.2218</td></tr><tr><td rowspan="8">high-rate  $( \lambda = 0 . 0 0 1 )$ </td><td>rome</td><td>21.7033</td><td>26.6297</td><td>0.8825</td><td>0.1929</td></tr><tr><td>quebec</td><td>18.1517</td><td>30.5271</td><td>0.9400</td><td>0.1510</td></tr><tr><td>pompidou</td><td>23.4748</td><td>25.6218</td><td>0.8546</td><td>0.2330</td></tr><tr><td>hollywood</td><td>20.7082</td><td>24.7170</td><td>0.7876</td><td>0.3002</td></tr><tr><td>bilbao</td><td>20.7686</td><td>27.9842</td><td>0.8928</td><td>0.1770</td></tr><tr><td>amsterdam</td><td>26.0079</td><td>27.3979</td><td>0.8949</td><td>0.1754</td></tr><tr><td>Average</td><td>21.8024</td><td>27.1463</td><td>0.8754</td><td>0.2049</td></tr><tr><td></td><td></td><td></td><td></td><td></td></tr></table>

Table 7: Per-scene results of our method on DeepBlending [14] dataset.
<table><tr><td></td><td>Scene</td><td>Size</td><td>PSNR</td><td>SSIM</td><td>LPIPS</td></tr><tr><td rowspan="3">low-rate  $( \lambda = 0 . 0 0 4 )$ </td><td>drjohnson</td><td>3.94</td><td>29.68</td><td>0.906</td><td>0.261</td></tr><tr><td>playroom</td><td>2.96</td><td>30.53</td><td>0.907</td><td>0.269</td></tr><tr><td>Average</td><td>3.45</td><td>30.11</td><td>0.907</td><td>0.265</td></tr><tr><td rowspan="3">high-rate  $( \lambda = 0 . 0 0 0 5 )$ </td><td>drjohnson</td><td>7.80</td><td>29.86</td><td>0.909</td><td>0.249</td></tr><tr><td>playroom</td><td>5.41</td><td>30.93</td><td>0.910</td><td>0.268</td></tr><tr><td>Average</td><td>6.60</td><td>30.39</td><td>0.909</td><td>0.258</td></tr></table>

Table 8: Per-scene results of our method on Tank&Template [16] dataset.
<table><tr><td></td><td>Scene</td><td>Size</td><td>PSNR</td><td>SSIM</td><td>LPIPS</td></tr><tr><td rowspan="3">low-rate  $( \lambda = 0 . 0 0 4 )$ </td><td>train</td><td>6.39</td><td>22.40</td><td>0.818</td><td>0.217</td></tr><tr><td>truck</td><td>7.72</td><td>26.00</td><td>0.885</td><td>0.150</td></tr><tr><td>Average</td><td>7.05</td><td>24.20</td><td>0.852</td><td>0.184</td></tr><tr><td rowspan="3">high-rate  $( \lambda = 0 . 0 0 0 5 )$ </td><td>train</td><td>10.55</td><td>22.53</td><td>0.823</td><td>0.208</td></tr><tr><td>truck</td><td>13.06</td><td>26.05</td><td>0.888</td><td>0.143</td></tr><tr><td>Average</td><td>11.80</td><td>24.29</td><td>0.855</td><td>0.176</td></tr></table>

Table 9: Per-scene results of our method on the Mip-NeRF360 [3] dataset.
<table><tr><td></td><td>Scene</td><td>Size</td><td>PSNR</td><td>SSIM</td><td>LPIPS</td></tr><tr><td rowspan="2">low-rate (λ = 0.004)</td><td>bicycle bonsai counter flowers garden</td><td>21.82 7.17 6.30 16.71</td><td>25.08 32.67 29.38 21.31</td><td>0.738 0.946 0.912 0.576</td><td>0.271 0.186 0.197 0.377</td></tr><tr><td>kitchen room stump treehill Average</td><td>18.78 7.00 4.50 14.86 17.00 12.68</td><td>27.32 31.28 31.71 26.58 23.29 27.62</td><td>0.845 0.925 0.923 0.762 0.647 0.808</td><td>0.148 0.131 0.207 0.268 0.349 0.237</td></tr><tr><td>high-rate (λ = 0.0005)</td><td>bicycle bonsai counter flowers garden kitchen room stump treehill Average</td><td>38.09 12.43 10.67 28.27 31.26 12.44 8.09 24.22 28.78 21.58</td><td>24.97 32.93 29.60 21.18 27.39 31.69 32.03 26.56 23.09 27.72</td><td>0.740 0.951 0.916 0.571 0.851 0.931 0.928 0.761 0.645 0.811</td><td>0.263 0.182 0.190 0.378 0.136 0.123 0.196 0.263 0.346 0.231</td></tr></table>