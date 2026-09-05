# Depth Anything V2

Lihe Yang<sup>1</sup> Bingyi Kang<sup>2†</sup> Zilong Huang<sup>2</sup> Zhen Zhao Xiaogang Xu Jiashi Feng<sup>2</sup> Hengshuang Zhao<sup>1‡</sup>

<sup>1</sup>HKU <sup>2</sup>TikTok <sup>†</sup>project lead <sup>‡</sup>corresponding author

https://depth-anything-v2.github.io

![](images/e92414322d0ccb211d2129c4f69668a2598a431bf7dc02a50ff88b752b48cfb7.jpg)  
Figure 1: Depth Anything V2 significantly outperforms V1 [89] in robustness and fine-grained details. Compared with SD-based models [31, 25], it enjoys faster inference speed, fewer parameters, and higher depth accuracy. Please refer to Figure 13 and Figure 14 for more qualitative comparisons with V1 and Marigold.

## Abstract

This work presents Depth Anything V2. Without pursuing fancy techniques, we aim to reveal crucial findings to pave the way towards building a powerful monocular depth estimation model. Notably, compared with V1 [89], this version produces much finer and more robust depth predictions through three key practices: 1) replacing all labeled real images with synthetic images, 2) scaling up the capacity of our teacher model, and 3) teaching student models via the bridge of large-scale pseudo-labeled real images. Compared with the latest models [31] built on Stable Diffusion, our models are significantly more efficient (more than 10× faster) and more accurate. We offer models of different scales (ranging from 25M to 1.3B params) to support extensive scenarios. Benefiting from their strong generalization capability, we fine-tune them with metric depth labels to obtain our metric depth models. In addition to our models, considering the limited diversity and frequent noise in current test sets, we construct a versatile evaluation benchmark with precise annotations and diverse scenes to facilitate future research.

![](images/e9935599b331d3532a1164d215aa96f919d47f0e3911cfd3d56f0e49d28ba2d9.jpg)  
Image

![](images/6a75ed7058ab5e65acead22cd33cb68c1ed1a44cef5b1e181cad3707604cab12.jpg)  
Marigold [31]

![](images/d0b3bf184e1b6b498e3640f081be38a14a854a284fac99c3e5c88ce99f583be3.jpg)  
Depth Anything V1 [89]

Figure 2: Robustness (1st row, the misleading room layout) of Depth Anything V1 and Fine-grained detail (2nd row, the thin basketball net) of Marigold.
<table><tr><td>Preferable Properties</td><td>Fine Detail</td><td>Transparent Objects</td><td>Reflections</td><td>Complex Scenes</td><td>Efficiency</td><td>Transferability</td></tr><tr><td>Marigold [31]</td><td>√</td><td>√</td><td>√</td><td>X</td><td>X</td><td>X</td></tr><tr><td>Depth Anything V1 [89]</td><td>X</td><td>X</td><td>X</td><td>V</td><td>√</td><td>√</td></tr><tr><td>Depth Anything V2 (Ours)</td><td>J</td><td>L</td><td>L</td><td>L</td><td>J</td><td>L</td></tr></table>

Table 1: Preferable properties of a powerful monocular depth estimation model.

## 1 Introduction

Monocular depth estimation (MDE) is gaining increasing attention, due to its fundamental role in widespread downstream tasks. Precise depth information is not only favorable in classical applications, such as 3D reconstruction [47, 32, 93], navigation [82], and autonomous driving [80], but is also preferable in modern scenarios, e.g., AI-generated content, including images [99], videos [39], and 3D scenes [87, 64, 68]. Therefore, there have been numerous MDE models [56, 7, 6, 94, 26, 38, 31, 89, 88, 25, 20, 52, 28] emerging recently, which are all capable of addressing open-world images.

From the aspect of model architecture, these works can be divided into two groups. One group [7, 6, 89, 28] is based on discriminative models, e.g., BEiT [4] and DINOv2 [50], while the other [31, 20, 25] is based on generative models, e.g., Stable Diffusion (SD) [59]. In Figure 2, we compare two representative works from the two categories respectively: Depth Anything [89] as a discriminative model and Marigold [31] as a generative model. It can be easily observed that Marigold is superior in modeling the details, while Depth Anything produces more robust predictions for complex scenes. Moreover, as summarized in Table 1, Depth Anything is more efficient and lightweight than Marigold, with different scales to choose from. Meantime, however, Depth Anything is vulnerable to transparent objects and reflections, which are the strengths of Marigold.

In this work, taking all these factors into account, we aim to build a more capable foundation model for monocular depth estimation that can achieve all the strengths listed in Table 1:

• produce robust predictions for complex scenes, including but not limited to complex layouts, transparent objects (e.g., glass), reflective surfaces (e.g., mirrors, screens) [15], etc.

• contain fine details (comparable to the details of Marigold) in the predicted depth maps, including but not limited to thin objects (e.g., chair legs) [42], small holes, etc.

• provide varied model scales and inference efficiency to support extensive applications [82].

• be generalizable enough to be transferred (i.e., fine-tuned) to downstream tasks, e.g., Depth Anything V1 serves as the pre-trained model for all the leading teams in the 3rd MDEC<sup>1</sup> [72].

Since the nature of MDE is a discriminative task, we start from Depth Anything V1 [89], aiming to maintain its strengths and rectify its weaknesses. Intriguingly, we will demonstrate that, to achieve such a challenging goal, no fancy or sophisticated techniques need to be developed. The most critical part is still data. It is indeed the same as the data-driven motivation of V1, which harnesses large-scale unlabeled data to speed up data scaling-up and increase the data coverage. In this work, we instead will first revisit its labeled data design, and then highlight the key role of unlabeled data.

![](images/424634515e0e14e4b81f5755b012576752eb6ac98250be02ef35c126835055e4.jpg)

![](images/1644f96355beb18bae7dbbdcd5a95d8aadf4d41e788199895cea0a2bbdcf1701.jpg)  
(a) Label noise in transparent object (depth sensor)

![](images/be618654ce300dd3dd931d2657ab6f3b8a7955013209dec6c66f06e8e624cb66.jpg)

![](images/5eddf3de85d7d563a43cd31725b6d281ba0d26ce2075555d2efd1c2d78d8c433.jpg)  
(b) Label noise in repetitive pattern (stereo matching)

![](images/7b07d7939d75aacf69c3905a3d13d32467a54afeeeb7ce422cc80859aedb2c37.jpg)

![](images/1c514090ccaea947ed9ceae0f025a89b2f6ca43acb67d066fd41d7324d2e1882.jpg)  
(c) Label noise in dynamic objects (SfM)

![](images/580cc2f02c7dfa697d0033347190075203198026272bb4e6c946c32854eca50c.jpg)

![](images/59bc3aabcaa91d697db6d5aa316cf59097718ac22193ef36a8f7ec306e719060.jpg)  
(d) Caused errors in model prediction  
Figure 3: Various noise in “GT” depth labels (a: NYU-D [70], b: HRWSI [83], c: MegaDepth [37]) and prediction errors in correspondingly trained models (d). Black regions are ignored during training.

We first present three key findings below. We will clarify them in detail in the following three sections.

Q1 [Section 2]: Whether the coarse depth ofMiDaS or Depth Anything comefrom the discriminative modeling itself? Is it a must to adopt the heavy diffusion-based modeling mannerforfine details? A1: No, efficient discriminative models can also produce extremely fine details. The most critical modification is replacing all labeled real images with precise synthetic images.

Q2 [Section 3]: Why do most prior works still stick to real images, if as A1 mentioned, synthetic images are already clearly superior to real images?

A2: Synthetic images have their drawbacks, which are not trivial to address in previous paradigms.

Q3 [Section 4]: How to avoid the drawbacks of synthetic images and also amplify its advantages? A3: Scale up the teacher model that is solely trained on synthetic images, and then teach (smaller) student models via the bridge of large-scale pseudo-labeled real images.

After the explorations, we successfully build a more capable MDE foundation model. However, we find current test sets [70] are too noisy to reflect the true strengths of MDE models. Thus, we further construct a versatile evaluation benchmark with precise annotations and diverse scenes (Section 6).

## 2 Revisiting the Labeled Data Design of Depth Anything V1

Building on the pioneering work of MiDaS [56, 7] in zero-shot MDE, recent studies tend to construct larger-scale training datasets in an effort to enhance estimation performance. Notably, Depth Anything V1 [89], Metric3D V1 [94] and V2 [28], as well as ZeroDepth [26], have amassed 1.5M, 8M, 16M, and 15M labeled images from various sources for training, respectively. However, few studies have critically examined this trend: is such a huge amount oflabeled images truly advantageous?

Before answering it, let us first dig into the potentially overlooked drawbacks of real labeled images.

Two disadvantages of real labeled data. 1) Label noise, i.e., inaccurate labels in depth maps. Stemming from the limitations inherent in various collection procedures, real labeled data inevitably contain inaccurate estimations. Such inaccuracies can arise from various factors, such as the inability of depth sensors to accurately capture the depth of transparent objects (Figure 3a), the vulnerability of stereo matching algorithms to textureless or repetitive patterns (Figure 3b), and the susceptible nature of SfM methods in handling dynamic objects or outliers (Figure 3c). 2) Ignored details. These real datasets often overlook certain details in their depth maps. As depicted in Figure 4a, the depth representation of the tree and chair is notably coarse. These datasets struggle to provide detailed supervision at object boundaries or within thin holes, resulting in over-smoothed depth predictions, as seen in the middle of Figure 4c. Hence, these noisy labels are so unreliable that the learned models make similar mistakes (Figure 3d). For example, MiDaS and Depth Anything V1 obtain poor scores of 25.9% and 53.5% respectively in the Transparent Surface Challenge [54] (more details in Table 12: our V2 achieves a competitive score of 83.6% in a zero-shot manner).

![](images/b7e9e3f87bf1b74e487de558758b588c686a6379f9d03e2fd94cf64660a7f375.jpg)

![](images/2cbc221241626c8e18c4d5d5d55b55f99d09d250cff03eaefc47feb2f8451928.jpg)

![](images/de8f20372cf4f522e2cb45c61014ac6a19ff6ae04b515073c1820c1f98dbc1de.jpg)

![](images/80707d9c8cb5e6d8e7422da39e09d13c972ebebf00d228fc76066902f3e30814.jpg)

(a) Coarse depth of real data (HRWSI [83], DIML [14]) (b) Depth of synthetic data (Hypersim [58], vKITTI [9])  
![](images/80f2647cb59cd7c182400bf3488af49872c95b5b5cfb802d28f05870c6db9651.jpg)

![](images/5f68101f242c80e3cc30aaca5fca22e31f1df2df73b508720805f61fceb6595e.jpg)

![](images/69f0fa66027b06b59216650f8213e63fa64771affa52856f0204890438446a5e.jpg)  
(c) Predictions of models trained on labeled real images (middle) and synthetic images (right)  
Figure 4: Depth labels of real images (a) and synthetic images (b), and the corresponding model predictions (c). The labels of synthetic images are highly precise, and so are their trained models.

To overcome the above problems, we decide to change our training data and seek images with substantially better annotation. Inspired by several recent SD-based studies [31, 20, 25], that exclusively utilize synthetic images with complete depth information for training, we extensively check the label quality of synthetic images and note their potential to mitigate the drawbacks discussed above.

Advantages of synthetic images. Their depth labels are highly precise in two folds. 1) All fine details (e.g., boundaries, thin holes, small objects, etc.) are correctly labeled. As demonstrated in Figure 4b, even all thin mesh structures and leaves are annotated with true depth. 2) We can obtain the actual depth of challenging transparent objects and reflective surfaces, e.g., the vase on the table in Figure 4b. In a word, the depth of synthetic images is truly “GT”. In the right side of Figure 4c, we show the fine-grained prediction of a MDE model trained on synthetic images. Moreover, we can quickly enlarge synthetic training images by collecting from graphics engines [58, 63, 53], which would not cause any privacy or ethical concerns, as compared to real images.

## 3 Challenges in Using Synthetic Data

If synthetic data are so advantageous, why are real data still dominating MDE? In this section, we identify two limitations of synthetic images that hinder them from being easily used in reality.

Limitation 1. There exists distribution shift between synthetic and real images. Although current graphics engines strive for photorealistic effects, their style and color distributions still evidently differ from real images. Synthetic images are too “clean” in color and “ordered” in layout, while real images contain more randomness. For instance, when comparing the images in Figure 4a and 4b, we can immediately distinguish the synthetic ones. Such distribution shift makes models struggle to transfer from synthetic to real images, even if the two data sources share similar layouts [57, 9].

Limitation 2. Synthetic images have restricted scene coverage. They are iteratively sampled from graphics engines with pre-defined fixed scene types, e.g., “living room” and “street scene”. Consequently, despite the astonishing precision of Hypersim [58] or Virtual KITTI [9] (Figure 4b), we cannot expect models trained on them to generalize well in real-world scenes like “crowded people”. In contrast, some real datasets constructed from web stereo images (e.g., HRWSI [83]) or monocular videos (e.g., MegaDepth [37]), can cover extensive real-world scenes.

![](images/53363e08d59a0b5566f287f3371d623fb6be1da8b4ff96f5fb5880a616deeb44.jpg)  
Figure 5: Qualitative comparison of different vision encoders on synthetic-to-real transfer. Only DINOv2-G produces a satisfying prediction. For quantitative comparisons, please refer to Section B.6.

![](images/9691982a76bc759af65318705db51007f9d5bdcd0778b20ce45b12889ac5d64b.jpg)  
Figure 6: Failure cases of the most capable DINOv2-G model when purely trained on synthetic images. Left: the sky should be ultra far. Right: the depth of the head is not consistent with the body.

Therefore, synthetic-to-real transfer is non-trivial in MDE. To validate this claim, we conduct a pilot study to learning MDE models solely on synthetic images with four popular pre-trained encoders, including BEiT [4], SAM [33], SynCLR [75], and DINOv2 [50]. As illustrated in Figure 5, only DINOv2-G achieves satisfying results. All other model serials, as well as smaller DINOv2 models, suffer from severe generalization issues. This pilot study seems to give a straightforward solution to employing synthetic data in MDE, i.e., building on the largest DINOv2 encoder, and relying on its inherent generalization ability. However, this naive solution faces two problems. First, DINOv2-G frequently encounters failure cases when the patterns of real test images are rarely presented in synthetic training images. In Figure 6, we can clearly observe incorrect depth predictions for the sky (cloud) and the human head. Such failures can be expected as our synthetic training sets do not include diverse sky patterns or humans. Moreover, most applications cannot accommodate the resource-intensive DINOv2-G model (1.3B) in terms of storage and inference efficiency. Actually, the smallest model in Depth Anything V1 is used most widely due to its real-time speed.

To alleviate the generalization issue, some works [7, 89, 28] use a combined training set of real and synthetic images. Unfortunately, as shown in Section B.9, the coarse depth map of real images is destructive to fine-grained prediction. Another potential solution is to collect more synthetic images, which is unsustainable as creating graphic engines mimicking every real-world scenario is intractable. Therefore, a reliable solution is demanding in building MDE models with synthetic data. In this paper, we will close this gap and present a roadmap that solves the preciseness and robustness dilemma without any trade-offs, and applicable to any model scale.

## 4 Key Role of Large-Scale Unlabeled Real Images

Our solution is straightforward: incorporating unlabeled real images. Our most capable MDE model, based on DINOv2-G, is initially trained purely on high-quality synthetic images. Then it assigns pseudo depth labels on unlabeled real images. Lastly, our new models are solely trained with largescale and precisely pseudo-labeled images. Depth Anything V1 [89] has highlighted the importance of large-scale unlabeled real data. Here, in our special context of synthetic labeled images, we will demonstrate its indispensable role in more details from three perspectives.

Bridge the domain gap. As aforementioned, due to the distribution shift, directly transferring from synthetic training images to real test images is challenging. But if we can leverage extra real images as an intermediate learning target, the process will be more reliable. Intuitively, after explicitly training on pseudo-labeled real images, models can be more familiar with real-world data distribution. Compared with manually annotated images, our auto-generated pseudo labels are much more fine-grained and complete, as visualized in Figure 17.

![](images/e6bf1d44a51598ab09d876c62d51f448e4a144641352d177d93ccd602fd80675.jpg)  
Figure 7: Depth Anything V2. We first train the most capable teacher on precise synthetic images. Then, to mitigate the distribution shift and limited diversity of synthetic data, we annotate unlabeled real images with the teacher. Finally, we train student models on high-quality pseudo-labeled images.

Enhance the scene coverage. The diversity of synthetic images is limited, without including enough real-world scenes. Nevertheless, we can easily cover numerous distinct scenes by incorporating large-scale unlabeled images from public datasets. Moreover, synthetic images are indeed very redundant due to being repetitively sampled from pre-defined videos. In comparison, unlabeled real images are clearly distinguished and very informative. By training on sufficient images and scenes, models not only demonstrate stronger zero-shot MDE capability (as shown in Figure 6 “+ unlabeled real images”), but they can also serve as better pre-trained sources for downstream related tasks [72].

Transfer knowledge from the most capable model to smaller ones. We have shown in Figure 5, that smaller models cannot directly benefit from synthetic-to-real transfer by themselves. However, armed with large-scale unlabeled real images, they can learn to mimic the high-quality predictions of the most capable model, similar to knowledge distillation [27]. But differently, our distillation is enforced at the label level via extra unlabeled real data, instead of at the feature or logit level with original labeled data. This practice is safer because there is evidence showing feature-level distillation is not always beneficial, especially when the teacher-student scale gap is huge [48]. Finally, as supported in Figure 16, unlabeled images boost the robustness of our smaller models tremendously.

## 5 Depth Anything V2

## 5.1 Overall Framework

According to all the above analysis, our final pipeline to train Depth Anything V2 is clear (Figure 7). It consists of three steps:

• train a reliable teacher model based on DINOv2-G purely on high-quality synthetic images.

• produce precise pseudo depth on large-scale unlabeled real images.

• train final student models on pseudo-labeled real images for robust generalization (we will show the synthetic images are not necessary in this step).

We will release four student models, based on DINOv2 small, base, large, and giant, respectively.

## 5.2 Details

As shown in Table 7, we use five precise synthetic datasets (595K images) and eight large-scale pseudo-labeled real datasets (62M images) for training. Same as V1 [89], for each pseudo-labeled sample, we ignore its top-n-largest-loss regions during training, where n is set as 10%. We consider them as potentially noisy pseudo labels. Similarly, our models produce affine-invariant inverse depth<sup>2</sup>. We use two loss terms for optimization on labeled images: a scale- and shift-invariant loss $\mathcal { L } _ { s s i }$ and a gradient matching loss $\mathcal { L } _ { g m }$ . These two objective functions are not new, as they are proposed by MiDaS [56]. But differently, we find $\mathcal { L } _ { g m }$ is super beneficial to the depth sharpness when using synthetic images (Section B.7). On pseudo-labeled images, we follow V1 to add an additional feature alignment loss to preserve informative semantics from pre-trained DINOv2 encoders.

![](images/6934b528fcd9b21bf34f9bf4dee1da5cc1be2f87f1504550b233fff33814b636.jpg)  
Figure 8: Visualization of widely adopted but indeed noisy test benchmark [70]. As highlighted, the depth of the mirror and thin structures are incorrect (black pixels are ignored). In comparison, our model predictions are accurate. The noise will cause better models instead achieve lower scores.

![](images/1258dcd2ceb41a4b1a3fcc4ef543b5ed8e83bc19faacab5f44e4799a09f4fd37.jpg)  
(a) Annotation pipeline

![](images/df2e7f942fcb841585d6dded1bb68effa9935bc674484fa5c137e56e3c88eb5b.jpg)  
(b) Encompass 8 scenarios  
Figure 9: Our proposed evaluation benchmark DA-2K. (a) The annotation pipeline for relative depth between two points. Points are sampled based on SAM [33] mask predictions. Disagreed pairs among four depth models will be popped out for annotators to label. (b) Detail of our scenario coverage.

## 6 A New Evaluation Benchmark: DA-2K

## 6.1 Limitations in Existing Benchmarks

In Section 2, we demonstrated that commonly used real training sets have noisy depth labels. Here, we further argue that widely adopted test benchmarks are also noisy. Figure 8 illustrates incorrect annotations for mirrors and thin structures on NYU-D [70] despite using specialized depth sensors. Such frequent label noise makes the reported metrics of powerful MDE models not reliable anymore.

Apart from label noise, another drawback of these benchmarks is limited diversity. Most of them were originally proposed for a single scene. For example, NYU-D [70] focuses on a few indoor rooms, while KITTI [24] only contains several street scenes. Performance on these benchmarks may not reflect real-world reliability. Ideally, we expect MDE models can handle any unseen scenes robustly.

The last problem in these existing benchmarks is low resolution. They mostly provide images with a resolution of around 500×500. But with modern cameras, we usually require precise depth estimation for higher-resolution images, e.g., 1000×2000. It remains unclear whether the conclusions drawn from these low-resolution benchmarks can be safely transferred to high-resolution benchmarks.

## 6.2 DA-2K

Considering the above three limitations, we aim to construct a versatile evaluation benchmark for relative monocular depth estimation, that can 1) provide precise depth relationship, 2) cover extensive scenes, and 3) contain mostly high-resolution images for modern usage. Indeed, it is impractical for humans to annotate the depth of each pixel, especially for in-the-wild images. Thus, following DIW [11], we annotate sparse depth pairs for each image. Generally, given an image, we can select two pixels on it, and decide their relative depth between them (i.e., which pixel is closer).

Concretely, we employ two distinct pipelines to select pixel pairs. In the first pipeline, as shown in Figure 9a, we use SAM [33] to automatically predict object masks. Instead of using the masks, we leverage key points (pixels) that prompt out them. We randomly sample two key pixels and query four expert models ([89, 31, 20] and ours) to vote on their relative depth. If there is disagreement, the pair will be sent to human annotators to decide the true relative depth. Due to potential ambiguity, annotators can skip any pair. However, there may be cases where all models incorrectly predict challenging pairs, and they are not flagged. To address this, we introduce a second pipeline, where we carefully analyze images and manually identify challenging pairs.

<table><tr><td rowspan="2">Method</td><td rowspan="2">Encoder</td><td colspan="2">KITTI [24]</td><td colspan="2">NYU-D [70]</td><td colspan="2">Sintel [8]</td><td colspan="2">ETH3D [62]</td><td colspan="2">DIODE [76]</td></tr><tr><td>AbsRel</td><td> $\delta _ { 1 }$ </td><td>AbsRel</td><td> $\delta _ { 1 }$ </td><td>AbsRel</td><td> $\delta _ { 1 }$ </td><td>AbsRel</td><td> $\delta _ { 1 }$ </td><td>AbsRel</td><td> $\delta _ { 1 }$ </td></tr><tr><td>MiDaS V3.1 [7]</td><td>ViT-L</td><td>0.127</td><td>0.850</td><td>0.048</td><td>0.980</td><td>0.587</td><td>0.699</td><td>0.139</td><td>0.867</td><td>0.075</td><td>0.942</td></tr><tr><td rowspan="3">Depth Anything V1 [89]</td><td>ViT-S</td><td>0.080</td><td>0.936</td><td>0.053</td><td>0.972</td><td>0.464</td><td>0.739</td><td>0.127</td><td>0.885</td><td>0.076</td><td>0.939</td></tr><tr><td>ViT-B</td><td>0.080</td><td>0.939</td><td>0.046</td><td>0.979</td><td>0.432</td><td>0.756</td><td>0.126</td><td>0.884</td><td>0.069</td><td>0.946</td></tr><tr><td>ViT-L</td><td>0.076</td><td>0.947</td><td>0.043</td><td>0.981</td><td>0.458</td><td>0.760</td><td>0.127</td><td>0.882</td><td>0.066</td><td>0.952</td></tr><tr><td rowspan="4">Depth Anything V2</td><td>ViT-S</td><td>0.078</td><td>0.936</td><td>0.053</td><td>0.973</td><td>0.500</td><td>0.718</td><td>0.142</td><td>0.851</td><td>0.073</td><td>0.942</td></tr><tr><td>ViT-B</td><td>0.078</td><td>0.939</td><td>0.049</td><td>0.976</td><td>0.495</td><td>0.734</td><td>0.137</td><td>0.858</td><td>0.068</td><td>0.950</td></tr><tr><td>ViT-L</td><td>0.074</td><td>0.946</td><td>0.045</td><td>0.979</td><td>0.487</td><td>0.752</td><td>0.131</td><td>0.865</td><td>0.066</td><td>0.952</td></tr><tr><td>ViT-G</td><td>0.075</td><td>0.948</td><td>0.044</td><td>0.979</td><td>0.506</td><td>0.772</td><td>0.132</td><td>0.862</td><td>0.065</td><td>0.954</td></tr></table>

Table 2: Zero-shot relative depth estimation. Better: AbsRel ↓ , $\delta _ { 1 }$ ↑. Solely from the metrics, Depth Anything V2 is better than MiDaS, but merely comparable with V1. But indeed, the focus and strengths of our V2 (e.g., fine-grained details, robust to complex layouts, transparent objects, etc.) cannot be correctly reflected on these benchmarks. Similar results (i.e., better model but worse score) are also observed in [7, 28].
<table><tr><td rowspan="2">Method</td><td colspan="4">Community Models</td><td colspan="4">Depth Anything V2 (Ours)</td></tr><tr><td>Marigold [31]</td><td>Geowizard [20]</td><td>DepthFM [25]</td><td>Depth Anything V1 [89]</td><td>ViT-S</td><td>ViT-B</td><td>ViT-L</td><td>ViT-G</td></tr><tr><td>Accuracy (%)</td><td>86.8</td><td>88.1</td><td>85.8</td><td>88.5</td><td>95.3</td><td>97.0</td><td>97.1</td><td>97.4</td></tr></table>

Table 3: Performance on our proposed DA-2K evaluation benchmark, which encompasses eight representative scenarios. Even our most lightweight model is superior to all other community models.

To ensure preciseness, all annotations are triple-checked by the other two annotators. To ensure diversity, we first summarize eight important application scenarios of MDE (Figure 9b), and ask GPT-4 to produce diverse keywords related to each scenario. We then use these keywords to download corresponding images from Flickr. Finally, we annotate 1K images with 2K pixel pairs in total. Limited by space, please refer to Section C for details and comparisons with DIW [11].

Position of DA-2K. Despite the advantages, we do not expect DA-2K to replace current benchmarks. Accurate sparse depth is still far from the precise dense depth required for scene reconstruction. However, DA-2K can be considered a prerequisite for accurate dense depth. As such, we believe DA-2K can serve as a valuable supplement to existing benchmarks due to its extensive scene coverage and precision. It can also serve as a quick prior validation for users selecting community models for specific scenarios covered in DA-2K. Lastly, we believe it is also a potential testbed for the 3D awareness of future multimodal LLMs [41, 21, 3].

## 7 Experiment

## 7.1 Implementation details

Follow Depth Anything V1 [89], we use DPT [55] as our depth decoder, built on DINOv2 encoders. All images are trained at the resolution of 518×518 by resizing the shorter size to 518 followed by a random crop. When training the teacher model on synthetic images, we use a batch size of 64 for 160K iterations. In the third stage of training on pseudo-labeled real images, the model is trained with a batch size of 192 for 480K iterations. We use the Adam optimizer and set the learning rate of the encoder and the decoder as 5e-6 and 5e-5, respectively. In both training stages, we do not balance the training datasets, but simply concatenate them. The weight ratio of $\mathcal { L } _ { s s i }$ and $\mathcal { L } _ { g m }$ is set as 1:2.

## 7.2 Zero-Shot Relative Depth Estimation

Performance on conventional benchmarks. Since our model predicts affine-invariant inverse depth, for fairness, we compare with Depth Anything V1 [89] and MiDaS V3.1 [7] on five unseen test datasets. As shown in Table 2, our results are superior to MiDaS and comparable to V1 [89]. We are slightly inferior to V1 in metrics on two of the datasets. However, the plain metrics on these datasets are not the focus of this paper. This version aims to produce fine-grained predictions for thin structures and robust predictions for complex scenes, transparent objects, etc.. Improvement in these dimensions cannot be correctly reflected in current benchmarks.

Performance on our proposed benchmark DA-2K. As shown in Table 3, on our proposed benchmark with diverse scenes, even our smallest model is significantly better than other heavy SD-based models, $e . g .$ , Marigold [31] and Geowizard [20]. Our most capable model achieves 10.6% higher accuracy than Margold in terms of relative depth discrimination. Please refer to Table 14 for the comprehensive per-scenario performance of our models.

<table><tr><td rowspan="2">Method</td><td colspan="3">Higher is better ↑</td><td colspan="3">Lower is better ↓</td></tr><tr><td> $\delta _ { 1 }$ </td><td> $\delta _ { 2 }$ </td><td> $\delta _ { 3 }$ </td><td>AbsRel</td><td>RMSE</td><td>log10</td></tr><tr><td>AdaBins [5]</td><td>0.903</td><td>0.984</td><td>0.997</td><td>0.103</td><td>0.364</td><td>0.044</td></tr><tr><td>DPT [55]</td><td>0.904</td><td>0.988</td><td>0.998</td><td>0.110</td><td>0.357</td><td>0.045</td></tr><tr><td>P3Depth [51]</td><td>0.898</td><td>0.981</td><td>0.996</td><td>0.104</td><td>0.356</td><td>0.043</td></tr><tr><td>SwinV2 [44]</td><td>0.949</td><td>0.994</td><td>0.999</td><td>0.083</td><td>0.287</td><td>0.035</td></tr><tr><td>AiT [49]</td><td>0.954</td><td>0.994</td><td>0.999</td><td>0.076</td><td>0.275</td><td>0.033</td></tr><tr><td>VPD [100]</td><td>0.964</td><td>0.995</td><td>0.999</td><td>0.069</td><td>0.254</td><td>0.030</td></tr><tr><td>IEBins [67]</td><td>0.936</td><td>0.992</td><td>0.998</td><td>0.087</td><td>0.314</td><td>0.038</td></tr><tr><td>ZoeDepth [6]</td><td>0.951</td><td>0.994</td><td>0.999</td><td>0.077</td><td>0.282</td><td>0.033</td></tr><tr><td>Ours (ViT-S)</td><td>0.961</td><td>0.996</td><td>0.999</td><td>0.073</td><td>0.261</td><td>0.032</td></tr><tr><td>Ours (ViT-B)</td><td>0.977</td><td>0.997</td><td>1.000</td><td>0.063</td><td>0.228</td><td>0.027</td></tr><tr><td>Ours (ViT-L)</td><td>0.984</td><td>0.998</td><td>1.000</td><td>0.056</td><td>0.206</td><td>0.024</td></tr></table>

(a) NYU-D dataset

<table><tr><td rowspan="2">Method</td><td colspan="3">Higher is better ↑</td><td colspan="3">Lower is better ↓</td></tr><tr><td> $\delta _ { 1 }$ </td><td> $\delta _ { 2 }$ </td><td> $\delta _ { 3 }$ </td><td>AbsRel</td><td>RMSE</td><td>RMSE log</td></tr><tr><td>AdaBins [5]</td><td>0.964</td><td>0.995</td><td>0.999</td><td>0.058</td><td>2.360</td><td>0.088</td></tr><tr><td>P3Depth [51]</td><td>0.953</td><td>0.993</td><td>0.998</td><td>0.071</td><td>2.842</td><td>0.103</td></tr><tr><td>NeWCRFs [97]</td><td>0.974</td><td>0.997</td><td>0.999</td><td>0.052</td><td>2.129</td><td>0.079</td></tr><tr><td>SwinV2 [44]</td><td>0.977</td><td>0.998</td><td>1.000</td><td>0.050</td><td>1.966</td><td>0.075</td></tr><tr><td>NDDepth [66]</td><td>0.978</td><td>0.998</td><td>0.999</td><td>0.050</td><td>2.025</td><td>0.075</td></tr><tr><td>GEDepth [91]</td><td>0.976</td><td>0.997</td><td>0.999</td><td>0.048</td><td>2.044</td><td>0.076</td></tr><tr><td>IEBins [67]</td><td>0.978</td><td>0.998</td><td>0.999</td><td>0.050</td><td>2.011</td><td>0.075</td></tr><tr><td>ZoeDepth [6]</td><td>0.971</td><td>0.996</td><td>0.999</td><td>0.054</td><td>2.281</td><td>0.082</td></tr><tr><td>Ours (ViT-S)</td><td>0.973</td><td>0.997</td><td>0.999</td><td>0.053</td><td>2.235</td><td>0.081</td></tr><tr><td>Ours (ViT-B)</td><td>0.979</td><td>0.998</td><td>1.000</td><td>0.048</td><td>1.999</td><td>0.072</td></tr><tr><td>Ours (ViT-L)</td><td>0.983</td><td>0.998</td><td>1.000</td><td>0.045</td><td>1.861</td><td>0.067</td></tr></table>

(b) KITTI dataset

Table 4: Fine-tuning our Depth Anything V2 pre-trained encoder to in-domain metric depth estimation, $i . e .$ training and test images share the same domain. All compared methods use the encoder size close to ViT-L.
<table><tr><td rowspan="2">Encoder</td><td rowspan="2"> $\mathcal { D } ^ { l }$ </td><td rowspan="2"> $\mathcal { D } ^ { u }$ </td><td colspan="2">KITTI [24]</td><td colspan="2">NYU-D [70]</td><td colspan="2">Sintel [8]</td><td colspan="2">ETH3D [62]</td><td colspan="2">DIODE [76]</td><td rowspan="2">DA-2K</td></tr><tr><td>AbsRel</td><td> $\delta _ { 1 }$ </td><td>AbsRel</td><td> $\delta _ { 1 }$ </td><td>AbsRel</td><td> $\delta _ { 1 }$ </td><td>AbsRel</td><td> $\delta _ { 1 }$ </td><td>AbsRel</td><td> $\delta _ { 1 }$  Acc (%)</td></tr><tr><td rowspan="3">ViT-S</td><td>√</td><td></td><td>0.104</td><td>0.889</td><td>0.084</td><td>0.928</td><td>0.518</td><td>0.702</td><td>0.155</td><td>0.827</td><td>0.087</td><td>0.926</td><td>89.8</td></tr><tr><td>√</td><td>√</td><td>0.085</td><td>0.928</td><td>0.054</td><td>0.971</td><td>0.491</td><td>0.723</td><td>0.143</td><td>0.849</td><td>0.074</td><td>0.941</td><td>94.1</td></tr><tr><td></td><td>√</td><td>0.078</td><td>0.936</td><td>0.053</td><td>0.973</td><td>0.500</td><td>0.718</td><td>0.142</td><td>0.851</td><td>0.073</td><td>0.942</td><td>95.3</td></tr><tr><td rowspan="3">ViT-B</td><td>√</td><td></td><td>0.094</td><td>0.912</td><td>0.062</td><td>0.963</td><td>0.618</td><td>0.715</td><td>0.148</td><td>0.842</td><td>0.076</td><td>0.940</td><td>92.9</td></tr><tr><td>√</td><td>√</td><td>0.080</td><td>0.938</td><td>0.049</td><td>0.976</td><td>0.515</td><td>0.732</td><td>0.137</td><td>0.859</td><td>0.068</td><td>0.950</td><td>96.7</td></tr><tr><td></td><td>√</td><td>0.078</td><td>0.939</td><td>0.049</td><td>0.976</td><td>0.495</td><td>0.734</td><td>0.137</td><td>0.858</td><td>0.068</td><td>0.950</td><td>97.0</td></tr><tr><td rowspan="4">ViT-L</td><td>√</td><td></td><td>0.081</td><td>0.937</td><td>0.048</td><td>0.976</td><td>0.516</td><td>0.731</td><td>0.133</td><td>0.864</td><td>0.071</td><td>0.949</td><td>96.0</td></tr><tr><td>√</td><td>√</td><td>0.075</td><td>0.947</td><td>0.045</td><td>0.979</td><td>0.542</td><td>0.741</td><td>0.130</td><td>0.866</td><td>0.066</td><td>0.953</td><td>97.3</td></tr><tr><td></td><td>√</td><td>0.074</td><td>0.946</td><td>0.045</td><td>0.979</td><td>0.487</td><td>0.752</td><td>0.131</td><td>0.865</td><td>0.066</td><td>0.952</td><td>97.1</td></tr><tr><td>Teacher model (ViT-G)</td><td></td><td>0.075</td><td>0.947</td><td>0.044</td><td>0.979</td><td>0.530</td><td>0.767</td><td>0.131</td><td>0.865</td><td>0.066</td><td>0.954</td><td>97.4</td></tr></table>

Table 5: Importance of pseudo-labeled (unlabeled) real images $( \mathcal { D } ^ { u } )$ . $\mathcal { D } ^ { l } \colon$ : precisely labeled synthetic images.

## 7.3 Fine-tuned to Metric Depth Estimation

To validate the generalization ability of our model, we transfer its encoder to the downstream metric depth estimation task. First, same as V1 [89], we follow the ZoeDepth [6] pipeline, but replace its MiDaS [7] encoder with our pre-trained encoder. As shown in Table 4, we achieve significant improvements over previous methods on both NYU-D and KITTI datasets. Notably, even our most lightweight model which is based on ViT-S, is superior to other models built on ViT-L [6].

Although the reported metrics look impressive, models trained on NYUv2 or KITTI fail to produce fine-grained depth prediction and are not robust to transparent objects, due to the inherent noise in training sets. Therefore, to satisfy real-world applications such as multi-view synthesis, we fine-tune our powerful encoder on Hypersim [58] and Virtual KITTI [9] synthetic datasets, for indoor and outdoor metric depth estimation, respectively. We will release these two metric depth models. Please refer to Figure 15 for qualitative comparisons with the previous ZoeDepth method.

## 7.4 Ablation Study

Limited by space, we defer most of our ablations to the appendix except for two on pseudo labels.

Importance of large-scale pseudo-labeled real images. As shown in Table 5, compared with solely trained on synthetic images, our models are greatly enhanced by incorporating pseudo-labeled real images. Different from Depth Anything V1 [89], we further attempt to remove the synthetic images during training student models. We find this can even lead to slightly better results for smaller models (e.g., ViT-S and ViT-B). So we finally choose to train student models purely on pseudo-labeled images. This observation is indeed similar to SAM [33] that only releases its pseudo-labeled masks.

<table><tr><td rowspan="3">Label Source</td><td colspan="2">KITTI [24]</td><td colspan="2">NYU-D [70]</td><td colspan="2">Sintel [8]</td><td colspan="2">ETH3D [62]</td><td colspan="2">DIODE [76]</td><td>DA-2K</td></tr><tr><td>AbsRel</td><td> $\delta _ { 1 }$ </td><td>AbsRel</td><td> $\delta _ { 1 }$ </td><td>AbsRel</td><td> $\delta _ { 1 }$ </td><td>AbsRel</td><td> $\delta _ { 1 }$ </td><td>AbsRel</td><td> $\delta _ { 1 }$ </td><td>Acc (%)</td></tr><tr><td>Manual Label</td><td>0.122</td><td>0.882</td><td>0.074</td><td>0.952</td><td>0.581</td><td>0.693</td><td>0.159</td><td>0.832</td><td>0.126</td><td>0.890</td><td>80.2</td></tr><tr><td>Pseudo Label</td><td>0.099</td><td>0.901</td><td>0.062</td><td>0.963</td><td>0.514</td><td>0.701</td><td>0.147</td><td>0.843</td><td>0.084</td><td>0.929</td><td>89.7</td></tr></table>

Table 6: Comparison between originally manual label and our produced pseudo label on the DIML dataset [14]. Our produced pseudo labels are of much higher quality than the manual labels provided by DIML.

Pseudo label vs. manual label on real labeled images. We have demonstrated before in Figure 4a that existing labeled real datasets are very noisy. Here we conduct a quantitative comparison. We use real images from the DIML [14] dataset, and compare the transferring performance under its original manual label and our produced pseudo label respectively. We can observe in Table 6 that the model trained with pseudo labels is significantly better than the manual-label counterpart. The huge gap indicates the high quality of our pseudo labels and the rich noise in current labeled real datasets.

## 8 Related Work

Monocular depth estimation. Early works [18, 19, 5] focus on the in-domain metric depth estimation, where training and test images must share the same domain [70, 24]. Due to their restricted application scenarios, recently there has been increasing attention on zero-shot relative monocular depth estimation. Among them, some works address this task through better modeling manners, $e . g .$ ., using Stable Diffusion [59] as a depth denoiser [31, 25, 20]. Other works [56, 7, 89] focus on the data-driven perspective. For example, MiDaS [56, 55, 7] and Metric3D [94] collect 2M and 8M labeled images respectively. Aware of the difficulty of scaling up labeled images, Depth Anything V1 [89] leverages 62M unlabeled images to enhance the model’s robustness. In this work, differently, we point out multiple limitations in widely used labeled real images. We thus especially highlight the necessity of resorting to synthetic images to ensure depth preciseness. Meantime, to tackle the generalization issue caused by synthetic images, we adopt both data-driven (large-scale pseudo-labeled real images) and model-driven (scaling up the teacher model) strategies.

Learning from unlabeled real images. How to learn informative representations from unlabeled images is widely studied in the field of semi-supervised learning [36, 86, 71, 90]. However, they focus on academic benchmarks [34] which only allow usage of small-scale labeled and unlabeled images. In comparison, we study a real-world application scenario, i.e., how to further boost the baseline of 0.6M labeled images with 62M unlabeled images. Moreover, distinguished from Depth Anything V1 [89], we exhibit the indispensable role of unlabeled real images especially when we replace all labeled real images with synthetic images [22, 23, 61]. We demonstrate “precise synthetic data + pseudo-labeled real data” is a more promising roadmap than labeled real data.

Knowledge distillation. We distill transferable knowledge from our most capable teacher model to smaller models. This is similar to the core spirit of knowledge distillation (KD) [27]. But we are also fundamentally different in that we perform distillation at the prediction level through extra unlabeled real images, while KD [2, 73, 98] typically studies better distillation strategies at thefeature or logit level through labeled images. We aim to reveal the importance of large-scale unlabeled data and larger teacher model, rather than delicate loss designs [43, 69] or distillation pipelines [10]. Moreover, it is indeed non-trivial and risky to directly distill feature representations between two models with a tremendous scale gap [48]. In comparison, our pseudo-label distillation is easier and safer, even from a model of 1.3B parameters to a model of 25M parameters.

## 9 Conclusion

In this work, we present Depth Anything V2, a more powerful foundation model for monocular depth estimation. It is capable of 1) providing robust and fine-grained depth prediction, 2) supporting extensive applications with varied model sizes (from 25M to 1.3B parameters), and 3) being easily fine-tuned to downstream tasks as a promising model initialization. We reveal crucial findings to pave the way towards building a strong MDE model. Furthermore, realizing the poor diversity and rich noise in existing test sets, we construct a versatile evaluation benchmark DA-2K, covering diverse high-resolution images with precise and challenging sparse depth labels.

## Appendix

For a thorough understanding and visualization of our Depth Anything V2, we compile a comprehensive appendix. The following table of contents will direct you to specific sections of interest.

## Contents

A Sources of Training Data 11   
B Experiments 11   
B.1 Fine-tuned to semantic segmentation 11   
B.2 Transferring performance of each labeled dataset 12   
B.3 Transferring performance of each unlabeled dataset 13   
B.4 Are such large-scale unlabeled images really necessary? 13   
B.5 Performance on transparent or reflective surfaces 13   
B.6 Comparison among various pre-trained encoders 14   
B.7 Benefit of gradient matching loss to fine-grained predictions 14   
B.8 Test-time resolution scaling up 14   
B.9 Harm of real labeled images to fine-grained predictions 15   
B.10 Qualitative comparison between Depth Anything V1 and V2 . 15   
B.11 Qualitative comparison between Marigold and Depth Anything V2 16   
B.12 Qualitative comparison between our metric depth models and ZoeDepth 16   
B.13 Qualitative comparison between w/ and w/o pseudo-labeled real images . 16   
B.14 Qualitative results of produced pseudo labels 16   
B.15 Qualitative results on test benchmarks . 16   
C DA-2K Evaluation Benchmark 16   
C.1 Per-scenario accuracy 16   
C.2 Comparison with the DIW dataset . 16   
C.3 Annotation details 17   
C.4 Visualization 17   
D Limitations 17

## A Sources of Training Data

As listed in Table 7, we replace all labeled real datasets in Depth Anything V1 [89] with five synthetic datasets for label preciseness. Then, to mitigate the issues of distribution shift and limited diversity caused by synthetic images, we further leverage eight large-scale public datasets, comprising 62M real images with great diversity. We only use their raw images, and assign depth to them with our most capable teacher model. Student models are trained purely on these pseudo-labeled real images.

## B Experiments

## B.1 Fine-tuned to semantic segmentation

Similar to the practice in metric MDE, we further fine-tune our pre-trained encoder to downstream semantic segmentation task to especially examine its semantic awareness. As demonstrated in Table 8,

<table><tr><td>Dataset</td><td>Indoor</td><td>Outdoor</td><td># Images</td></tr><tr><td>Precise Synthetic Images (595K)</td><td></td><td></td><td></td></tr><tr><td>BlendedMVS [92]</td><td>√</td><td>√</td><td>115K</td></tr><tr><td>Hypersim [58] IRS [77]</td><td>√ √</td><td></td><td>60K 103K</td></tr><tr><td>TartanAir [79]</td><td>√</td><td>√</td><td>306K</td></tr><tr><td>VKITTI 2 [9]</td><td></td><td>√</td><td>20K</td></tr><tr><td colspan="3">Pseudo-labeled Real Images (62M)</td><td></td></tr><tr><td>BDD100K [95]</td><td></td><td>√</td><td>8.2M</td></tr><tr><td>Google Landmarks [81]</td><td></td><td>√</td><td>4.1M</td></tr><tr><td>ImageNet-21K [60]</td><td>√</td><td>√</td><td>13.1M</td></tr><tr><td>LSUN [96]</td><td>√</td><td></td><td>9.8M</td></tr><tr><td>Objects365 [65]</td><td>√</td><td>√</td><td>1.7M</td></tr><tr><td>Open Images V7 [35]</td><td>√</td><td>√</td><td>7.8M</td></tr><tr><td>Places365 [101]</td><td>√</td><td>√</td><td>6.5M</td></tr><tr><td>SA-1B [33]</td><td>√</td><td>√</td><td>11.1M</td></tr></table>

Table 7: Our training data sources.
<table><tr><td>Method</td><td>Encoder</td><td>mIoU</td></tr><tr><td>DDP [30]</td><td>Swin-S [45]</td><td>82.4</td></tr><tr><td>Depth Anything V2</td><td>Small</td><td>82.9</td></tr><tr><td>DDP [30]</td><td>Swin-B [45]</td><td>82.5</td></tr><tr><td>Depth Anything V2</td><td>Base</td><td>83.9</td></tr><tr><td>Segmenter [74]</td><td>ViT-L [17]</td><td>82.2</td></tr><tr><td>SegFormer [85]</td><td>MiT-B5 [85]</td><td>82.4</td></tr><tr><td>Mask2Former [13]</td><td>Swin-L [45]</td><td>83.3</td></tr><tr><td>OneFormer [29]</td><td>Swin-L [45]</td><td>83.0</td></tr><tr><td>OneFormer [29]</td><td>ConvNeXt-XL [46]</td><td>83.6</td></tr><tr><td>DDP [30]</td><td>ConvNeXt-L [46]</td><td>83.2</td></tr><tr><td>Depth Anything V2</td><td>Large</td><td>85.6</td></tr></table>

(a) Cityscapes dataset

<table><tr><td>Method</td><td>Encoder</td><td>mIoU</td></tr><tr><td>UperNet [84]</td><td>InternImage-S [78]</td><td>50.1</td></tr><tr><td>Depth Anything V2</td><td>Small</td><td>53.9</td></tr><tr><td>UperNet [84]</td><td>InternImage-B [78]</td><td>50.8</td></tr><tr><td>Depth Anything V2</td><td>Base</td><td>57.1</td></tr><tr><td>UperNet [84]</td><td>InternImage-XL [78]</td><td>55.0</td></tr><tr><td>UperNet [84]</td><td>BEiT-L [4]</td><td>56.3</td></tr><tr><td>Mask2Former [13]</td><td>Swin-L [45]</td><td>56.4</td></tr><tr><td>ViT-Adapter [12]</td><td>BEiT-L [4]</td><td>58.3</td></tr><tr><td>OneFormer [29]</td><td>Swin-L [45]</td><td>57.4</td></tr><tr><td>OneFormer [29]</td><td>ConNeXt-XL [46]</td><td>57.4</td></tr><tr><td>Depth Anything V2</td><td>Large</td><td>58.6</td></tr></table>

(b) ADE20K dataset  
Table 8: Transferring our Depth Anything V2 encoders to semantic segmentation. We adopt Mask2Former as our segmentation model. We achieve the results without Mapillary [1] or COCO [40] pre-training.

our models of various scales consistently achieve the best performance, outperforming other methods remarkably. These promising results indicate the potential of our model to serve as the initialization for diverse downstream semantic-related tasks.

## B.2 Transferring performance of each labeled dataset

We totally use five synthetic datasets to train our teacher model for pseudo labeling. Here we examine their individual effect on the model generalization capability. As demonstrated in Table 9, among them, the two purely indoor datasets Hypersim [58] and IRS [77] surprisingly fuel the most generalization ability. Although VKITTI 2 [9] has poor metric results, we find it is highly beneficial to the prediction sharpness, due to the large number of fine-grained structures (e.g., leaves) in its training samples. Moreover, BlendedMVS [92] is critical to the capability of dealing with the bird’s-eye view. Overall, each dataset has its own good properties to benefit the combined performance.

<table><tr><td rowspan="2">Labeled Dataset</td><td colspan="2">KITTI [24]</td><td colspan="2">NYU-D [70]</td><td colspan="2">Sintel [8]</td><td colspan="2">ETH3D [62]</td><td colspan="2">DIODE [76]</td></tr><tr><td>AbsRel</td><td> $\delta _ { 1 }$ </td><td>AbsRel</td><td> $\delta _ { 1 }$ </td><td>AbsRel</td><td> $\delta _ { 1 }$ </td><td>AbsRel</td><td> $\delta _ { 1 }$ </td><td>AbsRel</td><td> $\delta _ { 1 }$ </td></tr><tr><td>BlendedMVS [92]</td><td>0.088</td><td>0.919</td><td>0.069</td><td>0.957</td><td>0.538</td><td>0.661</td><td>0.150</td><td>0.839</td><td>0.095</td><td>0.915</td></tr><tr><td>Hypersim [58]</td><td>0.086</td><td>0.928</td><td>0.054</td><td>0.972</td><td>0.550</td><td>0.711</td><td>0.123</td><td>0.884</td><td>0.088</td><td>0.937</td></tr><tr><td>IRS [77]</td><td>0.100</td><td>0.900</td><td>0.055</td><td>0.973</td><td>0.435</td><td>0.738</td><td>0.149</td><td>0.831</td><td>0.084</td><td>0.931</td></tr><tr><td>TartanAir [79]</td><td>0.094</td><td>0.913</td><td>0.063</td><td>0.963</td><td>0.618</td><td>0.710</td><td>0.159</td><td>0.820</td><td>0.088</td><td>0.929</td></tr><tr><td>VKITTI 2 [9]</td><td>0.102</td><td>0.896</td><td>0.127</td><td>0.842</td><td>0.887</td><td>0.663</td><td>0.215</td><td>0.714</td><td>0.134</td><td>0.867</td></tr><tr><td>All labeled data</td><td>0.081</td><td>0.937</td><td>0.048</td><td>0.976</td><td>0.516</td><td>0.731</td><td>0.133</td><td>0.864</td><td>0.071</td><td>0.949</td></tr></table>

Table 9: Transferring performance of each labeled dataset with ViT-L. Best results, second best results.

## B.3 Transferring performance of each unlabeled dataset

We further analyze the benefit of each unlabeled source in Table 10. Accordingly, we present three observations. 1) Except the Sintel [8] synthetic game test set, unlabeled real images benefit all test sets tremendously. 2) When unlabeled images and test images share the same domain, the test results are improved most, $e . g .$ , LSUN (indoor) improves the $\bar { \delta _ { 1 } } \bar { }$ metric on NYU-D (indoor) from 0.928 → 0.970. 3) Even if unlabeled images and test images belong to contradictory domains, unlabeled images are still beneficial, e.g., LSUN improves the $\delta _ { 1 }$ on KITTI (street scene) from 0.889 → 0.913.

<table><tr><td rowspan="2">Dataset</td><td colspan="2">KITTI [24]</td><td colspan="2">NYU-D [70]</td><td colspan="2">Sintel [8]</td><td colspan="2">ETH3D [62]</td><td colspan="2">DIODE [76]</td></tr><tr><td>AbsRel</td><td> $\delta _ { 1 }$ </td><td>AbsRel</td><td> $\delta _ { 1 }$ </td><td>AbsRel</td><td> $\delta _ { 1 }$ </td><td>AbsRel</td><td> $\delta _ { 1 }$ </td><td>AbsRel</td><td> $\delta _ { 1 }$ </td></tr><tr><td>Labeled datasets</td><td>0.104</td><td>0.889</td><td>0.084</td><td>0.928</td><td>0.518</td><td>0.702</td><td>0.155</td><td>0.827</td><td>0.087</td><td>0.926</td></tr><tr><td>+ BDD100K</td><td>0.091</td><td>0.916</td><td>0.071</td><td>0.951</td><td>0.600</td><td>0.708</td><td>0.153</td><td>0.834</td><td>0.087</td><td>0.927</td></tr><tr><td>+ Google Landmarks</td><td>0.091</td><td>0.918</td><td>0.063</td><td>0.963</td><td>0.566</td><td>0.704</td><td>0.145</td><td>0.844</td><td>0.078</td><td>0.938</td></tr><tr><td>+ ImageNet-21K</td><td>0.089</td><td>0.923</td><td>0.060</td><td>0.965</td><td>0.579</td><td>0.703</td><td>0.148</td><td>0.840</td><td>0.083</td><td>0.932</td></tr><tr><td>+ LSUN</td><td>0.093</td><td>0.913</td><td>0.055</td><td>0.970</td><td>0.529</td><td>0.707</td><td>0.148</td><td>0.839</td><td>0.084</td><td>0.931</td></tr><tr><td>+ Objects365</td><td>0.089</td><td>0.920</td><td>0.058</td><td>0.967</td><td>0.551</td><td>0.701</td><td>0.145</td><td>0.846</td><td>0.080</td><td>0.937</td></tr><tr><td>+ Open Images V7</td><td>0.089</td><td>0.921</td><td>0.060</td><td>0.965</td><td>0.606</td><td>0.712</td><td>0.144</td><td>0.847</td><td>0.080</td><td>0.937</td></tr><tr><td>+ Places365 + SA-1B</td><td>0.090 0.092</td><td>0.919 0.915</td><td>0.059 0.067</td><td>0.967 0.956</td><td>0.539 0.652</td><td>0.705</td><td>0.150</td><td>0.839 0.850</td><td>0.080 0.080</td><td>0.937 0.935</td></tr><tr><td></td><td></td><td></td><td></td><td></td><td></td><td>0.708</td><td>0.142</td><td></td><td></td><td></td></tr><tr><td>+ All unlabeled data</td><td>0.085</td><td>0.928</td><td>0.054</td><td>0.971</td><td>0.491</td><td>0.723</td><td>0.143</td><td>0.849</td><td>0.074</td><td>0.941</td></tr></table>

Table 10: Transferring performance by incorporating each unlabeled dataset with ViT-S. Best, second best.

## B.4 Are such large-scale unlabeled images really necessary?

We have proved that our used 62M unlabeled images are critical to model performance. However, we question that, is such a huge scale really necessary? What if we only use part of unlabeled sets and iterate the model for more epochs on it? To validate this, we solely use the SA-1B [33] dataset as our unlabeled source and train a model on it for the same iterations we use for 62M unlabeled images. As shown in Table 11, data diversity (i.e., more datasets) is still highly important, which cannot be bridged by simply iterating a single dataset for more cycles. So we believe our large-scale unlabeled real images are necessary to ensure open-world generalization.

<table><tr><td rowspan="2">Unlabeled Sets</td><td rowspan="2"># Images</td><td rowspan="2">Iterations</td><td colspan="2">KITTI [24]</td><td colspan="2">NYU-D [70]</td><td colspan="2">Sintel [8]</td><td colspan="2">ETH3D [62]</td><td colspan="2">DIODE [76]</td></tr><tr><td>AbsRel</td><td>δ1</td><td>AbsRel</td><td>δ1</td><td>AbsRel</td><td>δ1</td><td>AbsRel</td><td>δ1</td><td>AbsRel</td><td>δ1</td></tr><tr><td>SA-1B [33]</td><td>11M</td><td>480K</td><td>0.090</td><td>0.915</td><td>0.073</td><td>0.948</td><td>0.588</td><td>0.707</td><td>0.141</td><td>0.852</td><td>0.073</td><td>0.942</td></tr><tr><td>All eight sets</td><td>62M</td><td></td><td>0.085</td><td>0.928</td><td>0.054</td><td>0.971</td><td>0.491</td><td>0.723</td><td>0.143</td><td>0.849</td><td>0.074</td><td>0.941</td></tr></table>

Table 11: Training the model solely on SA-1B for the same iterations as all sets (thus more cycles) with ViT-S.

## B.5 Performance on transparent or reflective surfaces

As aforementioned, one advantage of synthetic samples is the precise depth of the challenging transparent and reflective surfaces, which is important in navigation applications [82]. To validate the performance of our V2 in this specific domain, we compare different model predictions in the latest NTIRE 2024 Transparent Surface Challenge<sup>3</sup> [54]. Validation results are summarized in Table 12. Our V2 model achieves a remarkable boost over MiDaS [56] and Depth Anything V1 [89] in a zero-shot manner. Further, by simply fine-tuning our model with the challenge training data, we can nearly achieve the first-place score (0.912 vs. 0.917). Compared with the DINOv2 [50] encoder, our pre-trained model acts as a much stronger initialization (0.758 vs. 0.912).

<table><tr><td rowspan="2">Method</td><td colspan="3">Zero-shot (no fine-tuning)</td><td colspan="2">Simple fine-tuning</td><td rowspan="2">First place</td></tr><tr><td>MiDaS V3.1 [7]</td><td>Depth Anything V1 [89]</td><td>V2 (Ours)</td><td>DINOv2 [50]</td><td>Depth Anything V2 (Ours)</td></tr><tr><td> $\delta _ { 1 } \left( \uparrow \right)$ </td><td>0.259</td><td>0.535</td><td>0.836</td><td>0.758</td><td>0.912</td><td>0.917</td></tr></table>

Table 12: Results under different models and strategies in the NTIRE 2024 Transparent Surface Challenge [54].

## B.6 Comparison among various pre-trained encoders

We compare several currently most powerful pre-trained encoders in our MDE task, including BEiT [4], SAM [33], SynCLR [75], DINOv2 [50], and DINOv2 with registers [16]. As shown in Table 13, at the ViT-large scale, we find DINOv2 serial [50, 16] is remarkably superior to all other encoders. The success of DINOv2 further reflects the promising future of the data-driven roadmap, since it carefully collects 142M pre-training data without designing fancy algorithms or architectures.

When scaling up the ViT-large encoder to ViT-giant, we surprisingly observe DINOv2-G Reg [16] is much inferior to the non-register initial version [50]. This is the same as the findings in Probe3D [3]. Thus, we choose to build our teacher and student models on the original DINOv2 encoders.
<table><tr><td rowspan="3">Encoder</td><td colspan="2">KITTI [24]</td><td colspan="2">NYU-D [70]</td><td colspan="2">Sintel [8]</td><td colspan="2">ETH3D [62]</td><td colspan="2">DIODE [76]</td></tr><tr><td>AbsRel</td><td> $\delta _ { 1 }$ </td><td>AbsRel</td><td> $\delta _ { 1 }$ </td><td>AbsRel</td><td> $\delta _ { 1 }$ </td><td>AbsRel</td><td> $\delta _ { 1 }$ </td><td>AbsRel</td><td> $\delta _ { 1 }$ </td></tr><tr><td>BEiT-L [4]</td><td>0.149</td><td>0.814</td><td>0.068</td><td>0.950</td><td>0.777</td><td>0.627</td><td>0.145</td><td>0.846</td><td>0.103</td><td>0.912</td></tr><tr><td>SAM-L [33]</td><td>0.104</td><td>0.893</td><td>0.186</td><td>0.745</td><td>0.703</td><td>0.688</td><td>0.143</td><td>0.849</td><td>0.108</td><td>0.907</td></tr><tr><td>SynCLR-L [75]</td><td>0.278</td><td>0.650</td><td>0.344</td><td>0.469</td><td>1.608</td><td>0.493</td><td>0.301</td><td>0.638</td><td>0.262</td><td>0.712</td></tr><tr><td>DINOv2-L [50]</td><td>0.081</td><td>0.937</td><td>0.048</td><td>0.976</td><td>0.516</td><td>0.731</td><td>0.133</td><td>0.864</td><td>0.071</td><td>0.949</td></tr><tr><td>DINOv2-L Reg [16]</td><td>0.078</td><td>0.942</td><td>0.049</td><td>0.975</td><td>0.522</td><td>0.734</td><td>0.138</td><td>0.856</td><td>0.068</td><td>0.952</td></tr><tr><td>DINOv2-G [50]</td><td>0.075</td><td>0.947</td><td>0.044</td><td>0.979</td><td>0.530</td><td>0.767</td><td>0.131</td><td>0.865</td><td>0.066</td><td>0.954</td></tr><tr><td>DINOv2-G Reg [16]</td><td>0.084</td><td>0.926</td><td>0.061</td><td>0.964</td><td>0.753</td><td>0.729</td><td>0.141</td><td>0.852</td><td>0.086</td><td>0.931</td></tr></table>

Table 13: Comparison among various pre-trained encoders when purely trained on synthetic images.

## B.7 Benefit of gradient matching loss to fine-grained predictions

MiDaS [56] proposes a gradient matching loss $\mathcal { L } _ { g m }$ to enhance the depth sharpness. Unfortunately, we find this loss term fails to bring evident improvement when the model is trained on labeled real datasets. We speculate that, the sparse and coarse groundtruth label in real datasets cannot provide fine-grained supervision, even with this explicit regularization. To check this, we further apply and ablate this loss term on synthetic training datasets, whose labels are complete and highly precise. We gradually increase the loss weight of $\mathcal { L } _ { g m }$ and observe the corresponding depth sharpness. As shown in Figure 10, when the weight is increased from the default 0.5 to 4.0, the sharpness is steadily improved. We finally set the weight as 2.0 to trade off between the metric results and sharpness.

Loss weight 0.5  
Loss weight 2.0  
![](images/79fa800e3e8a72bfbeaf2d0df7578ebe20a2c93100d04f5cd0117ee2873fc334.jpg)  
Loss weight 4.0  
Figure 10: Effect of the gradient matching loss $\mathcal { L } _ { g m }$ in terms of fine-grained details.

## B.8 Test-time resolution scaling up

By default, we test images at the same resolution as that used in training, $i . e .$ , resizing the shorter size to 518 with the aspect ratio kept. This is a common practice to achieve the optimal performance. However, we surprisingly find that our model has the property of “test-time resolution scaling up”. It means we can almost freely increase the image resolution at test time to produce more fine-grained depth maps. As shown in Figure 11, when gradually adjusting the resolution by 2× and 4× of the base resolution (518), the depth sharpness is also gradually improved.

![](images/9b8dcc06f775f952763abed1c45a38796b7c4975a149c789eb1b077b7dad3da0.jpg)  
Figure 11: Test-time resolution scaling up can further improve the prediction sharpness.

## B.9 Harm of real labeled images to fine-grained predictions

According to the ablation study in Depth Anything V1 [89], HRWSI [83] is the best-performed real training dataset. We attempt to add it to our synthetic training sets. However, as shown in Figure 12, we find although it only accounts for 5% of the total training images, its coarse depth labels have a huge negative impact on the original fine-grained predictions. So we choose to use purely synthetic images to train our largest teacher model to ensure the supervision preciseness.

![](images/1e673f91f2069fac46ba95658a2c3ee325d061eafcbc902e020aaa29fbed3869.jpg)  
Figure 12: Adding real training dataset, e.g., HRWSI, to synthetic training datasets, will ruin the original fine-grained depth predictions.

## B.10 Qualitative comparison between Depth Anything V1 and V2

Please refer to Figure 13. Our Depth Anything V2 produces much more fine-grained depth predictions than V1 [89]. Ours are also highly robust to transparent objects.

## B.11 Qualitative comparison between Marigold and Depth Anything V2

Please refer to Figure 14. Our Depth Anything V2 is significantly more robust than Marigold [31].

## B.12 Qualitative comparison between our metric depth models and ZoeDepth

We fine-tune our finally released metric depth models purely on synthetic datasets, such as Hypersim [58] and Virtual KITTI [9]. In Figure 15, we compare our metric depth predictions with ZoeDepth, which is trained on real datasets like NYUv2 [70].

## B.13 Qualitative comparison between w/ and w/o pseudo-labeled real images

Please refer to Figure 16. As shown, purely trained on precise synthetic images, the DINOv2-smallbased model suffers severe generalization problem. However, when trained on the high-quality and diverse pseudo-labeled real images, even the small model (25M parameters) exhibits powerful generalization capability to complex scenes.

## B.14 Qualitative results of produced pseudo labels

Please refer to Figure 17. Our teacher produces highly precise pseudo labels on diverse real images.

## B.15 Qualitative results on test benchmarks

Please refer to Figure 18. Our model is consistently better than V1 [89] on standard benchmarks.

## C DA-2K Evaluation Benchmark

## C.1 Per-scenario accuracy

We report the per-scenario accuracy on our DA-2K evaluation benchmark. By comparing the results of training on labeled synthetic images $( \mathcal { D } ^ { l } )$ and pseudo-labeled real images $( \dot { \mathcal { D } } ^ { u } )$ , we can clearly see the value of large-scale unlabeled data and also the preciseness of our pseudo labels.

<table><tr><td>Encoder</td><td> $\mathcal { D } ^ { l }$ </td><td> $\mathcal { L } ^ { u }$ </td><td>Indoor</td><td>Outdoor</td><td>Non-real</td><td>Transparent</td><td>Adverse style</td><td>Aerial</td><td>Underwater</td><td>Object</td><td>Mean</td></tr><tr><td rowspan="2">ViT-S</td><td>√</td><td></td><td>88.1</td><td>87.8</td><td>90.8</td><td>86.9</td><td>90.6</td><td>93.8</td><td>94.9</td><td>89.9</td><td>89.8</td></tr><tr><td></td><td>√</td><td>92.9</td><td>93.0</td><td>98.4</td><td>94.4</td><td>95.7</td><td>96.4</td><td>99.2</td><td>96.6</td><td>95.3</td></tr><tr><td rowspan="2">ViT-B</td><td>√</td><td></td><td>91.2</td><td>91.9</td><td>95.7</td><td>90.2</td><td>90.9</td><td>96.4</td><td>94.9</td><td>96.6</td><td>92.9</td></tr><tr><td></td><td>√</td><td>96.2</td><td>94.8</td><td>98.7</td><td>96.3</td><td>96.7</td><td>99.0</td><td>100</td><td>97.3</td><td>97.0</td></tr><tr><td rowspan="2">ViT-L</td><td>√</td><td></td><td>94.5</td><td>93.9</td><td>98.4</td><td>93.9</td><td>96.3</td><td>97.4</td><td>99.2</td><td>98.0</td><td>96.0</td></tr><tr><td></td><td>√</td><td>96.4</td><td>93.9</td><td>99.0</td><td>96.3</td><td>97.3</td><td>99.5</td><td>99.2</td><td>98.0</td><td>97.1</td></tr></table>

Table 14: Per-scenario accuracy (%) of Depth Anything V2 on our proposed benchmark DA-2K.

## C.2 Comparison with the DIW dataset

Although DIW [11] and our DA-2K use the same annotation format (both sparse pixel pairs, we are inspired by DIW), our proposed DA-2K dataset is better in four aspects:

• (more precise) DIW is very noisy. For most pairs in DIW, we cannot decide the relative depth or hold the opposite opinion as the provided label. This can also be supported by MiDaS [7] that, better and larger models instead perform worse on DIW. In comparison, our DA-2K is precise, because we exclude many hard-to-decide or controversial pairs.

• (better organized) DIW randomly downloads images from Flickr, without carefully organizing. This would make users struggle to obtain straightforward insights from the evaluation results. In comparison, our DA-2K organizes all images by application scenarios, and thus can provide results for each individual application scenario.

• (more diverse) DIW images are typically collected from real life. However, considering the widespread application of MDE models in AIGC [99, 39], we provide additional non-real images, such as AI-generated images, cartoon images, etc..

• (high-resolution) Most images in DIW have a low resolution of around 300×500, while we provide mostly 1500×2000 high-resolution images.

## C.3 Annotation details

To alleviate the burden of human annotators and avoid hard-to-decide pairs, we only pop out pixel pairs whose predicted depth ratio is larger than 3. For the evaluation scenarios of “transparent” and “object”, we do not rely on model disagreement to pop out pairs. We simply manually analyze the images and select challenging pairs suited to the scenario. For other scenarios, we adopt both selection pipelines (i.e., automatic disagreement-based selection and manual selection). In Table 15. we list the keywords we use to download images for each evaluation scenario.

<table><tr><td>Evaluation scenario</td><td>Keywords</td></tr><tr><td>Indoor</td><td>room, home, living room, kitchen, bedroom, office, store, library, restaurant, museum, hall</td></tr><tr><td>Outdoor</td><td>road, outdoor, street, urban, rural, park, beach, mountain, downtown, alley, skyscraper, traffic, bridge, construction, parade, fireworks, festival, sporting event</td></tr><tr><td>Non-real (e.g., AIGC, painting, etc.)</td><td>AI-generated, computer-generated, artwork, oil painting, impressionism, realism, abstract art, cartoon, animation, comic, caricature, illustration, fantasy, sci-fi, cyberpunk, alien, mythology</td></tr><tr><td>Transparent / reflective surfaces</td><td>glass, window, crystal, ice, water, transparent, clear, acrylic, plastic, reflective, mirror, see-through</td></tr><tr><td>Adverse style (e.g., foggy, dark, etc.)</td><td>fog, dark, night, mid-night, overexposed, blur, snow, rain</td></tr><tr><td>Aerial</td><td>aerial, landscape, drone view, bird&#x27;s eye view, city, cityscape, satellite view, top-down view</td></tr><tr><td>Underwater</td><td>underwater, ocean, sea, coral reef, diving, submarine, aquarium, marine life, shipwreck</td></tr><tr><td>Object</td><td>car, bicycle, motorcycle, airplane, bus, train, truck, boat, traffic light, fire hydrant, stop sign, parking meter, bench, bird, cat, dog, horse, sheep, cow, elephant, bear, zebra, giraffe, backpack, umbrella, sports ball, kite, baseball bat, cup, fork, knife, spoon, bowl, banana, apple, chair, bed, dining table, microwave, oven, toaster, sink, refrigerator, vase, scissors, teddy bear</td></tr></table>

Table 15: Eight evaluation scenarios encompassed in our DA-2K. We use the keywords generated by GPT-4 to download images of corresponding scenarios on Flickr.

## C.4 Visualization

In Figure 19, we visualize some samples in our proposed DA-2K benchmark. They cover diverse representative scenarios and are of precise sparse annotations.

## D Limitations

Currently, we use 62M unlabeled images for training. The computational burden is very heavy. Thus, in the future, we will study how to leverage such large-scale visual data more efficiently. Moreover, the current synthetic training sets are not diverse enough. We will attempt to collect synthetic images from more sources to train a more capable teacher model for better pseudo labeling.

![](images/d5e954b120719f43d8a2c3c8e8e80672172ebaaa8b12a7df3c15928379c5638f.jpg)  
Figure 13: Comparison between Depth Anything V1 [89] and our V2 in open-world images.

![](images/e314b0bb97c8e5e7d58e74b3c0f33496c79beb95501b24db34222174a61c6644.jpg)  
Figure 14: Comparison between Marigold [31] and our V2 in open-world images.

![](images/d8a0044e15498803babd91be5c2a84994ae89938ffde92a1b43abeeb5d3f06fa.jpg)  
Figure 15: Comparison between ZoeDepth [6] and our fine-tuned metric depth model.

Labeled synthetic data  
Image  
Pseudo-labeled real data  
![](images/ff4e3235887fa11f03ed8ae94cb07ecc5e94ee1cc8e3e80da23b61010f2490fe.jpg)  
Figure 16: Qualitative comparison of the DINOv2-small-based depth model trained solely on labeled synthetic images and solely pseudo-labeled real images. The robustness is tremendously enhanced.

![](images/fd161954e046382f58e3fc421e0e4acd5e07f976435608715ca568de3d5c21ca.jpg)  
Figure 17: Visualization of our produced pseudo depth labels. From top to bottom, the highly diverse images are sampled from BDD100K [95], Google Landmarks [81], ImageNet-21K [60], LSUN [96], Objects365 [65], Open Images V7 [35], Places365 [101], and SA-1B [33] datasets, respectively.

![](images/af8d307554a36a439c534a302aa81f382ede69e45f4166c9c6b5e11afcc9da69.jpg)  
Figure 18: Qualitative results on widely adopted test benchmarks, e.g., KITTI, NYU, and DIODE.

![](images/954d39fb0dd0286c072efdb7cd65143395f5d31d83f8f8dd51011a3c563e96b0.jpg)  
Figure 19: Visualization of images and precise sparse annotations on our benchmark DA-2K. Please zoom in to better view the annotated pairs. The green point is annotated as closer than the red point. From top to bottom, the images are sampled from indoor, outdoor, non-real, transparent/reflective, adverse style, aerial, underwater, and object scenarios, respectively.

## References

[1] Manuel López Antequera, Pau Gargallo, Markus Hofinger, Samuel Rota Bulò, Yubin Kuang, and Peter Kontschieder. Mapillary planet-scale depth dataset. In ECCV, 2020. 12

[2] Jimmy Ba and Rich Caruana. Do deep nets really need to be deep? In NeurIPS, 2014. 10

[3] Mohamed El Banani, Amit Raj, Kevis-Kokitsi Maninis, Abhishek Kar, Yuanzhen Li, Michael Rubinstein, Deqing Sun, Leonidas Guibas, Justin Johnson, and Varun Jampani. Probing the 3d awareness of visual foundation models. In CVPR, 2024. 8, 14

[4] Hangbo Bao, Li Dong, Songhao Piao, and Furu Wei. Beit: Bert pre-training of image transformers. In ICLR, 2022. 2, 5, 12, 14

[5] Shariq Farooq Bhat, Ibraheem Alhashim, and Peter Wonka. Adabins: Depth estimation using adaptive bins. In CVPR, 2021. 9, 10

[6] Shariq Farooq Bhat, Reiner Birkl, Diana Wofk, Peter Wonka, and Matthias Müller. Zoedepth: Zero-shot transfer by combining relative and metric depth. arXiv:2302.12288, 2023. 2, 9, 20

[7] Reiner Birkl, Diana Wofk, and Matthias Müller. Midas v3. 1–a model zoo for robust monocular relative depth estimation. arXiv:2307.14460, 2023. 2, 3, 5, 8, 9, 10, 13, 16

[8] Daniel J Butler, Jonas Wulff, Garrett B Stanley, and Michael J Black. A naturalistic open source movie for optical flow evaluation. In ECCV, 2012. 8, 9, 10, 12, 13, 14

[9] Yohann Cabon, Naila Murray, and Martin Humenberger. Virtual kitti 2. arXiv:2001.10773, 2020. 4, 9, 12, 16

[10] Shengcao Cao, Mengtian Li, James Hays, Deva Ramanan, Yu-Xiong Wang, and Liangyan Gui. Learning lightweight object detectors via multi-teacher progressive distillation. In ICML, 2023. 10

[11] Weifeng Chen, Zhao Fu, Dawei Yang, and Jia Deng. Single-image depth perception in the wild. In NeurIPS, 2016. 7, 8, 16

[12] Zhe Chen, Yuchen Duan, Wenhai Wang, Junjun He, Tong Lu, Jifeng Dai, and Yu Qiao. Vision transformer adapter for dense predictions. In ICLR, 2023. 12

[13] Bowen Cheng, Ishan Misra, Alexander G Schwing, Alexander Kirillov, and Rohit Girdhar. Masked-attention mask transformer for universal image segmentation. In CVPR, 2022. 12

[14] Jaehoon Cho, Dongbo Min, Youngjung Kim, and Kwanghoon Sohn. Diml/cvl rgb-d dataset: 2m rgb-d images of natural indoor and outdoor scenes. arXiv:2110.11590, 2021. 4, 10

[15] Alex Costanzino, Pierluigi Zama Ramirez, Matteo Poggi, Fabio Tosi, Stefano Mattoccia, and Luigi Di Stefano. Learning depth estimation for transparent and mirror surfaces. In ICCV, 2023. 2

[16] Timothée Darcet, Maxime Oquab, Julien Mairal, and Piotr Bojanowski. Vision transformers need registers. In ICLR, 2024. 14

[17] Alexey Dosovitskiy, Lucas Beyer, Alexander Kolesnikov, Dirk Weissenborn, Xiaohua Zhai, Thomas Unterthiner, Mostafa Dehghani, Matthias Minderer, Georg Heigold, Sylvain Gelly, et al. An image is worth 16x16 words: Transformers for image recognition at scale. In ICLR, 2021. 12

[18] David Eigen, Christian Puhrsch, and Rob Fergus. Depth map prediction from a single image using a multi-scale deep network. In NeurIPS, 2014. 10

[19] Huan Fu, Mingming Gong, Chaohui Wang, Kayhan Batmanghelich, and Dacheng Tao. Deep ordinal regression network for monocular depth estimation. In CVPR, 2018. 10

[20] Xiao Fu, Wei Yin, Mu Hu, Kaixuan Wang, Yuexin Ma, Ping Tan, Shaojie Shen, Dahua Lin, and Xiaoxiao Long. Geowizard: Unleashing the diffusion priors for 3d geometry estimation from a single image. arXiv:2403.12013, 2024. 2, 4, 7, 8, 9, 10

[21] Xingyu Fu, Yushi Hu, Bangzheng Li, Yu Feng, Haoyu Wang, Xudong Lin, Dan Roth, Noah A Smith, Wei-Chiu Ma, and Ranjay Krishna. Blink: Multimodal large language models can see but not perceive. arXiv:2404.12390, 2024. 8

[22] Yaroslav Ganin and Victor Lempitsky. Unsupervised domain adaptation by backpropagation. In ICML, 2015. 10

[23] Yaroslav Ganin, Evgeniya Ustinova, Hana Ajakan, Pascal Germain, Hugo Larochelle, François Laviolette, Mario March, and Victor Lempitsky. Domain-adversarial training of neural networks. JMLR, 2016. 10

[24] Andreas Geiger, Philip Lenz, Christoph Stiller, and Raquel Urtasun. Vision meets robotics: The kitti dataset. The International Journal ofRobotics Research, 2013. 7, 8, 9, 10, 12, 13, 14

[25] Ming Gui, Johannes S Fischer, Ulrich Prestel, Pingchuan Ma, Dmytro Kotovenko, Olga Grebenkova, Stefan Andreas Baumann, Vincent Tao Hu, and Björn Ommer. Depthfm: Fast monocular depth estimation with flow matching. arXiv:2403.13788, 2024. 1, 2, 4, 8, 10

[26] Vitor Guizilini, Igor Vasiljevic, Dian Chen, Rares Ambrus, and Adrien Gaidon. Towards zero-shot scale-aware monocular depth estimation. In ICCV, 2023. 2, 3

[27] Geoffrey Hinton, Oriol Vinyals, and Jeff Dean. Distilling the knowledge in a neural network. arXiv:1503.02531, 2015. 6, 10

[28] Mu Hu, Wei Yin, Chi Zhang, Zhipeng Cai, Xiaoxiao Long, Hao Chen, Kaixuan Wang, Gang Yu, Chunhua Shen, and Shaojie Shen. Metric3d v2: A versatile monocular geometric foundation model for zero-shot metric depth and surface normal estimation. arXiv:2404.15506, 2024. 2, 3, 5, 8

[29] Jitesh Jain, Jiachen Li, Mang Tik Chiu, Ali Hassani, Nikita Orlov, and Humphrey Shi. Oneformer: One transformer to rule universal image segmentation. In CVPR, 2023. 12

[30] Yuanfeng Ji, Zhe Chen, Enze Xie, Lanqing Hong, Xihui Liu, Zhaoqiang Liu, Tong Lu, Zhenguo Li, and Ping Luo. Ddp: Diffusion model for dense visual prediction. In ICCV, 2023. 12

[31] Bingxin Ke, Anton Obukhov, Shengyu Huang, Nando Metzger, Rodrigo Caye Daudt, and Konrad Schindler. Repurposing diffusion-based image generators for monocular depth estimation. In CVPR, 2024. 1, 2, 4, 7, 8, 9, 10, 16, 19

[32] Bernhard Kerbl, Georgios Kopanas, Thomas Leimkühler, and George Drettakis. 3d gaussian splatting for real-time radiance field rendering. TOG, 2023. 2

[33] Alexander Kirillov, Eric Mintun, Nikhila Ravi, Hanzi Mao, Chloe Rolland, Laura Gustafson, Tete Xiao, Spencer Whitehead, Alexander C Berg, Wan-Yen Lo, et al. Segment anything. In ICCV, 2023. 5, 7, 9, 12, 13, 14, 22

[34] Alex Krizhevsky, Geoffrey Hinton, et al. Learning multiple layers of features from tiny images. 2009. 10

[35] Alina Kuznetsova, Hassan Rom, Neil Alldrin, Jasper Uijlings, Ivan Krasin, Jordi Pont-Tuset, Shahab Kamali, Stefan Popov, Matteo Malloci, Alexander Kolesnikov, et al. The open images dataset v4: Unified image classification, object detection, and visual relationship detection at scale. IJCV, 2020. 12, 22

[36] Dong-Hyun Lee et al. Pseudo-label: The simple and efficient semi-supervised learning method for deep neural networks. In ICMLW, 2013. 10

[37] Zhengqi Li and Noah Snavely. Megadepth: Learning single-view depth prediction from internet photos. In CVPR, 2018. 3, 4

[38] Zhenyu Li, Shariq Farooq Bhat, and Peter Wonka. Patchfusion: An end-to-end tile-based framework for high-resolution monocular metric depth estimation. In CVPR, 2024. 2

[39] Jun Hao Liew, Hanshu Yan, Jianfeng Zhang, Zhongcong Xu, and Jiashi Feng. Magicedit: High-fidelity and temporally coherent video editing. arXiv:2308.14749, 2023. 2, 17

[40] Tsung-Yi Lin, Michael Maire, Serge Belongie, James Hays, Pietro Perona, Deva Ramanan, Piotr Dollár, and C Lawrence Zitnick. Microsoft coco: Common objects in context. In ECCV, 2014. 12

[41] Haotian Liu, Chunyuan Li, Qingyang Wu, and Yong Jae Lee. Visual instruction tuning. In NeurIPS, 2023. 8

[42] Lingjie Liu, Nenglun Chen, Duygu Ceylan, Christian Theobalt, Wenping Wang, and Niloy J Mitra. Curvefusion: reconstructing thin structures from rgbd sequences. TOG, 2018. 2

[43] Yifan Liu, Ke Chen, Chris Liu, Zengchang Qin, Zhenbo Luo, and Jingdong Wang. Structured knowledge distillation for semantic segmentation. In CVPR, 2019. 10

[44] Ze Liu, Han Hu, Yutong Lin, Zhuliang Yao, Zhenda Xie, Yixuan Wei, Jia Ning, Yue Cao, Zheng Zhang, Li Dong, et al. Swin transformer v2: Scaling up capacity and resolution. In CVPR, 2022. 9

[45] Ze Liu, Yutong Lin, Yue Cao, Han Hu, Yixuan Wei, Zheng Zhang, Stephen Lin, and Baining Guo. Swin transformer: Hierarchical vision transformer using shifted windows. In ICCV, 2021. 12

[46] Zhuang Liu, Hanzi Mao, Chao-Yuan Wu, Christoph Feichtenhofer, Trevor Darrell, and Saining Xie. A convnet for the 2020s. In CVPR, 2022. 12

[47] Ben Mildenhall, Pratul P. Srinivasan, Matthew Tancik, Jonathan T. Barron, Ravi Ramamoorthi, and Ren Ng. Nerf: Representing scenes as neural radiance fields for view synthesis. In ECCV, 2020. 2

[48] Seyed Iman Mirzadeh, Mehrdad Farajtabar, Ang Li, Nir Levine, Akihiro Matsukawa, and Hassan Ghasemzadeh. Improved knowledge distillation via teacher assistant. In AAAI, 2020. 6, 10

[49] Jia Ning, Chen Li, Zheng Zhang, Chunyu Wang, Zigang Geng, Qi Dai, Kun He, and Han Hu. All in tokens: Unifying output space of visual tasks via soft token. In ICCV, 2023. 9

[50] Maxime Oquab, Timothée Darcet, Théo Moutakanni, Huy Vo, Marc Szafraniec, Vasil Khalidov, Pierre Fernandez, Daniel Haziza, Francisco Massa, Alaaeldin El-Nouby, et al. Dinov2: Learning robust visual features without supervision. TMLR, 2023. 2, 5, 13, 14

[51] Vaishakh Patil, Christos Sakaridis, Alexander Liniger, and Luc Van Gool. P3depth: Monocular depth estimation with a piecewise planarity prior. In CVPR, 2022. 9

[52] Luigi Piccinelli, Yung-Hsu Yang, Christos Sakaridis, Mattia Segu, Siyuan Li, Luc Van Gool, and Fisher Yu. Unidepth: Universal monocular metric depth estimation. In CVPR, 2024. 2

[53] Weichao Qiu, Fangwei Zhong, Yi Zhang, Siyuan Qiao, Zihao Xiao, Tae Soo Kim, and Yizhou Wang. Unrealcv: Virtual worlds for computer vision. In ACM MM, 2017. 4

[54] Pierluigi Zama Ramirez, Fabio Tosi, Matteo Poggi, Samuele Salti, Stefano Mattoccia, and Luigi Di Stefano. Open challenges in deep stereo: the booster dataset. In CVPR, 2022. 4, 13

[55] René Ranftl, Alexey Bochkovskiy, and Vladlen Koltun. Vision transformers for dense prediction. In ICCV, 2021. 8, 9, 10

[56] René Ranftl, Katrin Lasinger, David Hafner, Konrad Schindler, and Vladlen Koltun. Towards robust monocular depth estimation: Mixing datasets for zero-shot cross-dataset transfer. TPAMI, 2022. 2, 3, 6, 10, 13, 14

[57] Stephan R Richter, Vibhav Vineet, Stefan Roth, and Vladlen Koltun. Playing for data: Ground truth from computer games. In ECCV, 2016. 4

[58] Mike Roberts, Jason Ramapuram, Anurag Ranjan, Atulit Kumar, Miguel Angel Bautista, Nathan Paczan, Russ Webb, and Joshua M Susskind. Hypersim: A photorealistic synthetic dataset for holistic indoor scene understanding. In ICCV, 2021. 4, 9, 12, 16

[59] Robin Rombach, Andreas Blattmann, Dominik Lorenz, Patrick Esser, and Björn Ommer. High-resolution image synthesis with latent diffusion models. In CVPR, 2022. 2, 10

[60] Olga Russakovsky, Jia Deng, Hao Su, Jonathan Krause, Sanjeev Satheesh, Sean Ma, Zhiheng Huang, Andrej Karpathy, Aditya Khosla, Michael Bernstein, et al. Imagenet large scale visual recognition challenge. IJCV, 2015. 12, 22

[61] Swami Sankaranarayanan, Yogesh Balaji, Arpit Jain, Ser Nam Lim, and Rama Chellappa. Learning from synthetic data: Addressing domain shift for semantic segmentation. In CVPR, 2018. 10

[62] Thomas Schops, Johannes L Schonberger, Silvano Galliani, Torsten Sattler, Konrad Schindler, Marc Pollefeys, and Andreas Geiger. A multi-view stereo benchmark with high-resolution images and multi-camera videos. In CVPR, 2017. 8, 9, 10, 12, 13, 14

[63] Shital Shah, Debadeepta Dey, Chris Lovett, and Ashish Kapoor. Airsim: High-fidelity visual and physical simulation for autonomous vehicles. In Field and Service Robotics, 2017. 4

[64] Mohamad Shahbazi, Liesbeth Claessens, Michael Niemeyer, Edo Collins, Alessio Tonioni, Luc Van Gool, and Federico Tombari. Inserf: Text-driven generative object insertion in neural 3d scenes. arXiv:2401.05335, 2024. 2

[65] Shuai Shao, Zeming Li, Tianyuan Zhang, Chao Peng, Gang Yu, Xiangyu Zhang, Jing Li, and Jian Sun. Objects365: A large-scale, high-quality dataset for object detection. In ICCV, 2019. 12, 22

[66] Shuwei Shao, Zhongcai Pei, Weihai Chen, Xingming Wu, and Zhengguo Li. Nddepth: Normal-distance assisted monocular depth estimation. In ICCV, 2023. 9

[67] Shuwei Shao, Zhongcai Pei, Xingming Wu, Zhong Liu, Weihai Chen, and Zhengguo Li. Iebins: Iterative elastic bins for monocular depth estimation. In NeurIPS, 2023. 9

[68] Jaidev Shriram, Alex Trevithick, Lingjie Liu, and Ravi Ramamoorthi. Realmdreamer: Textdriven 3d scene generation with inpainting and depth diffusion. arXiv:2404.07199, 2024. 2

[69] Changyong Shu, Yifan Liu, Jianfei Gao, Zheng Yan, and Chunhua Shen. Channel-wise knowledge distillation for dense prediction. In ICCV, 2021. 10

[70] Nathan Silberman, Derek Hoiem, Pushmeet Kohli, and Rob Fergus. Indoor segmentation and support inference from rgbd images. In ECCV, 2012. 3, 7, 8, 9, 10, 12, 13, 14, 16

[71] Kihyuk Sohn, David Berthelot, Nicholas Carlini, Zizhao Zhang, Han Zhang, Colin A Raffel, Ekin Dogus Cubuk, Alexey Kurakin, and Chun-Liang Li. Fixmatch: Simplifying semisupervised learning with consistency and confidence. In NeurIPS, 2020. 10

[72] Jaime Spencer, Fabio Tosi, Matteo Poggi, Ripudaman Singh Arora, Chris Russell, Simon Hadfield, Richard Bowden, GuangYuan Zhou, ZhengXin Li, Qiang Rao, et al. The third monocular depth estimation challenge. arXiv:2404.16831, 2024. 2, 6

[73] Rupesh K Srivastava, Klaus Greff, and Jürgen Schmidhuber. Training very deep networks. In NeurIPS, 2015. 10

[74] Robin Strudel, Ricardo Garcia, Ivan Laptev, and Cordelia Schmid. Segmenter: Transformer for semantic segmentation. In ICCV, 2021. 12

[75] Yonglong Tian, Lijie Fan, Kaifeng Chen, Dina Katabi, Dilip Krishnan, and Phillip Isola. Learning vision from models rivals learning vision from data. In CVPR, 2024. 5, 14

[76] Igor Vasiljevic, Nick Kolkin, Shanyi Zhang, Ruotian Luo, Haochen Wang, Falcon Z Dai, Andrea F Daniele, Mohammadreza Mostajabi, Steven Basart, Matthew R Walter, et al. Diode: A dense indoor and outdoor depth dataset. arXiv:1908.00463, 2019. 8, 9, 10, 12, 13, 14

[77] Qiang Wang, Shizhen Zheng, Qingsong Yan, Fei Deng, Kaiyong Zhao, and Xiaowen Chu. Irs: A large naturalistic indoor robotics stereo dataset to train deep models for disparity and surface normal estimation. In ICME, 2021. 12

[78] Wenhai Wang, Jifeng Dai, Zhe Chen, Zhenhang Huang, Zhiqi Li, Xizhou Zhu, Xiaowei Hu, Tong Lu, Lewei Lu, Hongsheng Li, et al. Internimage: Exploring large-scale vision foundation models with deformable convolutions. In CVPR, 2023. 12

[79] Wenshan Wang, Delong Zhu, Xiangwei Wang, Yaoyu Hu, Yuheng Qiu, Chen Wang, Yafei Hu, Ashish Kapoor, and Sebastian Scherer. Tartanair: A dataset to push the limits of visual slam. In IROS, 2020. 12

[80] Yan Wang, Wei-Lun Chao, Divyansh Garg, Bharath Hariharan, Mark Campbell, and Kilian Q Weinberger. Pseudo-lidar from visual depth estimation: Bridging the gap in 3d object detection for autonomous driving. In CVPR, 2019. 2

[81] Tobias Weyand, Andre Araujo, Bingyi Cao, and Jack Sim. Google landmarks dataset v2-a large-scale benchmark for instance-level recognition and retrieval. In CVPR, 2020. 12, 22

[82] Diana Wofk, Fangchang Ma, Tien-Ju Yang, Sertac Karaman, and Vivienne Sze. Fastdepth: Fast monocular depth estimation on embedded systems. In ICRA, 2019. 2, 13

[83] Ke Xian, Jianming Zhang, Oliver Wang, Long Mai, Zhe Lin, and Zhiguo Cao. Structure-guided ranking loss for single image depth prediction. In CVPR, 2020. 3, 4, 15

[84] Tete Xiao, Yingcheng Liu, Bolei Zhou, Yuning Jiang, and Jian Sun. Unified perceptual parsing for scene understanding. In ECCV, 2018. 12

[85] Enze Xie, Wenhai Wang, Zhiding Yu, Anima Anandkumar, Jose M Alvarez, and Ping Luo. Segformer: Simple and efficient design for semantic segmentation with transformers. In NeurIPS, 2021. 12

[86] Qizhe Xie, Zihang Dai, Eduard Hovy, Thang Luong, and Quoc Le. Unsupervised data augmentation for consistency training. NeurIPS, 2020. 10

[87] Dejia Xu, Yifan Jiang, Peihao Wang, Zhiwen Fan, Yi Wang, and Zhangyang Wang. Neurallift-360: Lifting an in-the-wild 2d photo to a 3d object with 360deg views. In CVPR, 2023. 2

[88] Guangkai Xu, Yongtao Ge, Mingyu Liu, Chengxiang Fan, Kangyang Xie, Zhiyue Zhao, Hao Chen, and Chunhua Shen. Diffusion models trained with large data are transferable visual models. arXiv:2403.06090, 2024. 2

[89] Lihe Yang, Bingyi Kang, Zilong Huang, Xiaogang Xu, Jiashi Feng, and Hengshuang Zhao. Depth anything: Unleashing the power of large-scale unlabeled data. In CVPR, 2024. 1, 2, 3, 5, 6, 7, 8, 9, 10, 11, 13, 15, 16, 18

[90] Lihe Yang, Zhen Zhao, Lei Qi, Yu Qiao, Yinghuan Shi, and Hengshuang Zhao. Shrinking class space for enhanced certainty in semi-supervised learning. In ICCV, 2023. 10

[91] Xiaodong Yang, Zhuang Ma, Zhiyu Ji, and Zhe Ren. Gedepth: Ground embedding for monocular depth estimation. In ICCV, 2023. 9

[92] Yao Yao, Zixin Luo, Shiwei Li, Jingyang Zhang, Yufan Ren, Lei Zhou, Tian Fang, and Long Quan. Blendedmvs: A large-scale dataset for generalized multi-view stereo networks. In CVPR, 2020. 12

[93] Chongjie Ye, Yinyu Nie, Jiahao Chang, Yuantao Chen, Yihao Zhi, and Xiaoguang Han. Gaustudio: A modular framework for 3d gaussian splatting and beyond. arXiv:2403.19632, 2024. 2

[94] Wei Yin, Chi Zhang, Hao Chen, Zhipeng Cai, Gang Yu, Kaixuan Wang, Xiaozhi Chen, and Chunhua Shen. Metric3d: Towards zero-shot metric 3d prediction from a single image. In ICCV, 2023. 2, 3, 10

[95] Fisher Yu, Haofeng Chen, Xin Wang, Wenqi Xian, Yingying Chen, Fangchen Liu, Vashisht Madhavan, and Trevor Darrell. Bdd100k: A diverse driving dataset for heterogeneous multitask learning. In CVPR, 2020. 12, 22

[96] Fisher Yu, Ari Seff, Yinda Zhang, Shuran Song, Thomas Funkhouser, and Jianxiong Xiao. Lsun: Construction of a large-scale image dataset using deep learning with humans in the loop. arXiv:1506.03365, 2015. 12, 22

[97] Weihao Yuan, Xiaodong Gu, Zuozhuo Dai, Siyu Zhu, and Ping Tan. New crfs: Neural window fully-connected crfs for monocular depth estimation. arXiv:2203.01502, 2022. 9

[98] Sergey Zagoruyko and Nikos Komodakis. Paying more attention to attention: Improving the performance of convolutional neural networks via attention transfer. In ICLR, 2017. 10

[99] Lvmin Zhang, Anyi Rao, and Maneesh Agrawala. Adding conditional control to text-to-image diffusion models. In ICCV, 2023. 2, 17

[100] Wenliang Zhao, Yongming Rao, Zuyan Liu, Benlin Liu, Jie Zhou, and Jiwen Lu. Unleashing text-to-image diffusion models for visual perception. In ICCV, 2023. 9

[101] Bolei Zhou, Agata Lapedriza, Aditya Khosla, Aude Oliva, and Antonio Torralba. Places: A 10 million image database for scene recognition. TPAMI, 2017. 12, 22