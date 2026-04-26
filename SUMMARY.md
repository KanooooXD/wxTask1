## 风格迁移实验 
##### BY 刘昕东10235101555 仓库地址 https://github.com/KanooooXD/wxTask1

#### 环境配置

python版本以及依赖包信息版本如下：

| 包名 | 版本 |
|------|------|
| Python | 3.11.8 |
| torch | 2.11.0 |
| torchvision | 0.26.0 |
| numpy | 2.4.4 |
| pillow | 12.2.0 |
| matplotlib | 3.10.9 |

#### 风格迁移算法理论

神经网络风格迁移（Neural Style Transfer）是一种基于深度学习的图像处理技术，由Gatys等人于2015年提出。该算法能够将一幅图像（风格图像）的艺术风格迁移到另一幅图像（内容图像）上，生成融合两者特征的新图像。

算法基于以下观察：卷积神经网络（CNN）的浅层和深层可以提取图像的不同层次特征，深层特征更能表示图像的内容（如物体形状、布局）；不同层特征之间的相关性（Gram矩阵）能够表示图像的风格（如笔触、纹理、色彩）。

使用在ImageNet上预训练的VGG19网络作为特征提取器。VGG19包含多个卷积层，每层提取不同抽象程度的特征。

总损失由两部分组成，内容损失和风格损失：

$$L_{content} = \frac{1}{2} \sum_{i,j} (F_{ij}^l - P_{ij}^l)^2$$

$$L_{style} = \sum_l w_l E_l$$

$$E_l = \frac{1}{4 N_l^2 M_l^2} \sum_{i,j} (G_{ij}^l - A_{ij}^l)^2$$

其中：
- $F_{ij}^l$ 是生成图像在第$l$层的特征激活
- $P_{ij}^l$ 是内容图像在第$l$层的特征激活
- $G_{ij}^l$ 是生成图像在第$l$层的Gram矩阵
- $A_{ij}^l$ 是风格图像在第$l$层的Gram矩阵
- $N_l$ 是特征图数量，$M_l$ 是特征图大小
- $w_l$ 是各层的权重

Gram矩阵表示特征之间的相关性：
$$G_{ij}^l = \sum_k F_{ik}^l F_{jk}^l$$

总损失：
$$L_{total} = \alpha L_{content} + \beta L_{style}$$

其中$\alpha$和$\beta$是内容权重和风格权重，用于平衡两者的影响，$\alpha$和$\beta$的比值越大，内容越具象。

#### 文件夹结构
```
task1/
├── inputs/
│   ├── image1s/      # 内容图像文件夹（照片1）
│   │   ├── 1.png
│   │   └── 2.png
│   └── image2s/      # 风格图像文件夹（照片2）
│       ├── 1.png
│       └── 2.png
└── outputs/          # 输出文件夹（照片3）
    ├── 1.png
    ├── 2.png
    └── comparison_grid.png  # 对比网格图
```

#### 代码实现与结果

完整代码详见 `batch_style_transfer.py` 文件。
代码主要包含以下几个部分：图像预处理与后处理、特征提取、损失计算和图像优化。该代码能够自动扫描输入文件夹中的图片，按文件名匹配内容图像和风格图像，批量执行风格迁移并最终生成对比网格图。

批量处理结果如下：
| 文件名 | 内容图像 | 风格图像 | 初始损失 | 最终损失 | 状态 |
|--------|----------|----------|----------|----------|------|
| 1.png | inputs/image1s/1.png | inputs/image2s/1.png | 9041.98 | 413.99 | 成功 |
| 2.png | inputs/image1s/2.png | inputs/image2s/2.png | 49200.20 | 429.48 | 成功 |

结果展示如下：
![alt text](outputs/comparison_grid.png)
从图中可以看到，在设置内容权重为10000，风格权重为100时，风格迁移后的图片还是能明显的看出来原图片的内容结构，以及赋予了比较强烈的风格特征。

#### 思考
在第二组风格迁移照片中，我很好奇为什么“山”这个主体在生成后的照片中并没有像千里江山图里那样变成青绿色，而是变成背景的黄色。通过重新理解理论原理与代码，我发现这个迁移过程实质上只是对像素点的更改，并没有一个明显的“学习”过程，即不会对图片本身的内容进行理解。那么出现第二组的结果也是理所应当的。第一组之所以与预想的相差不大也是因为本身两幅图片的颜色相似内容相像，第二组的这种结果在某种意义上也别有一番风味。

#### 总结
本实验成功实现了基于神经网络的风格迁移算法。通过使用预训练的VGG19网络提取特征，并优化内容损失和风格损失的加权和，成功将风格图像的艺术风格迁移到内容图像上。生成的图像既保留了内容图像的结构，又具有风格图像的艺术特征。


#### 附录
`batch_style_transfer.py` 代码如下：
```python
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import transforms, models
from PIL import Image
import matplotlib.pyplot as plt
import os
from pathlib import Path


# ==================== 配置参数 ====================
INPUT_DIR = "inputs"
OUTPUT_DIR = "outputs"
IMAGE1S_DIR = os.path.join(INPUT_DIR, "image1s")  # 内容图像文件夹（照片1）
IMAGE2S_DIR = os.path.join(INPUT_DIR, "image2s")  # 风格图像文件夹（照片2）

NUM_STEPS = 300           # 优化迭代次数
STYLE_WEIGHT = 10000    # 风格权重
CONTENT_WEIGHT = 100       # 内容权重

STYLE_LAYERS = ['conv1_1', 'conv2_1', 'conv3_1', 'conv4_1', 'conv5_1']
CONTENT_LAYERS = ['conv4_2']

# 设备配置
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"使用设备: {DEVICE}")

os.makedirs(OUTPUT_DIR, exist_ok=True)
print(f"输出目录: {OUTPUT_DIR}")


# ==================== 图像处理工具 ====================
def load_image(image_path, max_size=400, shape=None):
    image = Image.open(image_path).convert('RGB')

    # 调整图像大小
    if shape is not None:
        image = image.resize((shape[1], shape[0]), Image.LANCZOS)
    else:
        # 保持宽高比缩放到最大尺寸
        size = max(image.size)
        if size > max_size:
            scale = max_size / size
            new_size = (int(image.size[0] * scale), int(image.size[1] * scale))
            image = image.resize(new_size, Image.LANCZOS)

    # 转换为Tensor并归一化
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))
    ])

    # 添加batch维度
    image = transform(image)[:3, :, :].unsqueeze(0)
    return image.to(DEVICE)


def im_convert(tensor):
    image = tensor.to("cpu").clone().detach()
    image = image.numpy().squeeze()

    # 反归一化
    image = image.transpose(1, 2, 0)
    image = image * (0.229, 0.224, 0.225) + (0.485, 0.456, 0.406)
    image = image.clip(0, 1)

    return Image.fromarray((image * 255).astype('uint8'))


# ==================== 特征提取模型 ====================
class VGG(nn.Module):
    def __init__(self):
        super(VGG, self).__init__()
        # 加载预训练的VGG19
        self.features = models.vgg19(pretrained=True).features

        # 将所有参数冻结，不进行训练
        for param in self.features.parameters():
            param.requires_grad = False

    def forward(self, x):
        features = {}
        x = x
        # VGG19的层命名
        layer_names = [
            'conv1_1', 'relu1_1', 'pool1',
            'conv2_1', 'relu2_1', 'pool2',
            'conv3_1', 'relu3_1', 'pool3',
            'conv4_1', 'relu4_1', 'conv4_2', 'relu4_2', 'pool4',
            'conv5_1', 'relu5_1', 'pool5'
        ]

        for i, layer in enumerate(self.features):
            x = layer(x)

            if i < len(layer_names):
                layer_name = layer_names[i]
                features[layer_name] = x

        return features


# ==================== 损失函数 ====================
def gram_matrix(tensor):
    _, c, h, w = tensor.size()
    tensor = tensor.view(c, h * w)
    gram = torch.mm(tensor, tensor.t())

    return gram


def content_loss(target_features, content_features):
    return torch.mean((target_features - content_features) ** 2)


def style_loss(target_features, style_gram):
    target_gram = gram_matrix(target_features)
    _, c, h, w = target_features.size()

    return torch.mean((target_gram - style_gram) ** 2) / (4 * (c ** 2) * (h ** 2))


# ==================== 风格迁移函数 ====================
def style_transfer_pair(content_path, style_path, output_path, vgg_model):
    # 加载图像
    content = load_image(content_path)
    style = load_image(style_path, shape=content.shape[-2:])

    # 提取内容图像和风格图像的特征
    with torch.no_grad():
        content_features = vgg_model(content)
        style_features = vgg_model(style)

    # 计算风格图像的Gram矩阵（只需计算一次）
    style_grams = {layer: gram_matrix(style_features[layer]) for layer in STYLE_LAYERS}

    # 初始化目标图像（从内容图像开始）
    target = content.clone().requires_grad_(True).to(DEVICE)

    # 使用L-BFGS优化器
    optimizer = optim.LBFGS([target], max_iter=20)

    step = [0]  # 使用列表以便在闭包中修改
    while step[0] <= NUM_STEPS:

        def closure():
            # 前向传播
            target_features = vgg_model(target)

            # 计算内容损失
            c_loss = 0
            for layer in CONTENT_LAYERS:
                c_loss += content_loss(target_features[layer], content_features[layer])

            # 计算风格损失
            s_loss = 0
            for layer in STYLE_LAYERS:
                s_loss += style_loss(target_features[layer], style_grams[layer])

            # 总损失
            total_loss = CONTENT_WEIGHT * c_loss + STYLE_WEIGHT * s_loss

            # 反向传播
            optimizer.zero_grad()
            total_loss.backward()

            step[0] += 1
            if step[0] % 50 == 0:
                print(f"    迭代 [{step[0]}/{NUM_STEPS}] "
                      f"总损失: {total_loss.item():.4f} "
                      f"(内容: {c_loss.item():.4f}, 风格: {s_loss.item():.4f})")

            return total_loss

        optimizer.step(closure)

    # 保存结果
    final_image = im_convert(target)
    final_image.save(output_path)

    return final_image


# ==================== 主函数 ====================
def batch_style_transfer():
    """
    批量执行风格迁移
    """
    print("=" * 60)
    print("开始批量风格迁移...")
    print("=" * 60)

    # 初始化VGG19模型（只加载一次）
    print("\n[初始化] 加载VGG19模型...")
    vgg = VGG().to(DEVICE)

    # 获取image1s文件夹中的所有图片文件
    content_files = sorted([f for f in os.listdir(IMAGE1S_DIR) if f.endswith(('.png', '.jpg', '.jpeg'))])
    style_files = sorted([f for f in os.listdir(IMAGE2S_DIR) if f.endswith(('.png', '.jpg', '.jpeg'))])

    print(f"\n[扫描] image1s文件夹: {len(content_files)} 张图片")
    print(f"[扫描] image2s文件夹: {len(style_files)} 张图片")

    if len(content_files) != len(style_files):
        print(f"\n警告: 两个文件夹的图片数量不一致！")
        return

    if len(content_files) == 0:
        print(f"\n错误: 没有找到图片文件！")
        return

    print(f"\n[处理] 开始处理 {len(content_files)} 对图片...")
    print("-" * 60)

    results = []

    for i, filename in enumerate(content_files, 1):
        # 检查对应的风格图片是否存在
        if filename not in style_files:
            print(f"[{i}/{len(content_files)}] 跳过 {filename} (在image2s中找不到对应图片)")
            continue

        # 构建路径
        content_path = os.path.join(IMAGE1S_DIR, filename)
        style_path = os.path.join(IMAGE2S_DIR, filename)
        output_path = os.path.join(OUTPUT_DIR, filename)

        print(f"\n[{i}/{len(content_files)}] 处理 {filename}")
        print(f"  内容图像: {content_path}")
        print(f"  风格图像: {style_path}")
        print(f"  输出图像: {output_path}")

        # 执行风格迁移
        try:
            output_image = style_transfer_pair(content_path, style_path, output_path, vgg)
            results.append({
                'filename': filename,
                'content_path': content_path,
                'style_path': style_path,
                'output_path': output_path,
                'status': 'success'
            })
            print(f"  [OK] 完成")
        except Exception as e:
            print(f"  [ERROR] 失败: {e}")
            results.append({
                'filename': filename,
                'status': 'failed',
                'error': str(e)
            })

    print("\n" + "=" * 60)
    print(f"批量处理完成！成功: {sum(1 for r in results if r['status'] == 'success')}/{len(results)}")
    print("=" * 60)

    # 生成对比图
    print("\n[生成对比图]...")
    generate_comparison_grid(results)

    return results


def generate_comparison_grid(results):
    # 生成所有图片对的对比网格图
    successful_results = [r for r in results if r['status'] == 'success']

    if len(successful_results) == 0:
        print("  没有成功的结果，跳过对比图生成")
        return

    n = len(successful_results)
    fig, axes = plt.subplots(n, 3, figsize=(12, 4 * n))

    if n == 1:
        axes = axes.reshape(1, -1)

    for idx, result in enumerate(successful_results):
        # 加载图片
        content_img = Image.open(result['content_path'])
        style_img = Image.open(result['style_path'])
        output_img = Image.open(result['output_path'])

        # 显示内容图像
        axes[idx, 0].imshow(content_img)
        axes[idx, 0].set_title(f'内容图像\n{result["filename"]}', fontsize=10, fontproperties='SimHei')
        axes[idx, 0].axis('off')

        # 显示风格图像
        axes[idx, 1].imshow(style_img)
        axes[idx, 1].set_title(f'风格图像\n{result["filename"]}', fontsize=10, fontproperties='SimHei')
        axes[idx, 1].axis('off')

        # 显示生成图像
        axes[idx, 2].imshow(output_img)
        axes[idx, 2].set_title(f'生成图像\n{result["filename"]}', fontsize=10, fontproperties='SimHei')
        axes[idx, 2].axis('off')

    plt.tight_layout()
    comparison_path = os.path.join(OUTPUT_DIR, 'comparison_grid.png')
    plt.savefig(comparison_path, dpi=150, bbox_inches='tight')
    print(f"  对比图已保存到: {comparison_path}")
    plt.close()


if __name__ == "__main__":
    batch_style_transfer()
```