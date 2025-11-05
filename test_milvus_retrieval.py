"""
FG-CLIP 2 + Milvus 快速测试脚本

使用本仓库的示例图片进行测试
"""

import os
from pathlib import Path
from fgclip2_milvus_retrieval import FGCLIP2MilvusRetrieval


def test_basic_functionality():
    """测试基本功能"""

    print("=" * 60)
    print("FG-CLIP 2 + Milvus 图片检索系统测试")
    print("=" * 60)

    # 1. 初始化系统
    print("\n[1/6] 初始化检索系统...")
    try:
        retrieval = FGCLIP2MilvusRetrieval(
            model_name="qihoo360/fg-clip2-base",
            milvus_host="localhost",
            milvus_port="19530",
            collection_name="test_fgclip2",
        )
        print("✅ 初始化成功")
    except Exception as e:
        print(f"❌ 初始化失败: {e}")
        print("\n请确保:")
        print("1. 已安装pymilvus: pip install pymilvus")
        print("2. Milvus服务已启动: docker-compose up -d")
        return

    # 2. 创建集合
    print("\n[2/6] 创建Milvus集合...")
    try:
        retrieval.create_collection(drop_old=True)
        retrieval.create_index(index_type="IVF_FLAT", metric_type="IP")
        print("✅ 集合创建成功")
    except Exception as e:
        print(f"❌ 创建失败: {e}")
        return

    # 3. 准备测试图片
    print("\n[3/6] 准备测试数据...")
    test_images = []
    use_imgs_dir = Path(__file__).parent / "use_imgs"

    if use_imgs_dir.exists():
        # 使用仓库自带的示例图片
        for img_file in use_imgs_dir.glob("*.png"):
            test_images.append(str(img_file))
        for img_file in use_imgs_dir.glob("*.jpg"):
            test_images.append(str(img_file))

    if not test_images:
        print("⚠️ 未找到测试图片，请在use_imgs/目录下放置一些图片")
        print("继续使用模拟数据测试...")
        test_images = ["dummy.jpg"]  # 模拟数据
    else:
        print(f"✅ 找到 {len(test_images)} 张测试图片")

    # 4. 插入图片
    print("\n[4/6] 插入图片到Milvus...")
    try:
        if test_images[0] != "dummy.jpg":
            metadata_list = [f"测试图片 {i+1}" for i in range(len(test_images))]
            retrieval.insert_images(
                image_paths=test_images,
                metadata_list=metadata_list,
                batch_size=8
            )
            print(f"✅ 成功插入 {len(test_images)} 张图片")
        else:
            print("⚠️ 跳过插入（模拟模式）")
    except Exception as e:
        print(f"❌ 插入失败: {e}")
        return

    # 5. 测试文本检索
    print("\n[5/6] 测试文本检索...")
    test_queries = [
        "一个黑色的猫",
        "a cat sitting on a table",
        "风景照片",
        "图表或示意图",
    ]

    for query in test_queries:
        try:
            results = retrieval.search_by_text(
                query_text=query,
                top_k=3
            )
            print(f"\n查询: '{query}'")
            if results:
                for i, result in enumerate(results[:3], 1):
                    print(f"  {i}. {Path(result['image_path']).name} "
                          f"(相似度: {result['score']:.4f})")
            else:
                print("  未找到结果")
        except Exception as e:
            print(f"  ❌ 查询失败: {e}")

    # 6. 测试图片检索
    print("\n[6/6] 测试图片检索...")
    if test_images and test_images[0] != "dummy.jpg":
        try:
            query_image = test_images[0]
            results = retrieval.search_by_image(
                query_image=query_image,
                top_k=5
            )
            print(f"\n查询图片: {Path(query_image).name}")
            for i, result in enumerate(results, 1):
                print(f"  {i}. {Path(result['image_path']).name} "
                      f"(相似度: {result['score']:.4f})")
        except Exception as e:
            print(f"  ❌ 查询失败: {e}")
    else:
        print("  ⚠️ 跳过（无测试图片）")

    # 7. 显示统计信息
    print("\n" + "=" * 60)
    print("统计信息")
    print("=" * 60)
    try:
        stats = retrieval.get_statistics()
        for key, value in stats.items():
            print(f"{key}: {value}")
    except Exception as e:
        print(f"❌ 获取统计失败: {e}")

    print("\n" + "=" * 60)
    print("测试完成！")
    print("=" * 60)


def test_feature_extraction():
    """测试特征提取"""

    print("\n" + "=" * 60)
    print("特征提取测试")
    print("=" * 60)

    try:
        retrieval = FGCLIP2MilvusRetrieval(
            model_name="qihoo360/fg-clip2-base",
            milvus_host="localhost",
            milvus_port="19530",
        )

        # 测试文本特征
        print("\n[文本特征提取]")
        texts = ["一只猫", "a dog", "beautiful sunset"]
        features = retrieval.extract_text_features(texts)
        print(f"输入: {texts}")
        print(f"特征形状: {features.shape}")
        print(f"特征范数: {[f'{x:.4f}' for x in (features**2).sum(axis=1)**0.5]}")

        # 测试图片特征
        print("\n[图片特征提取]")
        use_imgs_dir = Path(__file__).parent / "use_imgs"
        test_image = None

        for img_file in use_imgs_dir.glob("*.png"):
            test_image = str(img_file)
            break

        if test_image:
            features = retrieval.extract_image_features(test_image)
            print(f"输入: {Path(test_image).name}")
            print(f"特征形状: {features.shape}")
            print(f"特征范数: {(features**2).sum()**0.5:.4f}")
        else:
            print("未找到测试图片")

        print("\n✅ 特征提取测试完成")

    except Exception as e:
        print(f"❌ 测试失败: {e}")


def check_environment():
    """检查环境配置"""

    print("\n" + "=" * 60)
    print("环境检查")
    print("=" * 60)

    # 检查Python包
    print("\n[Python包检查]")
    packages = {
        "torch": "PyTorch",
        "transformers": "HuggingFace Transformers",
        "pymilvus": "Milvus Python SDK",
        "PIL": "Pillow",
    }

    for package, name in packages.items():
        try:
            __import__(package)
            print(f"✅ {name}")
        except ImportError:
            print(f"❌ {name} - 未安装，请运行: pip install {package}")

    # 检查CUDA
    print("\n[GPU检查]")
    try:
        import torch
        if torch.cuda.is_available():
            print(f"✅ CUDA可用")
            print(f"   GPU数量: {torch.cuda.device_count()}")
            print(f"   GPU名称: {torch.cuda.get_device_name(0)}")
        else:
            print(f"⚠️ CUDA不可用，将使用CPU模式（速度较慢）")
    except:
        print(f"❌ 无法检查CUDA")

    # 检查Milvus连接
    print("\n[Milvus连接检查]")
    try:
        from pymilvus import connections, utility
        connections.connect(host="localhost", port="19530")
        print(f"✅ Milvus连接成功")
        print(f"   版本: {utility.get_server_version()}")
        connections.disconnect("default")
    except Exception as e:
        print(f"❌ Milvus连接失败: {e}")
        print(f"\n请启动Milvus:")
        print(f"  docker-compose up -d")

    # 检查模型
    print("\n[模型检查]")
    model_path = "qihoo360/fg-clip2-base"
    print(f"模型路径: {model_path}")
    print(f"提示: 首次运行会自动下载模型（约1GB）")


if __name__ == "__main__":
    import sys

    if len(sys.argv) > 1:
        if sys.argv[1] == "check":
            check_environment()
        elif sys.argv[1] == "feature":
            test_feature_extraction()
        else:
            print("用法:")
            print("  python test_milvus_retrieval.py        # 完整测试")
            print("  python test_milvus_retrieval.py check  # 环境检查")
            print("  python test_milvus_retrieval.py feature # 特征提取测试")
    else:
        # 默认运行完整测试
        check_environment()
        print("\n")
        test_basic_functionality()
        print("\n")
        test_feature_extraction()

    print("\n" + "=" * 60)
    print("所有测试完成！")
    print("\n下一步:")
    print("1. 查看完整文档: MILVUS_DEPLOYMENT_GUIDE.md")
    print("2. 查看示例代码: fgclip2_milvus_retrieval.py")
    print("3. 开始使用: from fgclip2_milvus_retrieval import FGCLIP2MilvusRetrieval")
    print("=" * 60)
