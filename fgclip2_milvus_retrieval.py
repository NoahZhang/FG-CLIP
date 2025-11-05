"""
FG-CLIP 2 + Milvus 图片检索系统
支持图搜图、文搜图、中英双语检索
"""

import torch
import numpy as np
from PIL import Image
from typing import List, Dict, Union, Optional
from pathlib import Path

from transformers import (
    AutoImageProcessor,
    AutoTokenizer,
    AutoModelForCausalLM,
)
from pymilvus import (
    connections,
    Collection,
    CollectionSchema,
    FieldSchema,
    DataType,
    utility,
)


class FGCLIP2MilvusRetrieval:
    """FG-CLIP 2 + Milvus 图片检索系统"""

    def __init__(
        self,
        model_name: str = "qihoo360/fg-clip2-base",
        milvus_host: str = "localhost",
        milvus_port: str = "19530",
        collection_name: str = "fgclip2_images",
        device: str = "cuda" if torch.cuda.is_available() else "cpu",
    ):
        """
        初始化检索系统

        Args:
            model_name: FG-CLIP 2模型名称或路径
            milvus_host: Milvus服务器地址
            milvus_port: Milvus端口
            collection_name: Milvus集合名称
            device: 运行设备
        """
        print(f"🚀 初始化FG-CLIP 2模型: {model_name}")

        # 加载FG-CLIP 2模型
        self.device = device
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name,
            trust_remote_code=True
        ).to(device)
        self.model.eval()

        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.image_processor = AutoImageProcessor.from_pretrained(model_name)

        # 获取特征维度
        self.feature_dim = self.model.config.text_config.hidden_size
        print(f"📊 特征维度: {self.feature_dim}")

        # 连接Milvus
        print(f"🔌 连接Milvus: {milvus_host}:{milvus_port}")
        connections.connect(
            alias="default",
            host=milvus_host,
            port=milvus_port
        )

        self.collection_name = collection_name
        self.collection = None

    def create_collection(self, drop_old: bool = False):
        """
        创建Milvus集合

        Args:
            drop_old: 是否删除旧集合
        """
        if drop_old and utility.has_collection(self.collection_name):
            utility.drop_collection(self.collection_name)
            print(f"🗑️ 已删除旧集合: {self.collection_name}")

        if utility.has_collection(self.collection_name):
            print(f"📂 集合已存在: {self.collection_name}")
            self.collection = Collection(self.collection_name)
            return

        # 定义Schema
        fields = [
            FieldSchema(name="id", dtype=DataType.INT64, is_primary=True, auto_id=True),
            FieldSchema(name="image_path", dtype=DataType.VARCHAR, max_length=512),
            FieldSchema(name="embedding", dtype=DataType.FLOAT_VECTOR, dim=self.feature_dim),
            FieldSchema(name="metadata", dtype=DataType.VARCHAR, max_length=2048),
        ]

        schema = CollectionSchema(
            fields=fields,
            description="FG-CLIP 2 图片特征向量库"
        )

        # 创建集合
        self.collection = Collection(
            name=self.collection_name,
            schema=schema,
            using='default'
        )

        print(f"✅ 创建集合成功: {self.collection_name}")

    def create_index(self, index_type: str = "IVF_FLAT", metric_type: str = "IP"):
        """
        创建向量索引

        Args:
            index_type: 索引类型 (IVF_FLAT, IVF_SQ8, HNSW等)
            metric_type: 距离度量 (IP=内积, L2=欧氏距离, COSINE=余弦)

        推荐配置：
        - 小规模(<100万): IVF_FLAT + IP
        - 中规模(100万-1000万): IVF_SQ8 + IP
        - 大规模(>1000万): HNSW + IP
        """
        index_params = {
            "metric_type": metric_type,
            "index_type": index_type,
            "params": {}
        }

        # 根据索引类型设置参数
        if "IVF" in index_type:
            index_params["params"] = {"nlist": 1024}
        elif index_type == "HNSW":
            index_params["params"] = {"M": 16, "efConstruction": 200}

        self.collection.create_index(
            field_name="embedding",
            index_params=index_params
        )

        print(f"🔍 创建索引: {index_type} ({metric_type})")

    def extract_image_features(
        self,
        images: Union[str, Path, Image.Image, List],
        max_num_patches: int = 784
    ) -> np.ndarray:
        """
        提取图像特征

        Args:
            images: 图像路径/PIL图像/图像列表
            max_num_patches: 最大patch数量 (控制分辨率)

        Returns:
            特征向量 (已归一化)
        """
        # 统一转换为列表
        if not isinstance(images, list):
            images = [images]

        # 加载图像
        pil_images = []
        for img in images:
            if isinstance(img, (str, Path)):
                pil_images.append(Image.open(img).convert("RGB"))
            elif isinstance(img, Image.Image):
                pil_images.append(img.convert("RGB"))
            else:
                raise ValueError(f"不支持的图像类型: {type(img)}")

        # 图像预处理
        image_inputs = self.image_processor(
            images=pil_images,
            max_num_patches=max_num_patches,
            return_tensors="pt"
        ).to(self.device)

        # 提取特征
        with torch.no_grad():
            image_features = self.model.get_image_features(**image_inputs)
            # 归一化
            image_features = image_features / image_features.norm(p=2, dim=-1, keepdim=True)

        return image_features.cpu().numpy()

    def extract_text_features(
        self,
        texts: Union[str, List[str]],
        max_length: int = 64,
        walk_type: str = "short"
    ) -> np.ndarray:
        """
        提取文本特征

        Args:
            texts: 文本或文本列表
            max_length: 最大长度 (64=短文本, 196=长文本)
            walk_type: 模式 ("short"=短描述, "long"=长描述, "box"=区域文本)

        Returns:
            特征向量 (已归一化)
        """
        if not isinstance(texts, list):
            texts = [texts]

        # 文本预处理
        texts = [text.lower() for text in texts]
        text_inputs = self.tokenizer(
            texts,
            padding="max_length",
            max_length=max_length,
            truncation=True,
            return_tensors="pt"
        ).to(self.device)

        # 提取特征
        with torch.no_grad():
            text_features = self.model.get_text_features(**text_inputs, walk_type=walk_type)
            # 归一化
            text_features = text_features / text_features.norm(p=2, dim=-1, keepdim=True)

        return text_features.cpu().numpy()

    def insert_images(
        self,
        image_paths: List[str],
        metadata_list: Optional[List[str]] = None,
        batch_size: int = 32
    ):
        """
        批量插入图片到Milvus

        Args:
            image_paths: 图片路径列表
            metadata_list: 元数据列表 (可选，如图片描述、标签等)
            batch_size: 批处理大小
        """
        if metadata_list is None:
            metadata_list = [""] * len(image_paths)

        total = len(image_paths)
        print(f"📥 开始插入 {total} 张图片...")

        for i in range(0, total, batch_size):
            batch_paths = image_paths[i:i+batch_size]
            batch_metadata = metadata_list[i:i+batch_size]

            # 提取特征
            embeddings = self.extract_image_features(batch_paths)

            # 准备数据
            entities = [
                batch_paths,
                embeddings.tolist(),
                batch_metadata,
            ]

            # 插入Milvus
            self.collection.insert(entities)

            print(f"  进度: {min(i+batch_size, total)}/{total}")

        # 刷新缓冲区
        self.collection.flush()
        print(f"✅ 插入完成!")

    def search_by_text(
        self,
        query_text: str,
        top_k: int = 10,
        walk_type: str = "short",
        max_length: int = 64
    ) -> List[Dict]:
        """
        文本搜索图片 (以文搜图)

        Args:
            query_text: 查询文本 (支持中英文)
            top_k: 返回前K个结果
            walk_type: 文本模式 (short/long)
            max_length: 文本最大长度

        Returns:
            检索结果列表
        """
        # 提取查询特征
        query_vector = self.extract_text_features(
            query_text,
            max_length=max_length,
            walk_type=walk_type
        )[0]

        return self._search(query_vector, top_k)

    def search_by_image(
        self,
        query_image: Union[str, Path, Image.Image],
        top_k: int = 10
    ) -> List[Dict]:
        """
        图片搜索图片 (以图搜图)

        Args:
            query_image: 查询图片
            top_k: 返回前K个结果

        Returns:
            检索结果列表
        """
        # 提取查询特征
        query_vector = self.extract_image_features(query_image)[0]

        return self._search(query_vector, top_k)

    def _search(self, query_vector: np.ndarray, top_k: int) -> List[Dict]:
        """
        执行向量检索

        Args:
            query_vector: 查询向量
            top_k: 返回数量

        Returns:
            检索结果
        """
        # 加载集合到内存
        self.collection.load()

        # 搜索参数
        search_params = {
            "metric_type": "IP",  # 内积 (因为向量已归一化，等价于余弦相似度)
            "params": {"nprobe": 10},
        }

        # 执行搜索
        results = self.collection.search(
            data=[query_vector.tolist()],
            anns_field="embedding",
            param=search_params,
            limit=top_k,
            output_fields=["image_path", "metadata"]
        )

        # 格式化结果
        formatted_results = []
        for hit in results[0]:
            formatted_results.append({
                "id": hit.id,
                "image_path": hit.entity.get("image_path"),
                "metadata": hit.entity.get("metadata"),
                "score": hit.distance,  # 相似度分数 (越高越相似)
            })

        return formatted_results

    def get_statistics(self) -> Dict:
        """获取集合统计信息"""
        self.collection.load()
        stats = {
            "collection_name": self.collection_name,
            "num_entities": self.collection.num_entities,
            "feature_dim": self.feature_dim,
        }
        return stats


# ===== 使用示例 =====

def example_usage():
    """使用示例"""

    # 1. 初始化检索系统
    retrieval = FGCLIP2MilvusRetrieval(
        model_name="qihoo360/fg-clip2-base",  # 或使用本地路径
        milvus_host="localhost",
        milvus_port="19530",
    )

    # 2. 创建集合和索引
    retrieval.create_collection(drop_old=True)
    retrieval.create_index(index_type="IVF_FLAT", metric_type="IP")

    # 3. 插入图片
    image_paths = [
        "/path/to/image1.jpg",
        "/path/to/image2.jpg",
        "/path/to/image3.jpg",
    ]
    metadata_list = [
        "一只可爱的猫咪",
        "美丽的风景照",
        "城市夜景",
    ]
    retrieval.insert_images(image_paths, metadata_list, batch_size=32)

    # 4. 文本检索图片 (中英文都支持)
    print("\n=== 文本检索图片 ===")
    results = retrieval.search_by_text(
        query_text="一只黑色的猫",  # 或 "a black cat"
        top_k=5
    )
    for i, result in enumerate(results, 1):
        print(f"{i}. {result['image_path']} (score: {result['score']:.4f})")

    # 5. 图片检索图片
    print("\n=== 图片检索图片 ===")
    results = retrieval.search_by_image(
        query_image="/path/to/query.jpg",
        top_k=5
    )
    for i, result in enumerate(results, 1):
        print(f"{i}. {result['image_path']} (score: {result['score']:.4f})")

    # 6. 长文本检索 (更精确的描述)
    print("\n=== 长文本检索 ===")
    results = retrieval.search_by_text(
        query_text="一只黑色的猫咪坐在窗台上，背景是蓝天白云",
        top_k=5,
        walk_type="long",
        max_length=196
    )
    for i, result in enumerate(results, 1):
        print(f"{i}. {result['image_path']} (score: {result['score']:.4f})")

    # 7. 查看统计信息
    print("\n=== 统计信息 ===")
    stats = retrieval.get_statistics()
    print(stats)


if __name__ == "__main__":
    # 运行示例
    # example_usage()

    print("""
    FG-CLIP 2 + Milvus 图片检索系统已就绪！

    特性：
    ✅ 支持中英双语检索
    ✅ 支持以文搜图、以图搜图
    ✅ 支持长短文本检索
    ✅ 亿级规模向量检索
    ✅ 毫秒级响应速度

    使用方法：
    1. 启动Milvus服务
    2. 修改example_usage()中的路径
    3. 运行脚本
    """)
