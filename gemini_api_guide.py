"""
Google Cloud Gemini API 访问指南

支持两种访问方式:
1. Google AI Studio API (免费，简单)
2. Google Cloud Vertex AI (企业级，需要GCP账号)
"""

import os
from typing import List, Dict, Optional
import base64
from pathlib import Path


# ============================================
# 方式1: Google AI Studio API (推荐新手)
# ============================================

def setup_google_ai_studio():
    """
    Google AI Studio API 设置指南

    这是最简单的方式，适合个人开发和测试
    """

    print("""
    ====================================
    Google AI Studio API 设置步骤
    ====================================

    1. 访问 Google AI Studio
       https://aistudio.google.com/

    2. 点击右上角 "Get API Key"

    3. 创建新项目或选择现有项目

    4. 生成 API Key

    5. 复制 API Key 并保存

    6. 设置环境变量:
       export GOOGLE_API_KEY="your-api-key-here"

       或在代码中设置:
       os.environ["GOOGLE_API_KEY"] = "your-api-key-here"

    ====================================
    """)


def example_google_ai_studio():
    """使用 Google AI Studio API 的示例"""

    # 安装: pip install google-generativeai
    try:
        import google.generativeai as genai
    except ImportError:
        print("请先安装: pip install google-generativeai")
        return

    # 配置 API Key
    api_key = os.getenv("GOOGLE_API_KEY")
    if not api_key:
        print("错误: 请设置 GOOGLE_API_KEY 环境变量")
        return

    genai.configure(api_key=api_key)

    # ===== 示例1: 文本生成 =====
    print("\n===== 示例1: 文本生成 =====")
    model = genai.GenerativeModel('gemini-pro')
    response = model.generate_content("介绍一下人工智能的发展历史")
    print(response.text)

    # ===== 示例2: 多轮对话 =====
    print("\n===== 示例2: 多轮对话 =====")
    chat = model.start_chat(history=[])

    response1 = chat.send_message("你好，我想学习Python")
    print(f"AI: {response1.text}")

    response2 = chat.send_message("从哪里开始比较好？")
    print(f"AI: {response2.text}")

    # ===== 示例3: 图像理解 (Gemini Pro Vision) =====
    print("\n===== 示例3: 图像理解 =====")
    vision_model = genai.GenerativeModel('gemini-pro-vision')

    # 从文件加载图片
    image_path = "example_image.jpg"
    if Path(image_path).exists():
        import PIL.Image
        img = PIL.Image.open(image_path)
        response = vision_model.generate_content(["描述这张图片", img])
        print(response.text)
    else:
        print(f"图片不存在: {image_path}")

    # ===== 示例4: 流式输出 =====
    print("\n===== 示例4: 流式输出 =====")
    response = model.generate_content(
        "写一首关于春天的诗",
        stream=True
    )
    for chunk in response:
        print(chunk.text, end='')
    print()

    # ===== 示例5: 配置生成参数 =====
    print("\n===== 示例5: 配置生成参数 =====")
    generation_config = {
        "temperature": 0.9,        # 创造性 (0-1)
        "top_p": 1,               # 采样策略
        "top_k": 1,               # 候选token数量
        "max_output_tokens": 2048, # 最大输出长度
    }

    model = genai.GenerativeModel(
        'gemini-pro',
        generation_config=generation_config
    )
    response = model.generate_content("创作一个科幻故事")
    print(response.text[:200] + "...")

    # ===== 示例6: 安全设置 =====
    print("\n===== 示例6: 安全设置 =====")
    safety_settings = [
        {
            "category": "HARM_CATEGORY_HARASSMENT",
            "threshold": "BLOCK_MEDIUM_AND_ABOVE"
        },
        {
            "category": "HARM_CATEGORY_HATE_SPEECH",
            "threshold": "BLOCK_MEDIUM_AND_ABOVE"
        },
    ]

    model = genai.GenerativeModel(
        'gemini-pro',
        safety_settings=safety_settings
    )


# ============================================
# 方式2: Google Cloud Vertex AI (企业级)
# ============================================

def setup_google_cloud_vertex_ai():
    """
    Google Cloud Vertex AI 设置指南

    这是企业级方案，功能更强大，但配置复杂
    """

    print("""
    ====================================
    Google Cloud Vertex AI 设置步骤
    ====================================

    1. 创建 Google Cloud 账号
       https://console.cloud.google.com/

    2. 创建或选择项目
       记录项目ID (PROJECT_ID)

    3. 启用 Vertex AI API
       https://console.cloud.google.com/apis/library/aiplatform.googleapis.com

    4. 设置认证 (两种方式):

       方式A: 服务账号密钥 (推荐)
       --------------------------------
       a) 创建服务账号:
          https://console.cloud.google.com/iam-admin/serviceaccounts

       b) 授予权限: "Vertex AI User"

       c) 创建密钥 (JSON格式)

       d) 下载密钥文件 (如 key.json)

       e) 设置环境变量:
          export GOOGLE_APPLICATION_CREDENTIALS="/path/to/key.json"

       方式B: gcloud CLI
       --------------------------------
       a) 安装 gcloud CLI:
          https://cloud.google.com/sdk/docs/install

       b) 初始化并登录:
          gcloud init
          gcloud auth application-default login

    5. 设置项目和区域:
       export PROJECT_ID="your-project-id"
       export LOCATION="us-central1"

    ====================================
    """)


def example_vertex_ai():
    """使用 Vertex AI 的示例"""

    # 安装: pip install google-cloud-aiplatform
    try:
        import vertexai
        from vertexai.generative_models import GenerativeModel, Part, SafetySetting
    except ImportError:
        print("请先安装: pip install google-cloud-aiplatform")
        return

    # 配置项目
    project_id = os.getenv("PROJECT_ID")
    location = os.getenv("LOCATION", "us-central1")

    if not project_id:
        print("错误: 请设置 PROJECT_ID 环境变量")
        return

    vertexai.init(project=project_id, location=location)

    # ===== 示例1: 文本生成 =====
    print("\n===== 示例1: 文本生成 =====")
    model = GenerativeModel("gemini-pro")
    response = model.generate_content("介绍一下Google Cloud")
    print(response.text)

    # ===== 示例2: 多模态输入 =====
    print("\n===== 示例2: 多模态输入 =====")
    multimodal_model = GenerativeModel("gemini-pro-vision")

    # 从URL加载图片
    image_url = "gs://cloud-samples-data/generative-ai/image/scones.jpg"
    image_part = Part.from_uri(image_url, mime_type="image/jpeg")

    response = multimodal_model.generate_content([
        "这是什么食物？",
        image_part
    ])
    print(response.text)

    # ===== 示例3: 流式对话 =====
    print("\n===== 示例3: 流式对话 =====")
    chat = model.start_chat()

    response = chat.send_message("你好！", stream=True)
    for chunk in response:
        print(chunk.text, end='')
    print()

    # ===== 示例4: 批量处理 =====
    print("\n===== 示例4: 批量处理 =====")
    prompts = [
        "什么是机器学习？",
        "什么是深度学习？",
        "什么是神经网络？"
    ]

    for prompt in prompts:
        response = model.generate_content(prompt)
        print(f"Q: {prompt}")
        print(f"A: {response.text[:100]}...\n")


# ============================================
# 方式3: 使用FG-CLIP 2 + Gemini进行图像理解
# ============================================

class FGCLIP2GeminiVision:
    """
    结合FG-CLIP 2和Gemini的图像理解系统

    FG-CLIP 2: 提取细粒度视觉特征
    Gemini: 生成自然语言描述
    """

    def __init__(self, fgclip2_model_name: str = "qihoo360/fg-clip2-base"):
        """初始化"""

        # 加载FG-CLIP 2
        print("加载FG-CLIP 2模型...")
        from transformers import AutoImageProcessor, AutoModelForCausalLM

        self.image_processor = AutoImageProcessor.from_pretrained(fgclip2_model_name)
        self.fgclip2_model = AutoModelForCausalLM.from_pretrained(
            fgclip2_model_name,
            trust_remote_code=True
        )

        # 配置Gemini
        print("配置Gemini API...")
        import google.generativeai as genai
        api_key = os.getenv("GOOGLE_API_KEY")
        if not api_key:
            raise ValueError("请设置 GOOGLE_API_KEY 环境变量")
        genai.configure(api_key=api_key)
        self.gemini_model = genai.GenerativeModel('gemini-pro-vision')

    def analyze_image(self, image_path: str) -> Dict:
        """
        综合分析图像

        Returns:
            {
                'fgclip2_features': 视觉特征向量,
                'gemini_description': Gemini生成的描述,
                'combined_analysis': 综合分析结果
            }
        """
        from PIL import Image
        import torch

        # 1. FG-CLIP 2提取特征
        image = Image.open(image_path).convert("RGB")
        image_input = self.image_processor(
            images=image,
            max_num_patches=784,
            return_tensors="pt"
        )

        with torch.no_grad():
            features = self.fgclip2_model.get_image_features(**image_input)
            features = features / features.norm(p=2, dim=-1, keepdim=True)

        # 2. Gemini生成描述
        gemini_response = self.gemini_model.generate_content([
            "请详细描述这张图片，包括：主体对象、颜色、位置、氛围等",
            image
        ])

        # 3. 结合分析
        result = {
            'fgclip2_features': features.cpu().numpy(),
            'gemini_description': gemini_response.text,
            'image_path': image_path,
        }

        return result

    def compare_images(self, image1_path: str, image2_path: str):
        """比较两张图片的相似度"""

        analysis1 = self.analyze_image(image1_path)
        analysis2 = self.analyze_image(image2_path)

        # 计算特征相似度
        import numpy as np
        feat1 = analysis1['fgclip2_features']
        feat2 = analysis2['fgclip2_features']
        similarity = float(np.dot(feat1, feat2.T))

        # 使用Gemini比较
        from PIL import Image
        img1 = Image.open(image1_path)
        img2 = Image.open(image2_path)

        comparison = self.gemini_model.generate_content([
            "比较这两张图片的异同点：",
            img1,
            img2
        ])

        return {
            'feature_similarity': similarity,
            'gemini_comparison': comparison.text,
            'image1_desc': analysis1['gemini_description'],
            'image2_desc': analysis2['gemini_description'],
        }


# ============================================
# 实用工具函数
# ============================================

def check_gemini_access():
    """检查Gemini API是否可访问"""

    print("\n" + "="*50)
    print("Gemini API 访问检查")
    print("="*50)

    # 检查API Key
    api_key = os.getenv("GOOGLE_API_KEY")
    if api_key:
        print("✅ GOOGLE_API_KEY 已设置")
        print(f"   Key前缀: {api_key[:20]}...")
    else:
        print("❌ GOOGLE_API_KEY 未设置")
        print("   请运行: export GOOGLE_API_KEY='your-key'")
        return False

    # 测试连接
    try:
        import google.generativeai as genai
        genai.configure(api_key=api_key)

        model = genai.GenerativeModel('gemini-pro')
        response = model.generate_content("Hello")

        print("✅ Gemini API 连接成功")
        print(f"   响应: {response.text[:50]}...")
        return True

    except Exception as e:
        print(f"❌ Gemini API 连接失败: {e}")
        return False


def list_available_models():
    """列出可用的Gemini模型"""

    try:
        import google.generativeai as genai

        api_key = os.getenv("GOOGLE_API_KEY")
        if not api_key:
            print("请先设置 GOOGLE_API_KEY")
            return

        genai.configure(api_key=api_key)

        print("\n可用的Gemini模型:")
        print("-" * 50)

        for model in genai.list_models():
            if 'generateContent' in model.supported_generation_methods:
                print(f"📦 {model.name}")
                print(f"   描述: {model.description}")
                print()

    except Exception as e:
        print(f"获取模型列表失败: {e}")


def estimate_cost():
    """估算使用成本"""

    print("""
    ====================================
    Gemini API 定价 (Google AI Studio)
    ====================================

    免费额度 (每分钟):
    - Gemini Pro: 60 请求
    - Gemini Pro Vision: 60 请求

    付费价格 (按Token计费):
    - 输入: $0.00025 / 1K tokens
    - 输出: $0.0005 / 1K tokens

    示例成本估算:
    - 1000次简单问答: ~$0.5-$1
    - 1000次图像理解: ~$1-$2
    - 1000次长文本生成: ~$2-$5

    Vertex AI 定价:
    - 与Google AI Studio类似
    - 额外的企业级功能
    - 更高的配额和SLA

    ====================================
    """)


# ============================================
# 主函数
# ============================================

if __name__ == "__main__":
    print("""
    ========================================
    Google Cloud Gemini API 访问指南
    ========================================

    选择您的使用场景:

    1. 快速开始 (Google AI Studio)
       - 适合: 个人开发、测试
       - 优点: 配置简单、免费额度
       - 运行: setup_google_ai_studio()

    2. 企业级部署 (Vertex AI)
       - 适合: 生产环境、企业应用
       - 优点: 更高配额、SLA保证
       - 运行: setup_google_cloud_vertex_ai()

    3. 结合FG-CLIP 2使用
       - 适合: 图像检索+理解
       - 优点: 细粒度特征+自然语言
       - 运行: FGCLIP2GeminiVision()

    ========================================
    """)

    # 检查访问
    check_gemini_access()

    # 显示使用指南
    print("\n运行示例:")
    print("  python gemini_api_guide.py")
    print("\n更多功能:")
    print("  - setup_google_ai_studio()      # AI Studio设置")
    print("  - example_google_ai_studio()    # AI Studio示例")
    print("  - setup_google_cloud_vertex_ai() # Vertex AI设置")
    print("  - example_vertex_ai()            # Vertex AI示例")
    print("  - list_available_models()        # 列出可用模型")
    print("  - estimate_cost()                # 成本估算")
