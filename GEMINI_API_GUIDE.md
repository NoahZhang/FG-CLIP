# Google Cloud Gemini API 访问完整指南

## 📚 目录

1. [快速开始](#快速开始)
2. [方式1: Google AI Studio](#方式1-google-ai-studio-推荐)
3. [方式2: Vertex AI](#方式2-vertex-ai-企业级)
4. [代码示例](#代码示例)
5. [FG-CLIP 2集成](#fg-clip-2--gemini-集成)
6. [常见问题](#常见问题)
7. [定价说明](#定价说明)

---

## 🚀 快速开始

### 方案对比

| 特性 | Google AI Studio | Vertex AI |
|-----|-----------------|-----------|
| **配置难度** | ⭐ 简单 | ⭐⭐⭐ 复杂 |
| **免费额度** | ✅ 每分钟60请求 | ❌ 按量付费 |
| **适用场景** | 个人开发、测试 | 企业生产环境 |
| **功能** | 基础API | 企业级功能+SLA |
| **认证方式** | API Key | 服务账号 |
| **推荐人群** | 初学者、个人开发者 | 企业用户 |

**推荐**: 初学者先使用 **Google AI Studio**，生产环境考虑 **Vertex AI**

---

## 方式1: Google AI Studio (推荐)

### 步骤1: 获取API Key

1. **访问 Google AI Studio**
   ```
   https://aistudio.google.com/
   ```

2. **登录Google账号**
   - 使用您的Gmail账号登录

3. **获取API Key**
   - 点击右上角 "Get API Key"
   - 选择 "Create API key in new project" 或使用现有项目
   - 复制生成的API Key

4. **保存API Key**
   ```bash
   # Linux/Mac
   echo 'export GOOGLE_API_KEY="your-api-key-here"' >> ~/.bashrc
   source ~/.bashrc

   # 或临时设置
   export GOOGLE_API_KEY="your-api-key-here"
   ```

   ```powershell
   # Windows PowerShell
   $env:GOOGLE_API_KEY="your-api-key-here"
   ```

### 步骤2: 安装SDK

```bash
pip install google-generativeai
```

### 步骤3: 测试连接

```python
import os
import google.generativeai as genai

# 配置API
genai.configure(api_key=os.environ["GOOGLE_API_KEY"])

# 测试
model = genai.GenerativeModel('gemini-pro')
response = model.generate_content("Hello, Gemini!")
print(response.text)
```

**成功标志**: 看到Gemini的回复

---

## 方式2: Vertex AI (企业级)

### 步骤1: 创建Google Cloud项目

1. **访问Google Cloud Console**
   ```
   https://console.cloud.google.com/
   ```

2. **创建新项目**
   - 点击顶部项目选择器
   - 点击 "New Project"
   - 输入项目名称
   - 记录项目ID (如: `my-project-123456`)

### 步骤2: 启用Vertex AI API

```bash
# 方式A: 网页启用
# 访问: https://console.cloud.google.com/apis/library/aiplatform.googleapis.com
# 点击 "Enable"

# 方式B: 命令行启用
gcloud services enable aiplatform.googleapis.com
```

### 步骤3: 设置认证

#### 方式A: 服务账号 (推荐生产环境)

1. **创建服务账号**
   ```bash
   gcloud iam service-accounts create gemini-sa \
       --display-name="Gemini Service Account"
   ```

2. **授予权限**
   ```bash
   gcloud projects add-iam-policy-binding PROJECT_ID \
       --member="serviceAccount:gemini-sa@PROJECT_ID.iam.gserviceaccount.com" \
       --role="roles/aiplatform.user"
   ```

3. **创建密钥**
   ```bash
   gcloud iam service-accounts keys create key.json \
       --iam-account=gemini-sa@PROJECT_ID.iam.gserviceaccount.com
   ```

4. **设置环境变量**
   ```bash
   export GOOGLE_APPLICATION_CREDENTIALS="/path/to/key.json"
   export PROJECT_ID="your-project-id"
   ```

#### 方式B: gcloud CLI (推荐开发环境)

```bash
# 安装gcloud CLI
# https://cloud.google.com/sdk/docs/install

# 初始化
gcloud init

# 登录
gcloud auth application-default login

# 设置项目
gcloud config set project PROJECT_ID
export PROJECT_ID="your-project-id"
```

### 步骤4: 安装SDK

```bash
pip install google-cloud-aiplatform
```

### 步骤5: 测试连接

```python
import vertexai
from vertexai.generative_models import GenerativeModel

# 初始化
vertexai.init(project="your-project-id", location="us-central1")

# 测试
model = GenerativeModel("gemini-pro")
response = model.generate_content("Hello, Vertex AI!")
print(response.text)
```

---

## 💻 代码示例

### 1. 基础文本生成

```python
import google.generativeai as genai

genai.configure(api_key="YOUR_API_KEY")
model = genai.GenerativeModel('gemini-pro')

response = model.generate_content("解释什么是量子计算")
print(response.text)
```

### 2. 流式输出

```python
response = model.generate_content(
    "写一篇关于人工智能的文章",
    stream=True
)

for chunk in response:
    print(chunk.text, end='', flush=True)
```

### 3. 多轮对话

```python
chat = model.start_chat(history=[])

# 第一轮
response1 = chat.send_message("我想学习Python")
print(f"AI: {response1.text}")

# 第二轮（带上下文）
response2 = chat.send_message("给我推荐一些书籍")
print(f"AI: {response2.text}")

# 查看历史
print("\n对话历史:")
for message in chat.history:
    print(f"{message.role}: {message.parts[0].text}")
```

### 4. 图像理解

```python
from PIL import Image

# 使用 gemini-pro-vision 模型
vision_model = genai.GenerativeModel('gemini-pro-vision')

# 加载图片
image = Image.open('photo.jpg')

# 分析图片
response = vision_model.generate_content([
    "请详细描述这张图片的内容",
    image
])
print(response.text)
```

### 5. 多图比较

```python
image1 = Image.open('photo1.jpg')
image2 = Image.open('photo2.jpg')

response = vision_model.generate_content([
    "比较这两张图片的异同点",
    image1,
    image2
])
print(response.text)
```

### 6. 参数配置

```python
generation_config = {
    "temperature": 0.9,         # 创造性 (0-2)
    "top_p": 1,                 # 核采样
    "top_k": 1,                 # Top-K采样
    "max_output_tokens": 2048,  # 最大输出长度
    "stop_sequences": ["\n\n"], # 停止序列
}

model = genai.GenerativeModel(
    'gemini-pro',
    generation_config=generation_config
)

response = model.generate_content("创作一个科幻故事")
```

### 7. 安全设置

```python
safety_settings = [
    {
        "category": "HARM_CATEGORY_HARASSMENT",
        "threshold": "BLOCK_MEDIUM_AND_ABOVE"
    },
    {
        "category": "HARM_CATEGORY_HATE_SPEECH",
        "threshold": "BLOCK_MEDIUM_AND_ABOVE"
    },
    {
        "category": "HARM_CATEGORY_SEXUALLY_EXPLICIT",
        "threshold": "BLOCK_MEDIUM_AND_ABOVE"
    },
    {
        "category": "HARM_CATEGORY_DANGEROUS_CONTENT",
        "threshold": "BLOCK_MEDIUM_AND_ABOVE"
    },
]

model = genai.GenerativeModel(
    'gemini-pro',
    safety_settings=safety_settings
)
```

### 8. 结构化输出

```python
import json

prompt = """
分析以下产品评论，以JSON格式返回：
- sentiment: positive/negative/neutral
- rating: 1-5
- keywords: 关键词列表

评论: "这个产品质量很好，性价比高，强烈推荐！"

请只返回JSON，不要其他内容。
"""

response = model.generate_content(prompt)
data = json.loads(response.text)
print(data)
```

---

## 🔗 FG-CLIP 2 + Gemini 集成

### 应用场景

将FG-CLIP 2的细粒度视觉理解与Gemini的语言生成能力结合：

1. **智能图像标注**: FG-CLIP 2提取特征 → Gemini生成详细描述
2. **图像对比分析**: FG-CLIP 2计算相似度 → Gemini解释差异
3. **多模态检索**: FG-CLIP 2向量检索 → Gemini生成搜索摘要

### 完整示例

```python
from fgclip2_milvus_retrieval import FGCLIP2MilvusRetrieval
import google.generativeai as genai
from PIL import Image

# 初始化FG-CLIP 2
fgclip2 = FGCLIP2MilvusRetrieval()

# 初始化Gemini
genai.configure(api_key="YOUR_API_KEY")
gemini = genai.GenerativeModel('gemini-pro-vision')

# 场景1: 智能图像标注
def smart_image_annotation(image_path):
    # 1. FG-CLIP 2提取特征
    features = fgclip2.extract_image_features(image_path)

    # 2. Gemini生成详细描述
    image = Image.open(image_path)
    response = gemini.generate_content([
        "请生成这张图片的详细标注，包括：主体、颜色、位置、氛围、风格",
        image
    ])

    return {
        'features': features,
        'description': response.text,
        'path': image_path
    }

# 场景2: 相似图片+差异解释
def find_similar_with_explanation(query_image, top_k=5):
    # 1. FG-CLIP 2检索相似图片
    results = fgclip2.search_by_image(query_image, top_k=top_k)

    # 2. Gemini解释差异
    query_img = Image.open(query_image)

    explanations = []
    for result in results[:3]:  # 只解释前3个
        similar_img = Image.open(result['image_path'])

        explanation = gemini.generate_content([
            f"这两张图片的相似度是{result['score']:.2f}，请解释它们的相似之处和不同之处：",
            query_img,
            similar_img
        ])

        explanations.append({
            'image_path': result['image_path'],
            'similarity': result['score'],
            'explanation': explanation.text
        })

    return explanations

# 场景3: 多模态问答
def multimodal_qa(image_path, question):
    """对图片提问"""

    image = Image.open(image_path)
    response = gemini.generate_content([question, image])

    return response.text

# 使用示例
annotation = smart_image_annotation("product.jpg")
print(annotation['description'])

explanations = find_similar_with_explanation("query.jpg")
for exp in explanations:
    print(f"\n相似图片: {exp['image_path']}")
    print(f"相似度: {exp['similarity']:.4f}")
    print(f"解释: {exp['explanation']}")

answer = multimodal_qa("chart.png", "这个图表展示了什么趋势？")
print(answer)
```

---

## ❓ 常见问题

### Q1: API Key无效或过期？

**A**: 检查步骤：
```python
import google.generativeai as genai

try:
    genai.configure(api_key="YOUR_KEY")
    model = genai.GenerativeModel('gemini-pro')
    model.generate_content("test")
    print("✅ API Key有效")
except Exception as e:
    print(f"❌ 错误: {e}")
```

**常见原因**:
- API Key输入错误（有空格、换行）
- API Key被撤销
- 配额用尽
- API未启用

### Q2: 访问被限流？

**A**: 免费额度限制：
- 每分钟60次请求
- 每天1500次请求

**解决方案**:
```python
import time

def rate_limited_request(model, prompt, delay=1):
    """带限流的请求"""
    try:
        response = model.generate_content(prompt)
        time.sleep(delay)  # 避免超限
        return response.text
    except Exception as e:
        if "quota" in str(e).lower():
            print("配额用尽，等待60秒...")
            time.sleep(60)
            return rate_limited_request(model, prompt, delay)
        raise
```

### Q3: 如何在中国大陆使用？

**A**: Gemini API需要科学上网：

1. **配置代理**
   ```python
   import os
   os.environ['HTTP_PROXY'] = 'http://127.0.0.1:7890'
   os.environ['HTTPS_PROXY'] = 'http://127.0.0.1:7890'
   ```

2. **或使用国内镜像服务**（如有）

### Q4: 图片格式支持哪些？

**A**: 支持格式：
- ✅ JPEG (.jpg, .jpeg)
- ✅ PNG (.png)
- ✅ WebP (.webp)
- ✅ GIF (.gif)

**大小限制**:
- 单图: <20MB
- Base64: <4MB

### Q5: 如何处理长文本？

**A**: Token限制：
- 输入: ~30K tokens
- 输出: ~2K tokens

**分块处理**:
```python
def split_long_text(text, chunk_size=10000):
    """分块处理长文本"""
    words = text.split()
    chunks = []
    current_chunk = []
    current_length = 0

    for word in words:
        current_length += len(word) + 1
        if current_length > chunk_size:
            chunks.append(' '.join(current_chunk))
            current_chunk = [word]
            current_length = len(word)
        else:
            current_chunk.append(word)

    if current_chunk:
        chunks.append(' '.join(current_chunk))

    return chunks

# 使用
summaries = []
for chunk in split_long_text(long_text):
    summary = model.generate_content(f"总结：{chunk}")
    summaries.append(summary.text)

final_summary = model.generate_content(
    f"整合以下摘要：\n" + "\n".join(summaries)
)
```

### Q6: 错误处理最佳实践？

```python
from google.api_core import retry
import time

@retry.Retry(predicate=retry.if_exception_type(Exception))
def robust_generate(model, prompt, max_retries=3):
    """带重试的生成"""

    for attempt in range(max_retries):
        try:
            response = model.generate_content(
                prompt,
                generation_config={
                    "temperature": 0.7,
                    "max_output_tokens": 2048,
                }
            )
            return response.text

        except Exception as e:
            error_msg = str(e).lower()

            # 配额错误
            if "quota" in error_msg or "rate" in error_msg:
                wait_time = 2 ** attempt  # 指数退避
                print(f"配额限制，等待{wait_time}秒...")
                time.sleep(wait_time)
                continue

            # 内容过滤
            elif "safety" in error_msg:
                print("内容被安全过滤器拦截")
                return None

            # 其他错误
            else:
                print(f"错误: {e}")
                if attempt < max_retries - 1:
                    time.sleep(1)
                    continue
                raise

    return None
```

---

## 💰 定价说明

### Google AI Studio (免费+付费)

#### 免费额度
- **Gemini Pro**: 每分钟60次请求
- **Gemini Pro Vision**: 每分钟60次请求
- **限制**: 每天1500次请求

#### 付费价格（按Token计费）

| 模型 | 输入价格 | 输出价格 |
|-----|---------|---------|
| Gemini Pro | $0.00025 / 1K tokens | $0.0005 / 1K tokens |
| Gemini Pro Vision | $0.00025 / 1K tokens | $0.0005 / 1K tokens |

#### 成本估算

**场景1: 简单问答**
- 平均输入: 50 tokens
- 平均输出: 200 tokens
- 单次成本: $0.000125
- 1000次成本: **$0.125**

**场景2: 图像理解**
- 平均输入: 100 tokens + 1图
- 平均输出: 300 tokens
- 单次成本: $0.00025
- 1000次成本: **$0.25**

**场景3: 长文本生成**
- 平均输入: 200 tokens
- 平均输出: 2000 tokens
- 单次成本: $0.00105
- 1000次成本: **$1.05**

### Vertex AI 定价

与Google AI Studio类似，但包含：
- ✅ 企业级SLA
- ✅ 更高的配额
- ✅ VPC网络支持
- ✅ 审计日志

---

## 📚 参考资源

### 官方文档
- **Google AI Studio**: https://ai.google.dev/
- **Vertex AI**: https://cloud.google.com/vertex-ai/docs
- **API文档**: https://ai.google.dev/api/python

### 示例代码
- **Python快速开始**: https://ai.google.dev/tutorials/python_quickstart
- **Cookbook**: https://github.com/google-gemini/cookbook

### 社区资源
- **GitHub**: https://github.com/google/generative-ai-python
- **Stack Overflow**: Tag `google-gemini`

---

## 🎉 总结

### 推荐方案

| 场景 | 推荐方案 | 理由 |
|-----|---------|-----|
| **学习测试** | Google AI Studio | 简单、免费额度 |
| **个人项目** | Google AI Studio | 成本低、够用 |
| **小型应用** | Google AI Studio | 配置简单 |
| **企业应用** | Vertex AI | SLA、高配额 |
| **大规模应用** | Vertex AI | 企业级功能 |

### 快速开始清单

- [ ] 选择访问方式（AI Studio / Vertex AI）
- [ ] 获取API Key 或配置服务账号
- [ ] 安装SDK：`pip install google-generativeai`
- [ ] 运行测试代码验证连接
- [ ] 根据需求选择模型（Pro / Pro Vision）
- [ ] 配置生成参数和安全设置
- [ ] 实现错误处理和重试逻辑

### 下一步

1. 运行 `python gemini_api_guide.py` 查看交互式指南
2. 尝试示例代码
3. 结合FG-CLIP 2构建多模态应用
4. 阅读官方文档深入学习

---

**有问题？**
- 查看完整代码: `gemini_api_guide.py`
- Google AI文档: https://ai.google.dev/
- 提交Issue: https://github.com/360CVGroup/FG-CLIP/issues
