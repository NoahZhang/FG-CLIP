#!/usr/bin/env python3
"""
Google Gemini API 快速测试脚本

用途：验证API配置是否正确
"""

import os
import sys


def check_api_key():
    """检查API Key是否设置"""
    print("\n" + "="*60)
    print("1. 检查API Key")
    print("="*60)

    api_key = os.getenv("GOOGLE_API_KEY")

    if api_key:
        print(f"✅ GOOGLE_API_KEY 已设置")
        print(f"   长度: {len(api_key)} 字符")
        print(f"   前缀: {api_key[:20]}...")
        return True
    else:
        print("❌ GOOGLE_API_KEY 未设置")
        print("\n设置方法:")
        print("  # Linux/Mac")
        print('  export GOOGLE_API_KEY="your-api-key-here"')
        print("\n  # Windows")
        print('  set GOOGLE_API_KEY=your-api-key-here')
        print("\n获取API Key:")
        print("  https://aistudio.google.com/")
        return False


def check_package():
    """检查SDK是否安装"""
    print("\n" + "="*60)
    print("2. 检查SDK安装")
    print("="*60)

    try:
        import google.generativeai as genai
        print("✅ google-generativeai 已安装")

        # 检查版本
        try:
            version = genai.__version__
            print(f"   版本: {version}")
        except:
            print("   版本: 未知")

        return True
    except ImportError:
        print("❌ google-generativeai 未安装")
        print("\n安装方法:")
        print("  pip install google-generativeai")
        return False


def test_basic_connection():
    """测试基础连接"""
    print("\n" + "="*60)
    print("3. 测试API连接")
    print("="*60)

    try:
        import google.generativeai as genai

        api_key = os.getenv("GOOGLE_API_KEY")
        if not api_key:
            print("❌ 跳过测试 - API Key未设置")
            return False

        genai.configure(api_key=api_key)

        # 测试简单请求
        print("发送测试请求...")
        model = genai.GenerativeModel('gemini-pro')
        response = model.generate_content("Say hello in Chinese")

        print("✅ API连接成功")
        print(f"   响应: {response.text}")
        return True

    except Exception as e:
        print(f"❌ API连接失败")
        print(f"   错误: {e}")

        # 错误诊断
        error_msg = str(e).lower()
        if "api key" in error_msg or "invalid" in error_msg:
            print("\n可能原因:")
            print("  - API Key无效或已过期")
            print("  - API Key输入错误")
        elif "quota" in error_msg or "rate" in error_msg:
            print("\n可能原因:")
            print("  - 超过免费配额")
            print("  - 请求频率过高")
        elif "network" in error_msg or "connection" in error_msg:
            print("\n可能原因:")
            print("  - 网络连接问题")
            print("  - 需要科学上网")

        return False


def test_text_generation():
    """测试文本生成"""
    print("\n" + "="*60)
    print("4. 测试文本生成")
    print("="*60)

    try:
        import google.generativeai as genai

        api_key = os.getenv("GOOGLE_API_KEY")
        genai.configure(api_key=api_key)

        model = genai.GenerativeModel('gemini-pro')

        # 测试中文
        print("\n[测试1] 中文生成:")
        response = model.generate_content("用一句话介绍人工智能")
        print(f"✅ {response.text}")

        # 测试英文
        print("\n[测试2] 英文生成:")
        response = model.generate_content("Explain AI in one sentence")
        print(f"✅ {response.text}")

        # 测试对话
        print("\n[测试3] 多轮对话:")
        chat = model.start_chat()
        r1 = chat.send_message("你好")
        print(f"✅ 第1轮: {r1.text[:50]}...")
        r2 = chat.send_message("你能做什么？")
        print(f"✅ 第2轮: {r2.text[:50]}...")

        return True

    except Exception as e:
        print(f"❌ 测试失败: {e}")
        return False


def test_streaming():
    """测试流式输出"""
    print("\n" + "="*60)
    print("5. 测试流式输出")
    print("="*60)

    try:
        import google.generativeai as genai

        api_key = os.getenv("GOOGLE_API_KEY")
        genai.configure(api_key=api_key)

        model = genai.GenerativeModel('gemini-pro')

        print("生成中 (流式): ", end='', flush=True)
        response = model.generate_content(
            "数到10",
            stream=True
        )

        for chunk in response:
            print(chunk.text, end='', flush=True)

        print("\n✅ 流式输出测试成功")
        return True

    except Exception as e:
        print(f"\n❌ 测试失败: {e}")
        return False


def test_image_understanding():
    """测试图像理解（如果有测试图片）"""
    print("\n" + "="*60)
    print("6. 测试图像理解")
    print("="*60)

    try:
        import google.generativeai as genai
        from PIL import Image
        from pathlib import Path

        # 查找测试图片
        test_image = None
        for img_dir in ["use_imgs", ".", "test"]:
            img_path = Path(img_dir)
            if img_path.exists():
                for ext in ["*.png", "*.jpg", "*.jpeg"]:
                    images = list(img_path.glob(ext))
                    if images:
                        test_image = str(images[0])
                        break
            if test_image:
                break

        if not test_image:
            print("⚠️ 未找到测试图片，跳过")
            print("   提示: 可在use_imgs/目录放置图片进行测试")
            return None

        api_key = os.getenv("GOOGLE_API_KEY")
        genai.configure(api_key=api_key)

        print(f"使用图片: {test_image}")
        vision_model = genai.GenerativeModel('gemini-pro-vision')

        img = Image.open(test_image)
        response = vision_model.generate_content([
            "用一句话描述这张图片",
            img
        ])

        print(f"✅ 图像理解结果:")
        print(f"   {response.text}")
        return True

    except Exception as e:
        print(f"❌ 测试失败: {e}")
        return False


def list_available_models():
    """列出可用模型"""
    print("\n" + "="*60)
    print("7. 可用模型列表")
    print("="*60)

    try:
        import google.generativeai as genai

        api_key = os.getenv("GOOGLE_API_KEY")
        genai.configure(api_key=api_key)

        print("\n支持generateContent的模型:")
        print("-" * 60)

        for model in genai.list_models():
            if 'generateContent' in model.supported_generation_methods:
                print(f"\n📦 {model.name}")
                print(f"   {model.description}")

        return True

    except Exception as e:
        print(f"❌ 获取失败: {e}")
        return False


def show_usage_tips():
    """显示使用建议"""
    print("\n" + "="*60)
    print("使用建议")
    print("="*60)

    print("""
✅ 快速开始:
   1. 获取API Key: https://aistudio.google.com/
   2. 设置环境变量: export GOOGLE_API_KEY="your-key"
   3. 运行此脚本验证

📚 代码示例:
   - 查看: gemini_api_guide.py
   - 文档: GEMINI_API_GUIDE.md

🔗 结合FG-CLIP 2:
   - 图像检索 + Gemini描述生成
   - 多模态理解和分析
   - 智能标注系统

💡 常见问题:
   - API Key无效: 检查是否正确复制
   - 配额限制: 免费版每分钟60次请求
   - 网络问题: 可能需要科学上网

📖 更多资源:
   - 官方文档: https://ai.google.dev/
   - GitHub: https://github.com/google/generative-ai-python
    """)


def main():
    """主函数"""

    print("\n" + "="*60)
    print("Google Gemini API 测试工具")
    print("="*60)

    # 检查清单
    checks = []

    # 1. API Key
    checks.append(("API Key", check_api_key()))

    # 2. SDK
    checks.append(("SDK安装", check_package()))

    # 只有前两项通过才继续测试
    if all([c[1] for c in checks]):
        # 3. 连接测试
        checks.append(("API连接", test_basic_connection()))

        # 只有连接成功才继续
        if checks[-1][1]:
            # 4. 文本生成
            checks.append(("文本生成", test_text_generation()))

            # 5. 流式输出
            checks.append(("流式输出", test_streaming()))

            # 6. 图像理解
            result = test_image_understanding()
            if result is not None:
                checks.append(("图像理解", result))

            # 7. 模型列表
            checks.append(("模型列表", list_available_models()))

    # 汇总结果
    print("\n" + "="*60)
    print("测试结果汇总")
    print("="*60)

    for name, passed in checks:
        status = "✅ 通过" if passed else "❌ 失败"
        print(f"{name:20s} {status}")

    # 总体评分
    passed_count = sum(1 for _, p in checks if p)
    total_count = len(checks)

    print("\n" + "-"*60)
    print(f"总计: {passed_count}/{total_count} 项通过")

    if passed_count == total_count:
        print("\n🎉 所有测试通过！您可以开始使用Gemini API了")
    elif passed_count >= total_count * 0.5:
        print("\n⚠️ 部分测试通过，请检查失败项")
    else:
        print("\n❌ 多数测试失败，请检查配置")

    # 显示使用建议
    show_usage_tips()


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\n测试已取消")
        sys.exit(0)
    except Exception as e:
        print(f"\n\n发生错误: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
