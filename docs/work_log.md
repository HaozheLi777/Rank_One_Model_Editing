# 项目工作日志

后续每轮在本文件末尾新增一节，标题用多伦多当地时间 `YYYY-MM-DD HH:MM`，简记处理事项、验证结果及待办。

## 2026-12-06 16:18 EST

- 核对项目设计、课程交付要求和 ROME 的数据读取路径。补充 README 的 uv 安装说明、离线模型加载说明和下载位置。
- 用 uv 建立根目录 `.venv`，选用 Python 3.11.18 和 PyTorch 2.11.0 + CUDA 12.8，按实际安装版本生成 `requirements.txt`。将 PyArrow 固定为 18.1.0，以兼容 NumPy 1.26.4。校验通过，103 个包与清单一致。
- 从 Hugging Face 下载固定版本的 GPT-2 XL SafeTensors 权重及分词器，缓存位于 `rome/data/hf-hub/`。6.43 GB 权重的 SHA-256 与远端文件标识一致，模型及分词器已离线加载到 RTX 5070 Ti 环境。
- 从 ROME 官网下载 CounterFact、第 17 层二阶矩统计及生成评估的三个数据文件，放入 `rome/data/` 的预期路径。读取验证覆盖 CounterFact 的 21,919 条记录、第 17 层的 `6400 × 6400` 统计矩阵和 3,050 组属性摘录。NLTK `punkt_tab` 已解压并通过分词检查。
- 已下载并验证课程强制报告模板的 ZIP，解压后的 LaTeX 源文件、样式和示例 PDF 位于 `references/Project_Report_Template/`。
- 后续兼容性事项是原版 TF-IDF 加载器访问了当前 scikit-learn 尚未初始化的 `_tfidf`。原版综合评估 CLI 启动时还会导入 MEND 和 KE 的旧依赖。按本轮范围保留原版代码，通过 ROME Python API 的导入检查，事实编辑和实验留到后续。
