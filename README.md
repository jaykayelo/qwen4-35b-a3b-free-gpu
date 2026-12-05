# 在免费 GPU 上运行 Qwen4-35B-A3B

用 [llama.cpp](https://github.com/ggml-org/llama.cpp) **b13004** 预编译包，在免费的 **Kaggle T4 × 2** 或 **Google Colab T4** 上运行 [unsloth/Qwen4-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) 的 **UD-IQ2_XXS**（约 22GB 的 2-bit 量化）。

推荐走 Kaggle：两张 T4 一共约 30GB 显存，可以把整个模型（含 engram 查表）都放到显卡上。Colab 免费档只有一张 T4，查表部分需要留在 CPU，会慢很多。

## 快速开始：Kaggle（推荐，T4 × 2）

1. 账号先完成 [手机号验证](https://www.kaggle.com/settings)（Phone Verification）。不验证的话 GPU 和联网都开不了。
2. 下载本仓库里的 [`kaggle/Qwen4-35B-A3B-Kaggle-T4x2.ipynb`](kaggle/Qwen4-35B-A3B-Kaggle-T4x2.ipynb)。
3. 在 Kaggle 新建 Notebook，菜单 **File → Import Notebook**，把这个文件传上去。
4. 右侧 **Settings → Session options**：
   - **Accelerator** 选 **GPU T4 x2**
   - **Internet** 打开（导入的笔记本不一定默认开）
5. 从上往下逐格运行。模型和程序都放在临时目录，每次新会话需要重新下载（一般几分钟）。
6. **测试格请连续运行两遍。** 第一遍会在 T4 上现场编译显卡程序，非常慢，不用看速度；第二遍走缓存，才是真实速度。

可选的最后一格会在会话里启动 `llama-server`（`http://127.0.0.1:8080`）。**这个地址只能在本 Kaggle 会话内部访问**（例如在单元格里用 `curl`）。在你自己电脑的浏览器里打开 `127.0.0.1:8080` 是打不开的，那是你自己电脑上的地址，不是 Kaggle 的机器。

## 快速开始：Colab（单卡 T4）

1. 国内需要先翻墙，再打开 Colab。
2. 下载 [`colab/Qwen4-35B-A3B-Colab-T4.ipynb`](colab/Qwen4-35B-A3B-Colab-T4.ipynb)，用 Colab 打开。
3. 菜单 **代码执行程序 → 更改运行时类型**，硬件加速选 **T4 GPU**，保存后点右上角 **连接**。
4. 建议挂载 Google Drive，模型可以留在网盘里，下次不用重下。
5. 从上往下逐格运行。第一次要下载约 24GB，通常要十几分钟到半小时。

## 速度

在 **Kaggle T4 × 2** 上，量化为 **UD-IQ2_XXS**，参数为 `-c 4096`、`--reasoning off`、整个模型放到两张 GPU（每张大约 11GB）时，实测如下：

- 第二遍（CUDA JIT 缓存已热）：**Prompt 38.2 token/s**，**Generation 27.5 token/s**
- 第一遍会非常慢。CUDA 12.8 预编译包要在 T4（sm_75）上现场编译 PTX，编译时间会算进这次的速度里。把 `CUDA_CACHE_MAXSIZE` 设为 `4294967296`、`CUDA_CACHE_PATH` 设为 `/kaggle/tmp/nv-cache` 之后，同一会话里再跑一遍就会快起来。

Colab 单卡没有在同样的「整模上 GPU」配置下测完，这里不列数字。

## 踩坑记录

下面这些都是实测过的：

- b13004 的 `llama-cli` 不接受 `-cnv` / `-no-cnv`（会报 invalid argument），请用 `--single-turn`。
- 用 `subprocess` 跑命令时，必须把 stdout / stderr 捕获后再打印，否则 Colab / Kaggle 格子里什么都不显示。
- CUDA **13.5** 预编译包会在 Colab / Kaggle 的驱动上崩溃（驱动最高到 CUDA 13.0，驱动版本 580），报错是 `the provided PTX was compiled with an unsupported toolchain`。请用 **12.8** 的包。
- 12.8 的包在 Kaggle 上缺 `libcudart.so.12`、`libcublas.so.12`、`libcublasLt.so.12`。llama.cpp **不会明显报错，会悄悄退回 CPU**，速度大约每秒 4 个 token。用 pip 装上 `nvidia-cuda-runtime-cu12` 和 `nvidia-cublas-cu12`，并加入 `LD_LIBRARY_PATH` 后就正常了；这时 `--list-devices` 能列出两张 T4。
- 在 Kaggle T4 × 2 上，去掉 `-ot per_layer_token_embd=CPU`（以及 `--lazy-mode on`、`--load-mode mmap`）之后，整个约 22GB 的模型（含 engram）可以分到两张 GPU 上，每张大约 11GB。上下文用 `-c 4096`，线程用 `-t 4`。
- 第一遍推理会很慢，因为 12.8 包要在 T4（sm_75）上 JIT 编译 PTX；默认 CUDA 缓存大约只有 256MB，存不下会反复编译。把缓存加大并指定到 `/kaggle/tmp/nv-cache` 后，第二遍开始才是真实速度。
- `--reasoning` 只接受 `on` / `off` / `auto`。写成 `high` 或 `low` 会报 `unknown value for --reasoning`，格子可能完全没有输出。
- 端口通了不等于模型已经加载完。`llama-server` 在加载过程中会让 `/v1/chat/completions` 返回 **HTTP 503**。要等 `http://127.0.0.1:8080/health` 返回 200 再发请求。另外，这个地址只在 Kaggle 会话内部有效，从自己电脑的浏览器访问是打不开的。

## 许可

- 本仓库的笔记本和说明文档使用 [MIT](LICENSE) 许可。
- 模型 [Qwen4-35B-A3B](https://huggingface.co/Qwen) 及其 Unsloth GGUF 量化使用 **Apache-2.0** 许可，版权归 Qwen 与 [Unsloth](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) 所有。
- [llama.cpp](https://github.com/ggml-org/llama.cpp) 使用 MIT 许可。
