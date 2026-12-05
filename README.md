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

可选的第 7 节会在会话里启动 `llama-server`（`http://127.0.0.1:8080`）。**这个地址只能在本 Kaggle 会话内部访问**（例如在单元格里用 `curl`）。在你自己电脑的浏览器里打开 `127.0.0.1:8080` 是打不开的，那是你自己电脑上的地址，不是 Kaggle 的机器。如果想在自己电脑上的客户端里用，继续跑第 8 节，用带密码的临时公网地址转出来。

## 快速开始：Colab（单卡 T4）

1. 国内需要先翻墙，再打开 Colab。
2. 下载 [`colab/Qwen4-35B-A3B-Colab-T4.ipynb`](colab/Qwen4-35B-A3B-Colab-T4.ipynb)，用 Colab 打开。
3. 菜单 **代码执行程序 → 更改运行时类型**，硬件加速选 **T4 GPU**，保存后点右上角 **连接**。
4. 建议挂载 Google Drive，模型可以留在网盘里，下次不用重下。
5. 从上往下逐格运行。第一次要下载约 24GB，通常要十几分钟到半小时。

## 速度

当前 Kaggle 笔记本默认已改为 **32K 上下文**（`CTX = 32768`），并使用 `-fa on`、`-ctk q8_0`、`-ctv q8_0` 压缩 KV cache。若启动时报显存不足，把 `CTX` 改成 `16384` 后再启动。

下面的速度数字是在 **Kaggle T4 × 2**、量化 **UD-IQ2_XXS**、参数为 `-c 4096`、`--reasoning off`、整个模型放到两张 GPU（每张大约 11GB）时测到的；32K 下的速度会与这些数字不同：

- 第二遍（CUDA JIT 缓存已热）：**Prompt 38.2 token/s**，**Generation 27.5 token/s**
- 第一遍会非常慢。CUDA 12.8 预编译包要在 T4（sm_75）上现场编译 PTX，编译时间会算进这次的速度里。把 `CUDA_CACHE_MAXSIZE` 设为 `4294967296`、`CUDA_CACHE_PATH` 设为 `/kaggle/tmp/nv-cache` 之后，同一会话里再跑一遍就会快起来。

同一套参数下，用 `llama-server` 从自己电脑上的客户端接入时（模型已加载、JIT 缓存已热）：

- 长度为 **361 token** 的提示：**151 token/s**
- 生成：**34.4 token/s**

读提示会比命令行里那条短测试更快，是因为客户端还会带上系统提示，总长度更长，显卡可以一次性批量处理，启动开销占比更小；服务一直开着，也不用每次重新加载模型。

Colab 单卡没有在同样的「整模上 GPU」配置下测完，这里不列数字。

## 在自己电脑上用（Kaggle 公网地址）

Kaggle 笔记本第 8 节（可选）会给 `llama-server` 加上随机 API Key，再用 Cloudflare 的免费临时通道开一个公网地址，这样你可以在自己电脑上的 OpenAI 兼容客户端里用，例如 Cherry Studio、Chatbox。

步骤：

1. 先跑「带密码启动服务」那一格。它会生成 `secrets.token_urlsafe(24)` 密码，写到 `/kaggle/tmp/api_key.txt`，用快速设置（整个模型放两张 GPU，`-c 32768` 加 q8 KV cache，`-t 4`，`--reasoning off`）启动服务，并等到 `/health` 返回 200。
2. 再跑「开隧道」那一格。若还没有 `cloudflared`，会从 GitHub Releases 下载 `cloudflared-linux-amd64` 到 `/kaggle/tmp/cloudflared`。启动命令是 `cloudflared tunnel --protocol http2 --url http://127.0.0.1:8080`（Kaggle 上默认的 QUIC 往往拿不到地址，http2 是实测可用的）。日志在 `/kaggle/tmp/tunnel.log`。解析到 `https://….trycloudflare.com` 后，会分别打印 **网页地址**（根地址，不带 `/v1`）和 **接口地址 / Base URL**（根地址加 `/v1`）。若日志出现 429 或申请失败，该格会先杀掉旧的 `cloudflared`，再按 30 / 60 / 120 秒退避自动重试（最多约 5 次）。
3. 按你怎么用，选对应的地址：
   - **在浏览器里聊天：** 打开网页地址，这是 llama-server 自带的聊天页面，在页面里填上 API Key 就能聊。
   - **填进 Cherry Studio 这类软件：** 有的客户端会自动在后面补 `/v1`，所以 Base URL 先填**不带** `/v1` 的网页地址。要是连不上，再改成带 `/v1` 的接口地址。
   - API Key 填上一格的密码，模型名随便填（比如 `qwen4`）。

注意：

- 带 `/v1` 的是给程序调用的接口，不是网页。用浏览器打开接口地址，通常只会看到 `401 Invalid API Key`。
- **密码只留在你自己那边，不要把 API Key 或带密码的截图发出来。**
- 每次重开会话，地址和密码都会变。
- **只重启 `llama-server` 时不必重开隧道。** 原来的 `trycloudflare` 地址还能用，客户端里不用换。只有隧道断了，或需要重新申请时，再跑开隧道那一格。
- Kaggle 会话空闲一段时间会自动断；正在用的时候也最多大约 12 小时。
- 国内连这种临时地址有时会慢或者连不上，连不上可以挂着代理再试。

同一套参数下，从客户端接入的实测速度：长度为 361 token 的提示约 **151 token/s**，生成约 **34.4 token/s**。

## 踩坑记录

下面这些都是实测过的：

- b13004 的 `llama-cli` 不接受 `-cnv` / `-no-cnv`（会报 invalid argument），请用 `--single-turn`。
- 用 `subprocess` 跑命令时，必须把 stdout / stderr 捕获后再打印，否则 Colab / Kaggle 格子里什么都不显示。
- CUDA **13.5** 预编译包会在 Colab / Kaggle 的驱动上崩溃（驱动最高到 CUDA 13.0，驱动版本 580），报错是 `the provided PTX was compiled with an unsupported toolchain`。请用 **12.8** 的包。
- 12.8 的包在 Kaggle 上缺 `libcudart.so.12`、`libcublas.so.12`、`libcublasLt.so.12`。llama.cpp **不会明显报错，会悄悄退回 CPU**，速度大约每秒 4 个 token。用 pip 装上 `nvidia-cuda-runtime-cu12` 和 `nvidia-cublas-cu12`，并加入 `LD_LIBRARY_PATH` 后就正常了；这时 `--list-devices` 能列出两张 T4。
- 在 Kaggle T4 × 2 上，去掉 `-ot per_layer_token_embd=CPU`（以及 `--lazy-mode on`、`--load-mode mmap`）之后，整个约 22GB 的模型（含 engram）可以分到两张 GPU 上，每张大约 11GB。当前默认上下文是 `-c 32768`，并用 `-fa on`、`-ctk q8_0`、`-ctv q8_0` 压缩 KV cache（b13004 的 `-fa` 必须带 `on`）。线程用 `-t 4`。若启动时报 CUDA OOM，把笔记本里的 `CTX` 改成 `16384`，先停掉 `llama-server`，再重跑 `common_args` 那格和启动格。
- 第一遍推理会很慢，因为 12.8 包要在 T4（sm_75）上 JIT 编译 PTX；默认 CUDA 缓存大约只有 256MB，存不下会反复编译。把缓存加大并指定到 `/kaggle/tmp/nv-cache` 后，第二遍开始才是真实速度。
- `--reasoning` 只接受 `on` / `off` / `auto`。写成 `high` 或 `low` 会报 `unknown value for --reasoning`，格子可能完全没有输出。
- 端口通了不等于模型已经加载完。`llama-server` 在加载过程中会让 `/v1/chat/completions` 返回 **HTTP 503**。要等 `http://127.0.0.1:8080/health` 返回 200 再发请求。另外，这个地址只在 Kaggle 会话内部有效，从自己电脑的浏览器访问是打不开的。
- 想在自己电脑上用时，Kaggle 里的 `127.0.0.1:8080` 从本机浏览器是打不开的。第 8 节用 `cloudflared` 做临时公网隧道；默认 QUIC 在 Kaggle 上常常拿不到地址，要加 `--protocol http2`。浏览器请打开**不带** `/v1` 的网页地址，那是 llama-server 自带的聊天页面，在页面里填 API Key 即可。带 `/v1` 的是接口，用浏览器打开只会看到 `401 Invalid API Key`。Cherry Studio 这类会自动补 `/v1` 的软件，Base URL 先填不带 `/v1` 的地址，连不上再试带 `/v1` 的。
- 只重启 `llama-server`（例如改了上下文）时，不必重开 Cloudflare 隧道，原来的公网地址还能用。不要一重启服务就重跑开隧道格。
- Cloudflare 临时隧道报 `429` 或 `quick tunnel provisioning failed`：免费 quick tunnel 被限流了（Kaggle 共用出口 IP 时常见）。开隧道那格会自动退避重试；若仍失败，等 3 到 5 分钟再单独重跑该格，不要连续狂点。

## 许可

- 本仓库的笔记本和说明文档使用 [MIT](LICENSE) 许可。
- 模型 [Qwen4-35B-A3B](https://huggingface.co/Qwen) 及其 Unsloth GGUF 量化使用 **Apache-2.0** 许可，版权归 Qwen 与 [Unsloth](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) 所有。
- [llama.cpp](https://github.com/ggml-org/llama.cpp) 使用 MIT 许可。
