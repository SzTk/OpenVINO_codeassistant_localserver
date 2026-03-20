ここでは、Qwen35をOpenVINOに変換して実行することを試みた
./openvino-qwenフォルダは、uvで作ったvenvである。

```
> .\openvino-qwen\Scripts\activate
> huggingface-cli login 
```
なお、haggingfaceに登録して、トークンは作成済み。


現状では、haggingfaceのoptimum-intelのmainブランチでは、qwen35はまだサポートされていない。
二つのPRが出されていて、どちらもマージされていない。
1. (openvino-qwen) PS C:\Users\takay\MyWork\qwen35_VSCode\openvino> uv pip install "git+https://github.com/huggingface/optimum-intel.git@refs/pull/1634/head[openvino]" --force-reinstall
2. (openvino-qwen) PS C:\Users\takay\MyWork\qwen35_VSCode\openvino> uv pip install "git+https://github.com/huggingface/optimum-intel.git@refs/pull/1638/head[openvino]" --force-reinstall

これらで、pullおよび変換を試みた

```
(openvino-qwen) PS C:\Users\takay\MyWork\qwen35_VSCode\openvino> optimum-cli export openvino `
>>   --model Qwen/Qwen3.5-9B `
>>   --task text-generation-with-past `
>>   --weight-format int8 `
>>   --trust-remote-code `
>>   qwen35-9b-ov
```

しかし、いずれもエラーになり、成功しない。おそらくPRが不完全。
mainブランチにマージされたのちに再度試みるべきと考える。

なお、mainブランチへの変更方法は以下のとおりである。
uv pip install "git+https://github.com/huggingface/optimum-intel.git@main[openvino]" --force-reinstall
# OpenVINO_codeassistant_localserver
