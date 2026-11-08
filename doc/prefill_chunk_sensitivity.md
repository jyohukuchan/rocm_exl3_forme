# prefill chunk 長による出力差（27B EXL3 mul24）

2026-11-08、R9700 gfx1201 1 枚、`qwen38-27b-exl3-4bpw-mul24`、BF16 KV。`Generator` と `Model.load_gen` の
prefill chunk 既定は 4096（`00d529e`）。同じ token 列を chunk 2048 と 4096 で teacher-forced に流し、
最後の 512 位置の全語彙 logits を `KL(P_2048 || P_4096)`（float64 log_softmax）で比べた。
corpus は文書（inference-wiki / shelf の markdown）を Qwen3.8-27B の tokenizer で連結した 14000 token。

| context | KL 平均 | 中央値 | p99 | 最大 | top-1 一致 |
|---:|---:|---:|---:|---:|---:|
| 7680 | 0.136 | 0.00007 | 2.85 | 18.5 | 96.3% |
| 8192 | 0.052 | 0.00004 | 0.040 | 20.4 | 98.8% |

大半の位置は 1e-4 以下で、平均は少数の位置の大きな差で決まる。shelf（C++ 実装、同じ checkpoint、
chunk 2048 と 4096）でも同じ領域で同様の傾向（平均 KL 0.16〜0.42、context 4096 以下は 0.001〜0.002）を
確認したので、実装固有の不具合ではなく、この checkpoint と corpus の特定位置で chunk 構成が結果を
動かすと見られる。mul1 でも発生し、INT8 活性が原因ではない。原因は特定していない。

27B の BF16 基準を同じ環境で動かせないため、どちらの chunk が真値に近いかは分からない。
chunk 4096 の既定を維持するなら、この差を許容すると決めたことを明記しておく必要がある。
再現: `kld-tools/exl3_dump.py`（`--chunk 2048` と `--chunk 4096`、`--context 9216`）で
manifest の 2 case（context 7680 と 8192、各 512 位置）を出力し、上の KL を計算する。
詳細は shelf の `docs/perf/prefill-chunk-reference.md` を参照。

速度面では shelf の同条件で chunk 4096 が 2048 より 6.5〜7.6% 短かった（rocm_exl3 では未測定）。
