# Babelea-Minidora アーキテクチャ統合仕様書（Rev 1.9 — Universal `F16C+AVX2` Engine, `3.42M` Virtual GLA & `.bvocab` Vocabulary Layer, Codebase AST Call-Graph & `.bswarm` Stigmergy v0.8.1）

## 1. 設計原則：Minidora完全凍結 × 全世代チェックポイント自動判別 × 外出し仮想GLA・語彙層統合

**Babelea-Minidora v0.8.1** は、[`summerAIO/minidora`](https://huggingface.co/summerAIO/minidora) の現行および過去の全チェックポイントを `SafeTensors` ヘッダから自動判別し、勾配学習（誤差逆伝播）ゼロのまま駆動する純粋 Rust 知能層（外部依存クレート完全ゼロ・MIT License）である：

- **現行上流 `3.42M` 版（`PNRLM4ForByteRGB` / 48テンソル `F32` / `13.68 MB` / HF `main` `b2ff79a2` Symbolic Rule Grounding SFT および旧 `8dcf5efc`）**：ロード時に主要線形重み（`2.88M` パラメータ ＝ 全体の `84.3%`）を自動的に IEEE-754 binary16（`WeightBuf::F16`）へ詰め替え、**ランタイム重み `7.55 MiB`（`-42.1%`、CPU L3 キャッシュ常駐）** で `F16C + AVX2 + FMA` 駆動する。さらに上流モデルが持たない GLA 連想メモリの代替として、Babelea 側でパラメータゼロの **`8×32×32` 仮想 GLA 連想 KV バンク（`32 KiB`）** を `AgentState.gla` に外付けする。
- **`8.17M` 版（`MiniDoraGLACommModel` / 131テンソル / FP16 `53404e26` `15.61 MiB` および F32 `1a04148c` `31.19 MiB` → ランタイム重み `16.67 MiB`）**：凍結4層 `PNRLM4` ＋ 4層 `CausalConv1d(k=7) + 8-Head GLA + SwiGLU-1024 + CrossLayerCommRouter` を厳密 $O(1)$ 再帰状態（`156 KiB` F32 / `.bswarm` `78 KiB` FP16）で駆動する。

## 2. 全チェックポイント共通のネイティブ FP16（`F16C + AVX2 + FMA`）直接行列演算

`src/safetensors.rs` および `src/pnrlm4.rs`（`WeightBuf::from_st`）により、ディスク上が `F16` のテンソルはゼロコピー変換でそのまま保持し、ディスク上が `F32` の線形層テンソル（`b2ff79a2` 等）もロード時に最近接偶数丸め `f32_slice_to_f16` で `WeightBuf::F16` に格納する。推論時は `_mm256_cvtph_ps`（`F16C`）＋ `_mm256_fmadd_ps`（`FMA`）の4行アンロールカーネル（`matvec_f16_avx2`）で直接演算を行う：

- 現行 `3.42M`（`b2ff79a2`）ランタイム重み：**`13.05 MiB -> 7.55 MiB`（`-42.1%` 削減、`native_f16c = true`）**
- `8.17M`（`53404e26` / `1a04148c`）ランタイム重み：**`31.17 MiB -> 16.67 MiB`（`-46.5%` 削減、`25.2%〜29.6%` 高速化）**

## 3. 個別永続状態スォーム（`.bswarm` FP16）と `3.42M` 仮想 GLA プローブ（`src/stigmergy.rs`）

スォームの各個体 $a \in \{0 \dots N-1\}$ にモジュール/ドメイン別の**非共有・永続ファストウェイト状態 $S^{(a)}$**（FP16 `.bswarm` 形式、FNV-1a 64bit チェックサム付き）を割り当てる：

1. **連想有効ランクの拡張と `3.42M` 仮想 GLA トレース**：`8.17M` ではネイティブ GLA 状態（累積有効ランク `erank 5.80 -> 54.46`、`9.39倍`）を保持し、現行 `3.42M`（`b2ff79a2`）でも `accumulate_virtual_gla_trace` により `PNRLM4` の8ヘッド32次元正規化軌道から仮想 GLA 外積行列 $S^{(a)} \in \mathbb{R}^{8 \times 32 \times 32}$ を構築・永続化することで、ヒープクローンゼロの GLA 連想エネルギープローブ $\|q^\top S^{(a)}\|_2$ を両アーキテクチャで統一稼働させる。
2. **多段スティグマジー黒板リレー（`Wave 1 -> Wave 2 -> ...`）** および **局所 $O(1)$ マルチターン記憶更新（`swarm-ask --remember`）**。

## 4. ネイティブ FP16 Babelea 専用語彙層・仮想 GLA 外積束縛・閉形式 Ridge 射影（`src/vocab_layer.rs`, `.bvocab`）

Byte-RGB ピクセル単位で動作する凍結 Minidora（`3.42M` / `8.17M`）に対し、未学習の専門語彙・造語・ASCII コード識別子をネイティブ語彙として読み書きさせる逆伝播ゼロの3機構を `.bvocab` FP16 ポッドとして統合している：

1. **RGB-3 位相ロック既知アンカー置換と左→右単調 Copy Jump**：3バイトの整数倍でない未知語（例：7バイト `"AegisDB"`、`7 mod 3 = 1`）を16種類の純3バイト整列（`len % 3 == 0`）日本語品詞アンカーへ内部状態および `ByteEngramCursor` グリッド上で置換し、状態ショックと後続助詞・助動詞の RGB-3 位相ズレを同時に防ぎつつ、左から右への単調プレフィックス完了条件の下で1ステップのマルチバイト **Copy Jump** 出力を行う。
2. **`3.42M` / `8.17M` 共通のゼロ平均双線形 GLA / 仮想 GLA 外積束縛**：各ヘッドで平均ゼロ・単位ノルム（$\mathbf{1}^\top k_h = 0, \|k_h\|_2 = 1$）に直交化した $(k^{(h)}(w), v^{(h)}(s))$ を `8×32×32` 行列へ $\beta \, k^{(h)}(w) \otimes v^{(h)}(s)$ として書き込み、双線形内積 $\frac{1}{8} \sum_h k_h(w)^\top S_h v_h(w)$ で照合する。**現行 `3.42M`（`b2ff79a2`）の仮想 GLA バンク上では対象語 `0.4500` 対 非対象語 `0.0000`（完全直交分離）**、`8.17M` FP16 上では `0.4946` 対 `0.0703`（`7.04倍` 分離）を達成する。
3. **`WeightBuf::F16` 閉形式コレスキー Ridge 射影（逆伝播ゼロ）**：Multi-Hash バイト N-gram ＋ 日英音素骨格特徴 $X$ から白色化隠れ空間 $Y$ への射影 $(X^\top X + \lambda I) W = X^\top Y$ を純粋 Rust の `f64` コレスキー分解で厳密求解し、`128 KiB` `WeightBuf::F16`（`F16C + AVX2 + FMA`）として実行する。

## 5. ベンチマーク実測値（現行 `3.42M` `b2ff79a2` ＆ `8.17M` `53404e26`、全 39 テスト通過）

| 評価スイート / 構成 | 現行 `3.42M` (`b2ff79a2`, `7.55 MiB` `F16C` + 仮想GLA) | `8.17M` FP16 (`53404e26`, `16.67 MiB` `F16C`) |
| :--- | :--- | :--- |
| QA 3スイート統合（`sample` 6 + `v1` 40 + `v2` 32 = 全78問） | **`77 / 78` 完全一致**（`.bvocab` 有効時も同一） | **`77 / 78` 完全一致**（`.bvocab` 有効時も同一） |
| 未学習造語 OOV 双線形 GLA 分離 ＆ Copy Jump 生成 | **`0.4500 vs 0.0000`** / 助動詞接続完全一致 | **`0.4946 vs 0.0703` (`7.04x`)** / 完全一致 |
| `code_qa_bench.jsonl`（16問）: 多段スティグマジー永続スォーム | **`16 / 16` (`100.0%`)** | **`16 / 16` (`100.0%`, `63.4 ms`)** |
