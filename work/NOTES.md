# 看板娘の試作メモ

- `index.html main.js shade.js data.js geo/ lm/ tex/` : 公開中の「箱根の茶屋」。座標は z が上, 正面は -y, 単位 m
- `work/bl/` : 茶屋を組んで光を焼いた Blender / Python の元。焼き直しには使わない
- `work/model/AvatarSample_E.vrm` : VRoid公式の旧サンプル「β Ver AvatarSample_2」(CC0)。VRM 0.x, 約18MB
  - 出典 https://vroid.pixiv.help/hc/en-us/articles/360014900273 / 取得元 https://opengameart.org/content/vroid-studio-cc0-models
- `work/inspect_vrm.py` : VRMの中身を一覧する (`python3 -I work/inspect_vrm.py x.zip out.png`)

## 画面側の要点
- 光は 空・夕日・灯り の3枚の焼き付け画像。色と強さは `main.js` の `KEY` と `G.skyT / sunT / lampT`、灯りの位置は `shade.js` の `LAMPS`
- 描画は RawShaderMaterial、線形の半精度バッファへ描き、最後に AgX とにじみを掛ける。three の標準ライトは使っていない
- 水面の映り込みは `noRefl` に入れない物だけが映る。鏡のカメラは `cam2`
- 確認用に `window.Chaya` (S, C, to, look, render, setTime, scene, T, G) を公開。`window.HOLD=1` で自動の描画が止まる

## 看板娘の作り方 (試作)
順に実行すると `girl/` ができる: `python3 work/kimono.py` (衣装の形) → `work/sleeve.py` (袖の布の計算) → `work/pack_girl.py` (書き出し)。光の測定は `work/probe.py`(立つ場所を変えたときだけ)
必要: numpy scipy pillow scikit-image bpy (bpyは光線の当たり判定だけに使う)、node。元の衣装・下着と靴の絵・使わない体の面は書き出しに含めない
- `girl/girl.glb` 骨・顔・髪・衣装 / `girl/sleeve.bin` 袖の形(右は手を振る83こま) / `girl/motion.json` 腕の動き / `girl/light.json` 立つ場所の光
- `girl.js` 表示と動き。`shade.js` の `girlShade` が彼女の落とす影(足元・夕日・提灯)
- 腕の動きを変えたら袖の計算からやり直す。袖は骨ではなくこま送りなので, 腕だけ変えるとずれる
- 骨・表情・髪の揺れは @pixiv/three-vrm 3.7.0 (MIT) を jsdelivr から読む。three 0.187 で動作確認済み
- 元モデルは CC0。前掛けの「茶」の字は茶屋の提灯の絵から取った
- 確認画像は `work/shots/`。左から 全身・顔・横・斜め後ろ。滑らかさ(fps)は未測定
